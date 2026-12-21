"""Run only inside a disposable simulator container with no network or host credentials."""
import ast
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

import torch
from asc.experimental import asctile as a
from asc.lib import runtime as rt
from asc.runtime.launcher import Launcher

SOURCE = Path("/candidate/candidate.py")


def validate(source):
    """Limit the exercise to one kernel. Isolation is provided by Docker."""
    tree = ast.parse(source)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(functions) != 1 or functions[0].name != "kernel":
        raise ValueError("Expected a single kernel")
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and ast.unparse(node) == "from asc.experimental import asctile":
            continue
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and ast.unparse(node.targets[0]) == "TILE":
            if isinstance(node.value, ast.Constant) and type(node.value.value) is int:
                continue
        if node is functions[0] and [ast.unparse(d) for d in node.decorator_list] == ["asctile.jit"]:
            continue
        raise ValueError("Unexpected module-level statement or decorator")
    for node in ast.walk(functions[0]):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.Lambda, ast.Global)):
            raise ValueError("Unexpected kernel construct")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("Private attribute")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("Special name")
        if isinstance(node, ast.Call) and not isinstance(node.func, ast.Attribute):
            if not isinstance(node.func, ast.Name) or node.func.id not in {"min", "max", "range", "int", "float"}:
                raise ValueError("Unexpected callable")
    return functions[0]


def fixtures(case, module):
    if case == "annotations":
        x = torch.linspace(-8, 8, 64)
        yield x, (x + 1).half(), (64, a.float16)
    elif case == "quantize":
        x = torch.arange(-128, 128, dtype=torch.float32)
        yield x, x.to(torch.int8), ()
        # Tie and its immediate FP32 neighbours can map to the same FP16.
        ties = torch.arange(-127.5, 127.5, dtype=torch.float32)
        values = torch.cat([ties, torch.nextafter(ties, ties + 1), torch.nextafter(ties, ties - 1),
                            torch.tensor([-128., 0., 127.])])
        for batch in values.split(256):
            yield batch, batch.round().to(torch.int8), ()
    elif case == "ub":
        tile = module["TILE"]
        if type(tile) is not int or tile <= 0 or 65536 % tile:
            raise ValueError("Invalid tile")
        x = torch.arange(65536, dtype=torch.float32)
        yield x, x + 1, (tile,)
    elif case == "loop":
        x = torch.arange(128 * 64, dtype=torch.float32)
        for target in (0, 49, 50, 16129):
            row = next(i for i in range(128) if i*i >= target)
            yield x, x[row*64:(row+1)*64].clone(), (target,)
    else:
        raise ValueError(case)


def main(case, stage):
    source = SOURCE.read_bytes()
    func = validate(source)
    memory = []
    check = Launcher.check_memory_overflow

    def record(sizes):
        memory.append(dict(sizes))
        check(sizes)

    Launcher.check_memory_overflow = staticmethod(record)
    profile = a.Platform.Ascend950PR_9599
    a.set_platform(a.Backend.Model, profile)
    if not rt.is_model() or rt.get_soc_version() != profile:
        raise RuntimeError("Incorrect backend")
    dry = stage == "compile"
    if dry != (os.getenv("PYASC_DRY_RUN") == "1"):
        raise RuntimeError("Incorrect stage")
    module = runpy.run_path(str(SOURCE))
    result = dict(case=case, stage=stage, sha256=hashlib.sha256(source).hexdigest(),
                  memory=memory, checked=0, tile=module.get("TILE"),
                  has_while=any(isinstance(n, ast.While) for n in ast.walk(func)),
                  quoted=[arg.arg for arg in func.args.args
                          if isinstance(arg.annotation, ast.Constant)
                          and "ConstExpr" in str(arg.annotation.value)])
    for x, expected, args in fixtures(case, module):
        y = torch.where(expected == 0, torch.ones_like(expected), torch.zeros_like(expected))
        before = y.clone()
        try:
            module["kernel"][1](x, y, *args)
        except Exception as exc:
            result.update(error=type(exc).__name__, detail=str(exc)[:4000])
            print("RESULT " + json.dumps(result), flush=True)
            return 1
        if not memory or not all(item.get("UB", 0) > 0 for item in memory):
            raise RuntimeError("Missing compiler metadata")
        if not dry:
            rt.synchronize()
            result["ticks"] = int(rt.current_tick())
            if result["ticks"] <= 0:
                raise RuntimeError("Missing simulator activity")
        try:
            torch.testing.assert_close(y, before if dry else expected, rtol=0, atol=0)
        except AssertionError as exc:
            result.update(error="Mismatch", detail=str(exc)[:2000])
            print("RESULT " + json.dumps(result), flush=True)
            return 1
        result["checked"] += 1
        if dry:
            break
    print("RESULT " + json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
