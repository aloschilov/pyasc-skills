"""One isolated process per stage. The parent checks exit status and receipt."""
import json
import os
from pathlib import Path
import runpy
import sys

import torch
from asc.experimental import asctile as a
from asc.lib import runtime as rt
from asc.runtime.launcher import Launcher

root = Path(__file__).parent
case, stage = sys.argv[1:]
expected_error = json.loads((root / "cases.json").read_text())[case]
exercise = runpy.run_path(str(root / "probes" / (case + ".py")))["exercise"]

# Capture compiler-reported memory without bypassing the installed launch check.
check = Launcher.check_memory_overflow
memory = []

def record(sizes):
    memory.append(dict(sizes))
    check(sizes)

Launcher.check_memory_overflow = staticmethod(record)
profile = a.Platform.Ascend950PR_9599
a.set_platform(a.Backend.Model, profile)
if not rt.is_model() or rt.get_soc_version() != profile:
    raise RuntimeError("CaModel profile mismatch")
dry = stage != "camodel"
if dry != (os.environ.get("PYASC_DRY_RUN") == "1"):
    raise RuntimeError("unexpected dry run state")
y, expected, invoke = exercise(stage == "negative")
snapshot = y.clone()
if torch.equal(snapshot, expected):
    raise AssertionError("a no-op would pass")
receipt = dict(case=case, stage=stage, profile=str(profile), model=rt.is_model(),
               memory=memory, elements=y.numel(), dtype=str(y.dtype))
if stage == "negative":
    kind, message = expected_error
    try:
        invoke()
    except Exception as error:
        if type(error).__name__ != kind or message not in str(error):
            raise
        receipt.update(rejected=kind, diagnostic=message, detail=str(error)[:1500])
    else:
        raise AssertionError("negative control unexpectedly compiled")
else:
    invoke()
    if not memory or not all(item.get("UB", 0) > 0 for item in memory):
        raise AssertionError("missing compiler UB metadata")
if dry:
    if not torch.equal(snapshot, y):
        raise AssertionError("compile-only changed output storage")
    receipt.update(unchanged=True)
else:
    rt.synchronize()
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    receipt.update(exact=True, ticks=int(rt.current_tick()))
print("PROBE " + json.dumps(receipt, sort_keys=True), flush=True)
