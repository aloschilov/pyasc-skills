"""Validate the three-skill distribution and package a complete tested run."""
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "skills"
CI = ROOT / "ci"
NAMES = {"asctile-" + role + "-operator" for role in ("design", "implement", "verify")}
OUTPUTS = {
    "annotations": (64, "torch.float32"),
    "quantize": (256, "torch.int8"),
    "ub": (65536, "torch.float32"),
    "loop": (128, "torch.float32"),
    "asset": (97, "torch.float32"),
}
REQUIRED = set(OUTPUTS)


def require(condition, reason):
    if not condition:
        raise SystemExit(reason)


def files():
    require({p.parent.name for p in SKILLS.glob("*/SKILL.md")} == NAMES,
            "Incomplete skill set")
    for path in sorted(SKILLS.rglob("*")):
        require(not path.is_symlink(), f"Unexpected symlink: {path}")
        if path.is_dir():
            continue
        require(path.relative_to(SKILLS).parts[0] in NAMES and path.suffix in {".md", ".py"},
                f"Unexpected distribution file: {path}")
        text = path.read_text()
        if path.name == "SKILL.md":
            header = text.split("\n---\n", 1)
            require(len(header) == 2 and text.startswith("---\n")
                    and f"name: {path.parent.name}" in header[0].splitlines()
                    and re.search(r"^description: \S", header[0], re.M), f"Invalid metadata: {path}")
        if path.suffix == ".py":
            ast.parse(text, filename=str(path))
        yield path
    yield ROOT / "README.md"


def manifest():
    inputs = list(files()) + sorted(p for p in CI.rglob("*") if p.is_file())
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in inputs}


def verify_evidence(directory):
    require(json.loads((directory / "sources.json").read_text()) == manifest(),
            "Evidence belongs to a different source tree")
    expected = json.loads((CI / "cases.json").read_text())
    require(set(expected) == REQUIRED and expected["asset"] is None and
            all(expected[k] for k in REQUIRED - {"asset"}), "Incomplete control inventory")
    pin = (CI / "image.txt").read_text().strip()
    require((directory / "runtime.txt").read_text().splitlines()[0] == "image=" + pin,
            "Image mismatch")
    compiled = {}
    for phase in ("compile", "camodel"):
        wanted = {(name, phase) for name in REQUIRED}
        if phase == "compile":
            wanted.update((name, "negative") for name in REQUIRED - {"asset"})
        for line in (directory / (phase + ".log")).read_text().splitlines():
            require(not line.startswith("FAIL "), line)
            if not line.startswith("PASS "):
                continue
            r = json.loads(line[5:])
            name, stage = r["case"], r["stage"]
            require((name, stage) in wanted, "Unexpected or duplicate receipt")
            wanted.remove((name, stage))
            source = (CI / "probes" / (name + ".py")).read_bytes()
            require(r["sha256"] == hashlib.sha256(source).hexdigest(), "Stale probe")
            require(r["model"] is True and r["profile"] == "Platform.Ascend950PR_9599",
                    "Incorrect simulator")
            require((r["elements"], r["dtype"]) == OUTPUTS[name], "Incorrect output size or dtype")
            if name == "ub":
                size = 524288 if stage == "negative" else 8192
                require([m["UB"] for m in r["memory"]] == [size], "Incorrect tile footprint")
            if stage == "negative":
                require([r["rejected"], r["diagnostic"]] == expected[name], "Wrong rejection")
            else:
                require(r["memory"] and all(m["UB"] > 0 for m in r["memory"]), "No UB evidence")
                if stage == "compile":
                    compiled[name] = r["memory"]
                else:
                    require(compiled[name] == r["memory"], "Different compiler memory footprint")
                    require(r["ticks"] > 0, "No simulator ticks")
                    require(r["driver_soc"] == ["Ascend950PR_9589"], "Unexpected simulator driver")
            require(r["exact" if phase == "camodel" else "unchanged"] is True, "Missing check")
        require(not wanted, f"Missing receipts: {sorted(wanted)}")


def main():
    paths = list(files())
    if sys.argv[1:] == ["--manifest"]:
        print(json.dumps(manifest(), indent=2, sort_keys=True))
        return
    if sys.argv[1:] == ["--check"]:
        print(f"Validated {len(paths)} distribution files")
        return
    if len(sys.argv) != 3:
        raise SystemExit("usage: package.py --check | --manifest | EVIDENCE_DIR OUTPUT_DIR")
    evidence, out = map(Path, sys.argv[1:])
    verify_evidence(evidence)
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "pyasc-skills.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for path in paths:
            info = zipfile.ZipInfo(path.relative_to(ROOT).as_posix())
            info.external_attr = 0o100644 << 16
            bundle.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(archive) as bundle:
        require(bundle.testzip() is None, "Damaged distribution")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (out / "SHA256SUMS").write_text(f"{digest}  {archive.name}\n")
    print(f"Packaged {len(paths)} files: {digest}")


if __name__ == "__main__":
    main()
