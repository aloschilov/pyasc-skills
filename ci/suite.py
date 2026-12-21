"""Run inside the pinned container. Every failed case fails the suite."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

root = Path(__file__).parent
cases = json.loads((root / "cases.json").read_text())
probes = {p.stem for p in (root / "probes").glob("*.py")}
if not cases or set(cases) != probes:
    raise SystemExit("probe inventory does not match cases.json")
phase, *subset = sys.argv[1:]
if phase not in {"compile", "camodel"} or set(subset) - probes:
    raise SystemExit("unknown phase or case")
failed = []
for case in subset or cases:
    stages = ["negative", "compile"] if phase == "compile" and cases[case] else [phase]
    for stage in stages:
        print(f"START {case} {stage}", flush=True)
        try:
            with tempfile.TemporaryDirectory() as work:
                env = dict(os.environ, HOME=work, PYASC_CACHE_DIR=work + "/cache",
                           PYASC_DUMP_PATH=work + "/dumps", OMP_NUM_THREADS="1")
                env.pop("PYASC_DRY_RUN", None)
                if stage != "camodel":
                    env["PYASC_DRY_RUN"] = "1"
                proc = subprocess.run([sys.executable, "-B", str(root / "probe.py"), case, stage],
                                      cwd=work, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, timeout=240)
            lines = [line[6:] for line in proc.stdout.splitlines() if line.startswith("PROBE ")]
            if proc.returncode or len(lines) != 1:
                print(proc.stdout[-6000:])
                raise RuntimeError(f"exit {proc.returncode}, {len(lines)} receipts")
            data = json.loads(lines[0])
            if stage == "camodel":
                data["driver_soc"] = sorted(set(re.findall(
                    r"halGetSocVersion soc_version:(\w+)", proc.stdout)))
            if (data["case"], data["stage"]) != (case, stage):
                raise ValueError("receipt mismatch")
            data["sha256"] = hashlib.sha256((root / "probes" / (case + ".py")).read_bytes()).hexdigest()
            print("PASS " + json.dumps(data, sort_keys=True), flush=True)
        except Exception as error:
            failed.append(f"{case}/{stage}")
            print(f"FAIL {case} {stage} {error}", flush=True)
if failed:
    raise SystemExit("Failed: " + ", ".join(failed))
