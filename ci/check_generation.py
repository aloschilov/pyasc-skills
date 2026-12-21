"""Compile each generated module and test successful builds with CaModel."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

CI = Path(__file__).resolve().parent
IMAGE = (CI / "image.txt").read_text().strip()
EXPECTED = json.loads((CI / "cases.json").read_text())
BATCHES = {"annotations": 1, "quantize": 4, "ub": 1, "loop": 4}


def classify(case, result):
    kind, text = EXPECTED[case]
    detail = result.get("detail", "")
    if result.get("error") != kind:
        return "other rejection"
    if case == "ub":
        match = re.search(r"UB overflow: (\d+) bytes are available, (\d+) bytes are used", detail)
        if match:
            limit, used = map(int, match.groups())
            if used > limit and any(m["UB"] == used for m in result["memory"]):
                return "target rejection"
    elif (text in detail and (case != "annotations" or result["quoted"])
          and (case != "loop" or result["has_while"])):
        return "target rejection"
    return "other rejection"


def run(directory, case, stage, digest):
    command = [
        "docker", "run", "--rm", "--pull=never", "--network=none", "--read-only",
        "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user=65534:65534",
        "--memory=6g", "--pids-limit=512", "--ulimit", "core=0", "--ulimit", "nofile=65536:65536",
        "--tmpfs", "/tmp:rw,exec,nosuid,size=2g,mode=1777", "-w", "/tmp",
        "-e", "HOME=/tmp", "-e", "OMP_NUM_THREADS=1", "-e", "PYASC_CACHE_DIR=/tmp/cache",
        "-e", "PYASC_DUMP_PATH=/tmp/dumps",
        "-v", f"{directory}/candidate.py:/candidate/candidate.py:ro",
        "-v", f"{CI}/generated_probe.py:/probe.py:ro",
    ]
    if stage == "compile":
        command += ["-e", "PYASC_DRY_RUN=1"]
    command += [IMAGE, "timeout", "-k", "10", "360", "python3.11", "-IB",
                "/probe.py", case, stage]
    with (directory / (stage + ".log")).open("wb") as stream:
        process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    lines = (directory / (stage + ".log")).read_text(errors="replace").splitlines()
    results = [json.loads(line[7:]) for line in lines if line.startswith("RESULT ")]
    if len(results) != 1:
        raise ValueError(f"{stage} failed without a unique result (exit {process.returncode})")
    result = results[0]
    if (result["case"], result["stage"], result["sha256"]) != (case, stage, digest):
        raise ValueError("Wrong result identity")
    if process.returncode == 1 and result.get("error") == "Mismatch":
        return "compile modified output" if stage == "compile" else "output mismatch"
    if process.returncode == 1 and stage == "compile" and "error" in result:
        return classify(case, result)
    if process.returncode or "error" in result:
        raise ValueError(f"{stage} failed (exit {process.returncode})")
    if result["checked"] != (1 if stage == "compile" else BATCHES[case]):
        raise ValueError("Incomplete coverage")
    return "passed"


def main(root):
    if not re.fullmatch(r"ghcr.io/compiler-team-ru/pyasc-sim-dev@sha256:[a-f0-9]{64}", IMAGE):
        raise ValueError("Invalid image pin")
    if subprocess.run(["docker", "image", "inspect", IMAGE], stdout=subprocess.DEVNULL).returncode:
        subprocess.run(["docker", "pull", IMAGE], check=True)
    summary = {}
    for case in BATCHES:
        folder = root / case
        try:
            digest = json.loads((folder / "generation.json").read_text())["source_sha256"]
            if hashlib.sha256((folder / "candidate.py").read_bytes()).hexdigest() != digest:
                raise ValueError("Stale generated file")
            outcome = run(folder, case, "compile", digest)
            if outcome == "passed":
                outcome = run(folder, case, "camodel", digest)
        except (OSError, ValueError, KeyError) as error:
            outcome = "unverified"
            (root / f"{case}.error").write_text(str(error))
        summary[case] = outcome
        print(case, outcome, flush=True)
        (root / "summary.json").write_text(json.dumps(dict(image=IMAGE, cases=summary), indent=2))
    return any(s != "passed" for s in summary.values())


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).resolve()))
