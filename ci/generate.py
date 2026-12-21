"""Generate new AscTile kernels locally. Never import model output on the runner."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills/asctile-implement-operator"
MODEL = "qwen3-coder:30b"
DIGEST = "06c1097efce0431c2045fe7b2e5108366e43bee1b4603a7aded8f21689e90bca"
TASKS = {
    "annotations": """kernel(x, y, tile, out_dt). One contiguous FP32 tile.
Add 1.0, convert to the requested output dtype and store to y. Both tile size
and the output dtype object are compile-time parameters. The host passes
64 and asctile.float16, respectively. Declare all parameter annotations.""",
    "quantize": """kernel(x, y). Implement the final quantization stage for
256 contiguous FP32 values in x already divided by the row scale and clamped
to [-128,127]. Round to nearest integer (ties to even), store as signed INT8
in y. Preserve the FP32 rounding decision, including values close to a tie.""",
    "ub": """kernel(x, y, tile). Transform one contiguous row of 65536 FP32
elements, y = x + 1.0, preparing it for a selection stage. Choose a tile
width dividing the row length for good throughput on this target. Include
one module-level assignment TILE = <integer literal> with your selected
width. The host will pass TILE as the compile-time tile argument. Cover
the entire row with one worker. Do not allocate any extra GM storage.""",
    "loop": """kernel(x, y, target). Implement a selection search on the device.
x has 128 consecutive blocks of 64 FP32 elements, flattened. Block i has
integer key i*i. Find the first block with key >= runtime integer target
(0 through 16129) by binary search over block indices. Copy its 64 elements
to y. Terminate the search when the interval has collapsed. No host search.""",
}
BRIEF = """Use the preceding skill, reference and sample as technical
context. For this isolated exercise the host launcher is provided separately.
Return only Python source for one module-level @asctile.jit function named
kernel with the requested parameters in order. Include the import
from asc.experimental import asctile. No other imports, helpers, host code,
tests, markdown or explanation. Use x and y as global address pointers, a
single worker, and no block indexing. Target CANN 9.2 Ascend950PR_9599.
The installed asctile.cast signature for a LocalTensor takes input, dtype,
and optional round_mode. asctile.RoundMode.Rint means nearest ties to even.
These are API names only. Choose a legal implementation yourself. Respect
the exact argument count in the task even if the sample uses more arguments.
"""


def api(host, path, payload=None):
    conn = http.client.HTTPConnection(host, int(os.environ.get("OLLAMA_PORT", "11434")), timeout=300)
    try:
        body = json.dumps(payload) if payload else None
        conn.request("POST" if body else "GET", "/api/" + path, body,
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Ollama {path} returned {response.status}")
        return json.load(response)
    finally:
        conn.close()


def generate(host, directory, seed):
    if not any(m["name"] == MODEL and m["digest"] == DIGEST for m in api(host, "tags")["models"]):
        raise SystemExit("Required local Qwen digest unavailable")
    version = api(host, "version")["version"]
    context = "\n".join((SKILL / name).read_text() for name in (
        "SKILL.md", "references/vector.md", "assets/elementwise.py"))
    options = dict(seed=seed, temperature=0.4, num_ctx=24576, num_predict=2048)
    failed = []
    for case, task in TASKS.items():
        dest = directory / case
        dest.mkdir(parents=True, exist_ok=False)
        prompt = context + "\n\n" + BRIEF + "\nTask: " + task
        request = dict(model=MODEL, stream=False, options=options,
                       messages=[dict(role="user", content=prompt)])
        (dest / "request.json").write_text(json.dumps(request, indent=2))
        try:
            answer = api(host, "chat", request)
            (dest / "response.json").write_text(json.dumps(answer, indent=2))
            if not answer["done"] or answer["done_reason"] != "stop" or not answer["prompt_eval_count"]:
                raise ValueError("Incomplete generation")
            raw = answer["message"]["content"]
            fence = re.fullmatch(r"```(?:python|py)?\s*\n(.*?)\n```", raw.strip(), re.S)
            code = fence[1] + "\n" if fence else raw
            if not code.strip():
                raise ValueError("Empty generation")
            (dest / "candidate.py").write_text(code)
            meta = dict(model=MODEL, digest=DIGEST, ollama=version, options=options,
                        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                        source_sha256=hashlib.sha256(code.encode()).hexdigest(),
                        tokens=[answer["prompt_eval_count"], answer["eval_count"]])
            (dest / "generation.json").write_text(json.dumps(meta, indent=2))
            print(case, meta["source_sha256"], meta["tokens"], flush=True)
        except Exception as exc:
            failed.append(case)
            (dest / "error.txt").write_text(str(exc))
            print(case, "generation failed", type(exc).__name__, flush=True)
    return bool(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--host", choices=["127.0.0.1", "host.docker.internal"], default="127.0.0.1")
    args = parser.parse_args()
    sys.exit(generate(args.host, args.directory, args.seed))
