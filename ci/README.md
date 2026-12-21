# Compiler and simulator qualification

The **Compile and CaModel** job checks all three skill descriptors, parses Python assets, then runs the tests in a digest-pinned CPU image. It uses the same development image as [pyasc-skill-stack CI](https://github.com/aloschilov/pyasc-skill-stack/blob/795cfdef543f0b288bd65d2fa4372abe84e9e724/reference/images/ENV.json). The tested configuration is Linux ARM64, CANN 9.2, Python 3.11, CPU Torch and CaModel. PyAsc is configured for `Ascend950PR_9599`. The shipped simulator driver reports `Ascend950PR_9589` via `halGetSocVersion`. The job records and checks both identifiers separately. This establishes reproducibility in this image only. Docker needs network access only to fetch the image. No device passthrough, model service, or evaluation account is required.

From a clean checkout with Bash, Python 3.10+ and Docker, run the full qualification and build the same archive locally.

```bash
bash ci/run.sh
python3 -IB ci/package.py ci-results dist
(cd dist && sha256sum -c SHA256SUMS)
```

For a single issue run e.g. `EVIDENCE_DIR=/tmp/ub-repro bash ci/run.sh ub`. Subsets cannot produce a release. Each child process has a 240-second timeout and a fresh cache. If the image or runtime is unavailable the job fails.

| Probe | Negative control | Positive control checked against CPU Torch |
|---|---|---|
| [#7](https://github.com/compiler-team-ru/pyasc-skills/issues/7) `annotations` | String annotation fails during JIT argument splitting | Real ConstExpr type, 64 elements |
| [#8](https://github.com/compiler-team-ru/pyasc-skills/issues/8) `quantize` | Direct FP32 to INT8 Rint fails lowering | FP16 intermediate, all 256 already integral INT8 values |
| [#9](https://github.com/compiler-team-ru/pyasc-skills/issues/9) `ub` | 524288 B requested vs 253952 B available | 1024-element tile, 8192 B used, 65536 outputs |
| [#10](https://github.com/compiler-team-ru/pyasc-skills/issues/10) `loop` | Runtime while rejected in JIT | Two 64-element chunks via asctile.range |
| asset | No synthetic negative | Repository elementwise_flat, 64 full elements and 33 tail elements |

**Closing a regression.** Require the exact negative signature, an unchanged output during dry compilation, compiler memory metadata and a separate synchronized CaModel result with exact output. Keep the fixture and add a concrete skill change or a generation guard plus evidence from the revised skill on the affected pattern. A green synthetic control alone cannot show that a model now avoids a bad pattern. These are small mechanisms extracted from failures. They establish neither full CANNBench operator accuracy nor hardware performance. Revalidate each control explicitly before updating the image pin.

**Local model review.** On a machine with local Ollama and the qwen3-coder:30b digest pinned in local_review.py, run `python3 -IB ci/local_review.py > review.json`. This optional four-choice diagnostic reads the Implement skill and vector reference. It records the prompt hash, model digest, choices and mismatches. A mismatch exits 1. No model response is executed, no remote fallback is used, and this diagnostic cannot grant a pass. Full model regeneration is outside the deterministic CI test.

## Fresh generation with local Qwen

**Generate and test Qwen kernels** requests Python source for four reduced tasks from local Ollama. Each request includes the current Implement skill, vector reference and elementwise asset, a small API note and a task-specific ABI. The model receives no candidate answers, fixed probes or expected diagnostics. It writes one JIT kernel per task. The harness supplies host arguments and independent reference tensors.

Use the local `qwen3-coder:30b` digest in [generate.py](generate.py). From the repository root, choose a fresh directory per seed.

```bash
python3 -IB ci/generate.py generation-results --seed 19
python3 -IB ci/check_generation.py generation-results
```

Local runs default to loopback. The Docker Desktop runner uses `--host host.docker.internal` and needs the additional `pyasc-qwen` label. Set `OLLAMA_PORT` in the runner environment for a non-default local port. An absent model or incomplete generation fails the job. No remote model fallback is configured. A fixed seed does not guarantee identical output across runs.

| Case | Generated decision | Checked domain |
|---|---|---|
| #7 | Annotate compile-time tile and dtype parameters | Add one to 64 FP32 elements and convert to FP16 |
| #8 | Select an integer conversion with nearest-even rounding | 256 integral FP32 values, 255 ties with neighbours and three boundary checks, all pre-clamped |
| #9 | Choose TILE and cover a full row with one worker | All 65536 FP32 outputs, including tiles after the first |
| #10 | Search by runtime key, then copy one block | First square at least 0, 49, 50 or 16129 among indices 0 through 127 |

The raw response and extracted source are retained. Only an enclosing Markdown code fence may be removed. The runner checks source hashes and launches each stage in a fresh unprivileged, network-disabled, read-only container with temporary storage. Only the candidate and test driver are mounted, both read-only. The Python syntax filter limits scope. Run on an isolated disposable worker appropriate for untrusted code.

The job attempts every case. Only successful compilation followed by exact synchronized CaModel checks passes. A matching rejection is a **failure** of generation. An unrelated error, output mismatch or missing result also fails and is reported separately. Consult the per-stage logs for compiler messages and UB sizes. The artifact includes the prompt, generation settings, Ollama version, source hash and summary. The fixed checks still run after generation failures and release uploads require both jobs to pass.

These are single-turn generation tests. They do not replay the historical GLM agent sessions, test the full operators, measure failure probabilities or establish that a specific skill caused the error. To evaluate a fix, compare matched tasks and seeds before and after the change, retaining drafts separately from final deliveries.

## Self-hosted runner

Use an ephemeral Linux ARM64 runner labelled `pyasc-camodel` registered to the repository running the workflow. A runner registered to a different repository cannot pick up this job. Install Bash, Docker CLI, Python 3.10+ and sha256sum. Preload the image from `ci/image.txt` or grant the Docker daemon pull access. For a containerized runner on Docker Desktop, mount the runner work directory at the same absolute path on both sides so the sibling containers see the checkout.

Only run reviewed code on the Docker host. Access to the Docker socket grants control of the daemon. Restrict runner access and workflow approvals at repository level. The same-repository PR condition alone cannot protect against a modified workflow. For a fork, review the exact commit and run on its own isolated runner or push the reviewed commit to a trusted `ci/**` branch. Verify the run SHA before merging. A skipped fork PR job is insufficient evidence.

**Delivery.** Same-repository pull requests, pushes to `ci/**` branches and manual runs validate the archive without publishing it. A green main push or version tag also uploads the tested skills ZIP and SHA-256 manifest as a GitHub Actions artifact. Logs and input hashes are retained for 30 days. A failed job never delivers a package. The workflow does not modify repository settings.
