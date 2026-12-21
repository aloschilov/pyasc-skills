#!/usr/bin/env bash
# Run from any directory. Optional probe names select an investigation subset.
set -euo pipefail
cd "$(dirname "$0")/.."
image=$(cat ci/image.txt)
[[ $image =~ ^ghcr\.io/compiler-team-ru/pyasc-sim-dev@sha256:[0-9a-f]{64}$ ]] || exit 2
out=${EVIDENCE_DIR:-"$PWD/ci-results"}
mkdir -p "$out"
python3 -IB ci/package.py --manifest > "$out/sources.json"
: > "$out/camodel.log"
: > "$out/compile.log"
printf 'image=%s\n' "$image" | tee "$out/runtime.txt"
docker image inspect "$image" >/dev/null 2>&1 || docker pull "$image"
docker image inspect --format 'id={{.Id}} platform={{.Os}}/{{.Architecture}}' "$image" | tee -a "$out/runtime.txt"
for phase in compile camodel; do
  docker run --rm --pull=never --network none --cap-drop=ALL --security-opt=no-new-privileges \
    --ulimit nofile=65536:65536 --ulimit core=0 --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -w /tmp \
    -v "$PWD/ci:/src/ci:ro" -v "$PWD/skills:/src/skills:ro" \
    "$image" timeout --kill-after=10s 600 python3.11 -B /src/ci/suite.py "$phase" "$@" \
    2>&1 | tee "$out/$phase.log"
done
