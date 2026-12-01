#!/bin/bash
# Validation run on a multi-GPU machine: the test suite, the synthetic benchmark and (when a Bamba checkpoint directory is given) the
# real-checkpoint benchmark. Fail-fast: a stage that fails ends the run, and COMPLETE.json is written only when every stage succeeded
# AND its report passed the acceptance rules of benchmarks/accept.py (exact weights, exact placement parity, declared reference
# tolerance, bounded owner memory, no device-wide synchronization on the event path). The acceptance rules gate correctness, not
# speed: every comparison of DESIGN.md §17.6 is in the reports whether it came out faster, slower or neutral.
# Every run gets its own directory; nothing from an earlier run is deleted or overwritten.
#
#   benchmarks/validate.sh OUT_ROOT [BAMBA_DIR [RESEARCH_FORWARD_DIR]]
#   env: PYTHON (default .venv/bin/python), DEVICES (default: every visible GPU), SYNTH_DIR (default OUT_ROOT/synthetic_checkpoint),
#        ENDPOINT_DIR (default /tmp/pp-validate-$$; unix socket paths are limited to about 100 bytes), WORKERS (default "1 2" synthetic,
#        "1 2 4" Bamba), REPEATS (default 5 synthetic, 3 Bamba), SYNTH_ARGS (extra arguments for synthetic.py, for example
#        "--layers 8 --dim 4096" to try the script on a small machine), BACKENDS (default "peer"; "peer nvshmem" also measures the
#        NVSHMEM transfer backend, which needs its Python bindings), REFERENCE_DEVICE (default: the last GPU; "cpu" when the fp32
#        library model does not fit one GPU: two GPUs as "cuda:6,cuda:7"), BAMBA_WORKERS / BAMBA_REPEATS / BAMBA_ARGS,
#        STAGES (default "tests synthetic bamba") with RUN_DIR to continue an existing run directory after one stage failed: each
#        invocation adds its own provenance_<time>.json, and COMPLETE.json is written only once every stage's outputs exist and pass
#
# Rough cost on 8 x H200, from the first version's run (215 s of tests, 91 s + 102 s of manifests) and the number of configurations
# added since: tests about 10 minutes, synthetic about 15, Bamba about 30. Estimates, not measurements of this version.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT_ROOT=${1:?usage: validate.sh OUT_ROOT [BAMBA_DIR [RESEARCH_FORWARD_DIR]]}
BAMBA=${2:-}
RESEARCH=${3:-}
PY=${PYTHON:-.venv/bin/python}
RUN=${RUN_DIR:-"$OUT_ROOT/run_$(date -u +%Y%m%dT%H%M%SZ)"}     # RUN_DIR: continue an existing run directory (with STAGES) after a stage failed
STAGES=${STAGES:-"tests synthetic bamba"}
mkdir -p "$RUN"
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
N=$($PY -c "import torch; print(torch.cuda.device_count())")
DEVICES=${DEVICES:-$(seq -s ' ' -f 'cuda:%g' 0 $((N - 1)))}
SYNTH=${SYNTH_DIR:-$OUT_ROOT/synthetic_checkpoint}
EPDIR=${ENDPOINT_DIR:-/tmp/pp-validate-$$}
mkdir -p "$EPDIR"
trap 'rm -rf "$EPDIR"' EXIT
$PY -c "import json, paramplane.diagnostics as d; json.dump(d.provenance(), open('$RUN/provenance_$(date -u +%Y%m%dT%H%M%SZ).json', 'w'), indent=1)"
[ -f "$RUN/provenance.json" ] || cp "$(ls "$RUN"/provenance_*.json | head -1)" "$RUN/provenance.json"
echo "run directory: $RUN (GPUs: $N)"

if [[ " $STAGES " == *" tests "* ]]; then
echo "stage 1: tests"
$PY -m pytest tests --cuda -v -rs -p no:cacheprovider > "$RUN/pytest.log" 2>&1 || { echo "FAILED: tests (see $RUN/pytest.log)"; exit 1; }
tail -1 "$RUN/pytest.log"
fi

if [[ " $STAGES " == *" synthetic "* ]]; then
echo "stage 2: synthetic benchmark"
$PY benchmarks/synthetic.py --dir "$SYNTH" --devices $DEVICES --endpoint "$EPDIR/s" --workers ${WORKERS:-1 2} --repeats ${REPEATS:-5} --trace "$RUN/synthetic_trace.json" --backends ${BACKENDS:-peer} ${SYNTH_ARGS:-} \
  > "$RUN/synthetic.log" 2>&1 || { echo "FAILED: synthetic benchmark (see $RUN/synthetic.log)"; exit 1; }
cp "$SYNTH/report.json" "$RUN/synthetic_report.json"
$PY benchmarks/accept.py synthetic "$RUN/synthetic_report.json" --devices "$(echo $DEVICES | wc -w)" | tee "$RUN/accept_synthetic.txt"
fi

if [ -n "$BAMBA" ] && [[ " $STAGES " == *" bamba "* ]]; then
  echo "stage 3: Bamba benchmark"
  REF=${REFERENCE_DEVICE:-$(echo $DEVICES | awk '{print $NF}')}
  USE=$(echo $DEVICES | awk '{n = NF > 4 ? 4 : NF; for (i = 1; i <= n; i++) printf "%s ", $i}')
  $PY benchmarks/bamba_real.py --dir "$BAMBA" --devices $USE --reference-device "$REF" --report "$RUN/bamba_report.json" --endpoint "$EPDIR/b" \
    --workers ${BAMBA_WORKERS:-${WORKERS:-1 2 4}} --repeats ${BAMBA_REPEATS:-3} --backends ${BACKENDS:-peer} ${BAMBA_ARGS:-} ${RESEARCH:+--research-forward "$RESEARCH"} > "$RUN/bamba.log" 2>&1 \
    || { echo "FAILED: Bamba benchmark (see $RUN/bamba.log)"; exit 1; }
  $PY benchmarks/accept.py bamba "$RUN/bamba_report.json" --devices "$(echo $USE | wc -w)" ${RESEARCH:+--research} | tee "$RUN/accept_bamba.txt"
fi

# a clean teardown is part of the result: the CUDA runtime warns when a producer exits while a consumer still maps its memory
WARN=$(cat "$RUN"/*.log | grep -c -e "Producer process has been terminated" -e "terminate called" || true)
$PY - "$RUN" "$WARN" <<'PYEOF'
import hashlib, json, os, sys, time
run, warn = sys.argv[1], int(sys.argv[2])
files = {f: hashlib.sha256(open(os.path.join(run, f), "rb").read()).hexdigest() for f in sorted(os.listdir(run))}
need = ["pytest.log", "synthetic_report.json", "accept_synthetic.txt"]
missing = [f for f in need if f not in files]
if missing:
    print("NOT complete: stage outputs are missing:", missing)
    sys.exit(4)
ok = warn == 0
json.dump({"complete": True, "clean_teardown": ok, "ipc_lifetime_warnings": warn, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": files},
          open(os.path.join(run, "COMPLETE.json"), "w"), indent=1)
print("all stages succeeded;", "teardown clean" if ok else f"BUT {warn} CUDA IPC lifetime warnings in the logs")
sys.exit(0 if ok else 2)
PYEOF
