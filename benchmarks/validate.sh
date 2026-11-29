#!/bin/bash
# Validation run on a multi-GPU machine: the test suite, the synthetic benchmark and (when a Bamba checkpoint directory is given) the
# real-checkpoint benchmark. Fail-fast: a stage that fails ends the run, and COMPLETE.json is written only when every stage succeeded
# AND its report passed the acceptance rules of benchmarks/accept.py (exact weights, exact placement parity, declared reference tolerance).
# Every run gets its own directory; nothing from an earlier run is deleted or overwritten.
#
#   benchmarks/validate.sh OUT_ROOT [BAMBA_DIR [RESEARCH_FORWARD_DIR]]
#   env: PYTHON (default .venv/bin/python), DEVICES (default: every visible GPU), SYNTH_DIR (default OUT_ROOT/synthetic_checkpoint)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT_ROOT=${1:?usage: validate.sh OUT_ROOT [BAMBA_DIR [RESEARCH_FORWARD_DIR]]}
BAMBA=${2:-}
RESEARCH=${3:-}
PY=${PYTHON:-.venv/bin/python}
RUN="$OUT_ROOT/run_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$RUN"
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
N=$($PY -c "import torch; print(torch.cuda.device_count())")
DEVICES=${DEVICES:-$(seq -s ' ' -f 'cuda:%g' 0 $((N - 1)))}
SYNTH=${SYNTH_DIR:-$OUT_ROOT/synthetic_checkpoint}
$PY -c "import json, paramplane.diagnostics as d; json.dump(d.provenance(), open('$RUN/provenance.json', 'w'), indent=1)"
echo "run directory: $RUN (GPUs: $N)"

echo "stage 1: tests"
$PY -m pytest tests --cuda -v -rs -p no:cacheprovider > "$RUN/pytest.log" 2>&1 || { echo "FAILED: tests (see $RUN/pytest.log)"; exit 1; }
tail -1 "$RUN/pytest.log"

echo "stage 2: synthetic benchmark"
$PY benchmarks/synthetic.py --dir "$SYNTH" --devices $DEVICES > "$RUN/synthetic.log" 2>&1 || { echo "FAILED: synthetic benchmark (see $RUN/synthetic.log)"; exit 1; }
cp "$SYNTH/report.json" "$RUN/synthetic_report.json"
$PY benchmarks/accept.py synthetic "$RUN/synthetic_report.json" --devices "$(echo $DEVICES | wc -w)" | tee "$RUN/accept_synthetic.txt"

if [ -n "$BAMBA" ]; then
  echo "stage 3: Bamba benchmark"
  REF=$(echo $DEVICES | awk '{print $NF}')
  USE=$(echo $DEVICES | awk '{n = NF > 4 ? 4 : NF; for (i = 1; i <= n; i++) printf "%s ", $i}')
  $PY benchmarks/bamba_real.py --dir "$BAMBA" --devices $USE --reference-device "$REF" --report "$RUN/bamba_report.json" ${RESEARCH:+--research-forward "$RESEARCH"} > "$RUN/bamba.log" 2>&1 \
    || { echo "FAILED: Bamba benchmark (see $RUN/bamba.log)"; exit 1; }
  $PY benchmarks/accept.py bamba "$RUN/bamba_report.json" --devices "$(echo $USE | wc -w)" ${RESEARCH:+--research} | tee "$RUN/accept_bamba.txt"
fi

# a clean teardown is part of the result: the CUDA runtime warns when a producer exits while a consumer still maps its memory
WARN=$(cat "$RUN"/*.log | grep -c "Producer process has been terminated" || true)
$PY - "$RUN" "$WARN" <<'PYEOF'
import hashlib, json, os, sys, time
run, warn = sys.argv[1], int(sys.argv[2])
files = {f: hashlib.sha256(open(os.path.join(run, f), "rb").read()).hexdigest() for f in sorted(os.listdir(run))}
ok = warn == 0
json.dump({"complete": True, "clean_teardown": ok, "ipc_lifetime_warnings": warn, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": files},
          open(os.path.join(run, "COMPLETE.json"), "w"), indent=1)
print("all stages succeeded;", "teardown clean" if ok else f"BUT {warn} CUDA IPC lifetime warnings in the logs")
sys.exit(0 if ok else 2)
PYEOF
