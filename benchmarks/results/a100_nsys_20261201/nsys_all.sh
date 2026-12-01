#!/bin/bash
# Nsight captures of the 4-layer trace: profiled runs, kept apart from the timing runs.
cap() {   # name backend layout
  nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o /tmp/ppn/$1 --force-overwrite true $PY trace_forward.py --dir /tmp/pp/bamba --endpoint /tmp/ppt/t \
    --devices cuda:0 cuda:1 cuda:2 cuda:3 --layers 4 --block 64 --repeats 5 --backends $2 --layouts $3 --nvtx --no-trace --out /tmp/ppn/out_$1 2>&1 | grep -E "resident:|serial sum|rror" | cut -c1-200
  nsys export --type sqlite --force-overwrite true -o /tmp/ppn/$1.sqlite /tmp/ppn/$1.nsys-rep >/dev/null 2>&1
  echo "--- $1"; $PY nsys_analyze.py /tmp/ppn/$1.sqlite --json ~/paramplane-runs/nsys/$1.json | cut -c1-200
  cp /tmp/ppn/$1.nsys-rep ~/paramplane-runs/nsys/
}
mkdir -p /tmp/ppn /tmp/ppt ~/paramplane-runs/nsys
cd /tmp/pp/src/benchmarks; export PYTHONPATH=../src:/tmp/pp/nvsite:/tmp/pp/site
SUF=$1; shift
while [ $# -gt 0 ]; do cap ${1}_${2}_$SUF $1 $2; shift 2; done
