#!/bin/bash
# Start an MPS control daemon for this job step only, run the given command with it, then stop it. Everything lives in one srun
# step: when the step ends, nothing of MPS is left on the node.
export CUDA_MPS_PIPE_DIRECTORY=/tmp/pp-mps/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/pp-mps/log
rm -rf /tmp/pp-mps; mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
which nvidia-cuda-mps-control || { echo "NO MPS BINARY"; exit 3; }
nvidia-smi --query-gpu=compute_mode --format=csv,noheader | sort | uniq -c
nvidia-cuda-mps-control -d || { echo "MPS DAEMON DID NOT START"; exit 4; }
sleep 2
echo "MPS control daemon: $(pgrep -u $USER -f nvidia-cuda-mps-control | tr '\n' ' ')"
"$@"
code=$?
echo "MPS servers while running: $(pgrep -u $USER -f nvidia-cuda-mps-server | wc -l)"
echo quit | nvidia-cuda-mps-control
sleep 3
echo "after quit: control $(pgrep -u $USER -f nvidia-cuda-mps-control | wc -l), server $(pgrep -u $USER -f nvidia-cuda-mps-server | wc -l)"
tail -5 $CUDA_MPS_LOG_DIRECTORY/control.log 2>/dev/null | cut -c1-200
exit $code
