#!/bin/bash
cd ~/paramplane; export PYTHONPATH=src:$HOME/third_party/mamba
rm -f /dev/shm/paramplane-*
.venv/bin/python -m pytest tests --cuda -v -rs -p no:cacheprovider > ~/pytest_h200.log 2>&1
.venv/bin/python benchmarks/synthetic.py --dir /tmp/pps --layers 32 --dim 16384 --devices cuda:0 cuda:1 cuda:2 cuda:3 cuda:4 cuda:5 cuda:6 cuda:7 > ~/synthetic.log 2>&1
rm -f ~/bamba/report.json
.venv/bin/python benchmarks/bamba_real.py --dir $HOME/bamba --devices cuda:0 cuda:1 cuda:2 cuda:3 --reference-device cuda:7 --research-forward $HOME/research > ~/bamba_real.log 2>&1
echo done
