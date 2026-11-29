"""One owner, several independent workers, one copy of the weights.

    python examples/single_gpu.py                 # cuda:0
    python examples/single_gpu.py --device cpu    # the host-memory backend, no GPU needed

The script plays both roles for brevity; in practice the owner is started once (`paramplane serve ...`) and each worker is its own
program that only needs the endpoint.
"""
import argparse
import multiprocessing as mp
import os
import tempfile

import torch
from torch import nn

from paramplane import Client, Placement, Service, status
from paramplane.adapters import empty_parameters, module


class Net(nn.Module):
    def __init__(self, d=256, layers=4):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(d, d) for _ in range(layers))

    def forward(self, x):
        for layer in self.layers:
            x = torch.tanh(layer(x))
        return x


def skeleton():
    with empty_parameters():                      # the worker builds the structure only; no parameter is allocated or initialised
        return Net()


def worker(endpoint, device, checkpoint_id, seed, out):
    torch.manual_seed(seed)
    with Client.connect(endpoint, device=device, expected_checkpoint=checkpoint_id) as client:
        model = client.wrap(module(skeleton), execution="model")
        x = torch.randn(8, 256, device=client.backend.torch_device(client.device))
        y = model(x)                              # this worker's own inputs, activations and state
        out.put((seed, float(y.abs().mean()), torch.cuda.memory_allocated() if device.startswith("cuda") else 0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    torch.manual_seed(0)
    checkpoint = Net().state_dict()               # or a directory of .safetensors files
    endpoint = os.path.join(tempfile.mkdtemp(prefix="pp", dir="/tmp"), "net.sock")
    with Service.from_checkpoint(checkpoint, Placement.shared_resident(a.device)).start(endpoint) as service:
        print("serving", service.manifest.total_bytes, "bytes as", service.manifest.identity[:12], "on", a.device)
        ctx = mp.get_context("spawn")
        out = ctx.Queue()
        procs = [ctx.Process(target=worker, args=(endpoint, a.device, service.manifest.identity, seed, out)) for seed in range(3)]
        [p.start() for p in procs]
        [p.join() for p in procs]
        for seed, mean, allocated in sorted(out.get() for _ in procs):
            print(f"worker {seed}: mean |y| {mean:.4f}; GPU bytes allocated by the worker {allocated} (activations only)")
        st = status(endpoint, verify=True)["owners"][0]
        print("sessions served:", st["sessions_total"], "| weights intact:", st["verify"]["intact"])
