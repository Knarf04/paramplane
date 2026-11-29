"""Two owners. Either each holds a full copy (replicated), or each holds half of the bytes and materializes units for its local
workers from both halves (sharded_stream).

    python examples/two_gpu.py --mode replicated --devices cuda:0 cuda:1
    python examples/two_gpu.py --mode sharded_stream --devices cuda:0 cuda:1
    python examples/two_gpu.py --mode sharded_stream --devices cpu:0 cpu:1            # host-memory backend, no GPU
    python examples/two_gpu.py --mode sharded_stream --devices cuda:0 cuda:0 --same-device   # one GPU standing in for two (tests only)
"""
import argparse
import os
import tempfile

import torch
from torch import nn

from paramplane import Client, Placement, Service, status
from paramplane.adapters import empty_parameters, module, prefix_units


class Net(nn.Module):
    def __init__(self, d=256, layers=6):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(d, d) for _ in range(layers))

    def forward(self, x):
        for layer in self.layers:
            x = torch.tanh(layer(x))
        return x


def skeleton():
    with empty_parameters():
        return Net()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="sharded_stream", choices=("replicated", "sharded_stream"))
    ap.add_argument("--devices", nargs=2, default=["cuda:0", "cuda:1"])
    ap.add_argument("--same-device", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(0)
    reference = Net().eval()
    units = prefix_units(["layers.*"])            # one unit per layer, in execution order
    if a.mode == "replicated":
        placement = Placement.replicated(a.devices)
    else:
        placement = Placement.sharded_stream(a.devices, slots=2, allow_shared_device=a.same_device)
    endpoint = os.path.join(tempfile.mkdtemp(prefix="pp", dir="/tmp"), "net.sock")
    with Service.from_checkpoint(reference.state_dict(), placement, units=units).start(endpoint) as service:
        for d in service.plan.devices:
            print(f"owner {d.rank} on {d.device}: source bytes {d.source_bytes} of {service.plan.checkpoint_bytes}, slots {d.slots} x {d.slot_bytes}")
        x = torch.randn(4, 256)
        with torch.no_grad():
            want = reference(x)
        for device in dict.fromkeys(a.devices):   # a worker on each owner's device
            with Client.connect(endpoint, device=device) as client:
                model = client.wrap(module(skeleton), prefetch_depth=1)
                y = model(x.to(client.backend.torch_device(client.device)))
                print(f"worker on {device}: max |y - reference| {float((y.cpu() - want).abs().max()):.2e}")
        for o in status(endpoint, verify=True)["owners"]:
            pool = o.get("pool", {})
            print(f"owner {o['rank']}: intact {o['verify']['intact']}, bytes read from peers {o['peer_bytes']}, transfers {pool.get('fills', 0)}, prefetched and used {pool.get('prefetch_used', 0)}")
