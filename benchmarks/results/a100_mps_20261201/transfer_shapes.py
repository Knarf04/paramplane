"""OPTIMIZATION.md section 2, first step: the isolated transfer shape of direct per-layer range placement.
A 528 MiB unit on cuda:0 built from four contiguous quarters written straight to their final place: three from cuda:1, cuda:2 and
cuda:3 and one from cuda:0 itself, all issued by ANOTHER PROCESS (the owner), while this process computes on cuda:0.
Compared with: one remote copy of the whole unit; the same four quarters into a staging buffer followed by the fused copy-out
(the packed layout); 21 remote + 7 local pieces (the per-parameter layout's shape). Each remote source has its own stream."""
import multiprocessing as mp, os, statistics, time
N = 528 << 20
R = 40
KINDS = ["one remote copy (whole unit)", "direct: 3 remote quarters + 1 local quarter", "packed: the same quarters to staging + copy-out", "per-parameter: 21 remote + 7 local pieces"]

def owner(conn):
    import torch
    q = N // 4
    srcs = [torch.randint(0, 255, (N,), dtype=torch.uint8, device=f"cuda:{i}") for i in range(4)]      # srcs[0] is local
    dst = torch.empty(N, dtype=torch.uint8, device="cuda:0"); stage = torch.empty(N, dtype=torch.uint8, device="cuda:0")
    st = [torch.cuda.Stream(device="cuda:0") for _ in range(4)]
    def quarters(target):
        for r in range(4):
            with torch.cuda.stream(st[r]): target[r * q:(r + 1) * q].copy_(srcs[r][r * q:(r + 1) * q])
    def do(kind):
        if kind == KINDS[0]:
            with torch.cuda.stream(st[1]): dst.copy_(srcs[1])
        elif kind == KINDS[1]:
            quarters(dst)
        elif kind == KINDS[2]:
            quarters(stage)
            for r in range(1, 4): st[0].wait_stream(st[r])
            with torch.cuda.stream(st[0]): torch.split_with_sizes_copy(stage.view(4, q), [q // 2, q // 2], dim=1, out=[dst[:N // 2].view(4, -1), dst[N // 2:].view(4, -1)])
        else:
            p = q // 7
            for r in range(4):
                with torch.cuda.stream(st[r]):
                    for i in range(7): dst[r * q + i * p:r * q + (i + 1) * p].copy_(srcs[r][r * q + i * p:r * q + (i + 1) * p])
        for i in range(4): torch.cuda.synchronize(f"cuda:{i}")
    for k in KINDS: do(k)
    conn.send("ready")
    while True:
        kind = conn.recv()
        if kind is None: return
        t = time.perf_counter(); do(kind); conn.send(time.perf_counter() - t)

if __name__ == "__main__":
    import torch
    med = lambda xs: 1e3 * statistics.median(xs)
    sp = lambda xs: f"{1e3 * min(xs):.2f}..{1e3 * max(xs):.2f}"
    dev = "cuda:0"
    print("MPS:", "on" if os.path.exists(os.path.join(os.environ.get("CUDA_MPS_PIPE_DIRECTORY", "/nonexistent"), "control")) else "off", flush=True)
    ctx = mp.get_context("spawn"); a, b = ctx.Pipe(); p = ctx.Process(target=owner, args=(b,)); p.start(); a.recv()
    small = torch.randn(640, 640, device=dev)
    def compute(k):
        x = small
        for _ in range(k): x = (x @ small).clamp_(-1, 1)
    k = 1
    while True:
        compute(k); torch.cuda.synchronize(dev); t = time.perf_counter(); compute(k); torch.cuda.synchronize(dev)
        if time.perf_counter() - t >= 4.6e-3: break
        k = int(k * 1.25) + 1
    base = []
    for _ in range(R):
        torch.cuda.synchronize(dev); t = time.perf_counter(); compute(k); torch.cuda.synchronize(dev); base.append(time.perf_counter() - t)
    print(f"computation alone (many small kernels): {med(base):.2f} ms [{sp(base)}]", flush=True)
    for kind in KINDS:
        ts = []
        for _ in range(R): a.send(kind); ts.append(a.recv())
        cs, xs, alls = [], [], []
        for _ in range(R):
            torch.cuda.synchronize(dev); t = time.perf_counter(); a.send(kind); compute(k); torch.cuda.synchronize(dev); cs.append(time.perf_counter() - t)
            xs.append(a.recv()); alls.append(time.perf_counter() - t)
        print(f"{kind}: transfer alone {med(ts):.2f} ms | with the computation: computation {med(cs):.2f} ms (+{med(cs) - med(base):.2f}), transfer {med(xs):.2f} ms, both done after {med(alls):.2f} ms [{sp(alls)}] "
              f"| added to the computation alone {med(alls) - med(base):.2f} ms | serial sum {med(base) + med(ts):.2f} ms", flush=True)
    a.send(None); p.join(timeout=20)
