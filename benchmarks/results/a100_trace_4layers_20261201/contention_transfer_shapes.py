"""Second step: which shape of transfer, issued by ANOTHER PROCESS, stretches which shape of computation on GPU 0?
transfers (531 MiB in total unless noted): one remote copy; 21 remote pieces; 21 remote pieces + 7 local (same-GPU) pieces as the
per-parameter layout produces with 4 owners; the local quarter alone (133 MiB, same GPU).
computations (about 4.6 ms): one long kernel; many small kernels (like a model layer)."""
import multiprocessing as mp, statistics, time
N = 531 << 20
R = 40
KINDS = ["one remote copy", "21 remote pieces", "21 remote + 7 local pieces", "local quarter only (133 MiB)"]

def copier(conn):
    import torch
    src = torch.randint(0, 255, (N,), dtype=torch.uint8, device="cuda:1"); loc = torch.randint(0, 255, (N,), dtype=torch.uint8, device="cuda:0")
    dst = torch.empty(N, dtype=torch.uint8, device="cuda:0")
    st = torch.cuda.Stream(device="cuda:0"); st2 = torch.cuda.Stream(device="cuda:0")
    q = N // 4
    def do(kind):
        if kind == KINDS[0]:
            with torch.cuda.stream(st): dst.copy_(src)
        elif kind == KINDS[1]:
            p = N // 21
            with torch.cuda.stream(st):
                for i in range(21): dst[i * p:(i + 1) * p].copy_(src[i * p:(i + 1) * p])
        elif kind == KINDS[2]:
            p = (N - q) // 21; pl = q // 7
            with torch.cuda.stream(st):
                for i in range(21): dst[q + i * p:q + (i + 1) * p].copy_(src[q + i * p:q + (i + 1) * p])
            with torch.cuda.stream(st2):
                for i in range(7): dst[i * pl:(i + 1) * pl].copy_(loc[i * pl:(i + 1) * pl])
        else:
            with torch.cuda.stream(st2): dst[:q].copy_(loc[:q])
        torch.cuda.synchronize("cuda:0"); torch.cuda.synchronize("cuda:1")
    for k in KINDS: do(k)
    conn.send("ready")
    while True:
        kind = conn.recv()
        if kind is None: return
        t = time.perf_counter(); do(kind); conn.send(time.perf_counter() - t)

if __name__ == "__main__":
    import torch
    med = lambda xs: 1e3 * statistics.median(xs)
    dev = "cuda:0"
    ctx = mp.get_context("spawn")
    a, b = ctx.Pipe(); p = ctx.Process(target=copier, args=(b,)); p.start(); a.recv()
    alone = {}
    for kind in KINDS:
        ts = []
        for _ in range(R): a.send(kind); ts.append(a.recv())
        alone[kind] = med(ts)
    big = torch.randn(4096, 4096, device=dev); small = torch.randn(640, 640, device=dev)
    def long_kernel(k):
        x = big
        for _ in range(k): x = (x @ big).clamp_(-1, 1)
    def small_kernels(k):
        x = small
        for _ in range(k): x = (x @ small).clamp_(-1, 1)
    def calibrate(run, target=4.6e-3):
        k = 1
        while True:
            run(k); torch.cuda.synchronize(dev); t = time.perf_counter(); run(k); torch.cuda.synchronize(dev)
            if time.perf_counter() - t >= target: return k
            k = k + 1 if k < 8 else int(k * 1.25) + 1
    for name, run in (("one long kernel", long_kernel), ("many small kernels", small_kernels)):
        k = calibrate(run)
        base = []
        for _ in range(R):
            torch.cuda.synchronize(dev); t = time.perf_counter(); run(k); torch.cuda.synchronize(dev); base.append(time.perf_counter() - t)
        print(f"computation: {name} ({k} kernel launches x 2), alone {med(base):.2f} ms", flush=True)
        for kind in KINDS:
            cs, both, xs = [], [], []
            for _ in range(R):
                torch.cuda.synchronize(dev); t = time.perf_counter(); a.send(kind); run(k); torch.cuda.synchronize(dev); cs.append(time.perf_counter() - t)
                xs.append(a.recv()); both.append(time.perf_counter() - t)
            print(f"   with '{kind}' from another process (alone {alone[kind]:.2f} ms): computation {med(cs):.2f} ms (+{med(cs) - med(base):.2f}), transfer {med(xs):.2f} ms, both done after {med(both):.2f} ms; serial sum {med(base) + alone[kind]:.2f} ms", flush=True)
    a.send(None); p.join(timeout=20)
