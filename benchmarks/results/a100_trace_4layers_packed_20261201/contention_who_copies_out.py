"""Third step: who should do the copy-out? 531 MiB unit, 4 owners (worker's GPU is cuda:0; three quarters come from cuda:1).
The computation (many small kernels, about 4.9 ms) runs in THIS process on cuda:0; a second process plays the owner.
  A  owner: 3 remote quarters + local quarter into staging, then the copy-out (531 MiB same-GPU pass)       [the packed layout as built]
  B  owner: 3 remote quarters + local quarter into staging; THIS process does the copy-out on its own stream, after its computation
  C  owner: 3 remote quarters into staging only; THIS process copies the local quarter and does the copy-out
  D  owner: one remote copy of all 531 MiB straight to its place (no staging)                                [reference: the cheapest shape]
Reported: the computation's duration, and when everything (transfer, copy-out, computation) is done."""
import multiprocessing as mp, statistics, time
N = 528 << 20
R = 40

def owner(conn):
    import torch
    from torch.multiprocessing import reductions
    q = N // 4
    src = torch.randint(0, 255, (N,), dtype=torch.uint8, device="cuda:1"); loc = torch.randint(0, 255, (q,), dtype=torch.uint8, device="cuda:0")
    stage = torch.empty(N, dtype=torch.uint8, device="cuda:0"); dst = torch.empty(N, dtype=torch.uint8, device="cuda:0")
    conn.send((reductions.reduce_tensor(stage)[1], reductions.reduce_tensor(loc)[1]))
    st = [torch.cuda.Stream(device="cuda:0") for _ in range(3)]
    def do(kind):
        if kind == "D":
            with torch.cuda.stream(st[0]): dst.copy_(src)
        else:
            with torch.cuda.stream(st[0]):
                for i in range(1, 4): stage[i * q:(i + 1) * q].copy_(src[i * q:(i + 1) * q])
            if kind in ("A", "B"):
                with torch.cuda.stream(st[0]): stage[:q].copy_(loc)
            if kind == "A":
                with torch.cuda.stream(st[0]): torch.split_with_sizes_copy(stage.view(4, q), [q // 2, q // 2], dim=1, out=[dst[:N // 2].view(4, -1), dst[N // 2:].view(4, -1)])
        torch.cuda.synchronize("cuda:0"); torch.cuda.synchronize("cuda:1")
    for k in "ABCD": do(k)
    conn.send("ready")
    while True:
        kind = conn.recv()
        if kind is None: return
        t = time.perf_counter(); do(kind); conn.send(time.perf_counter() - t)

if __name__ == "__main__":
    import torch
    from torch.multiprocessing import reductions
    med = lambda xs: 1e3 * statistics.median(xs)
    dev = "cuda:0"; q = N // 4
    ctx = mp.get_context("spawn"); a, b = ctx.Pipe(); p = ctx.Process(target=owner, args=(b,)); p.start()
    hs, hl = a.recv(); stage = reductions.rebuild_cuda_tensor(*hs); loc = reductions.rebuild_cuda_tensor(*hl); a.recv()
    mine = torch.empty(N, dtype=torch.uint8, device=dev)
    small = torch.randn(640, 640, device=dev)
    def compute(k):
        x = small
        for _ in range(k): x = (x @ small).clamp_(-1, 1)
    def copy_out(local):
        if local: stage[:q].copy_(loc)
        torch.split_with_sizes_copy(stage.view(4, q), [q // 2, q // 2], dim=1, out=[mine[:N // 2].view(4, -1), mine[N // 2:].view(4, -1)])
    k = 1
    while True:
        compute(k); torch.cuda.synchronize(dev); t = time.perf_counter(); compute(k); torch.cuda.synchronize(dev)
        if time.perf_counter() - t >= 4.6e-3: break
        k = int(k * 1.25) + 1
    base, co, col = [], [], []
    for _ in range(R):
        torch.cuda.synchronize(dev); t = time.perf_counter(); compute(k); torch.cuda.synchronize(dev); base.append(time.perf_counter() - t)
        t = time.perf_counter(); copy_out(False); torch.cuda.synchronize(dev); co.append(time.perf_counter() - t)
        t = time.perf_counter(); copy_out(True); torch.cuda.synchronize(dev); col.append(time.perf_counter() - t)
    print(f"alone: computation {med(base):.2f} ms; copy-out in this process {med(co):.2f} ms; with the local quarter {med(col):.2f} ms", flush=True)
    for kind in "ABCD":
        ts = []
        for _ in range(R): a.send(kind); ts.append(a.recv())
        alone = med(ts)
        cs, alls = [], []
        for _ in range(R):
            torch.cuda.synchronize(dev); t = time.perf_counter(); a.send(kind); compute(k); torch.cuda.synchronize(dev); cs.append(time.perf_counter() - t)
            a.recv()                                           # the owner's part is complete
            if kind in ("B", "C"):
                copy_out(kind == "C"); torch.cuda.synchronize(dev)
            alls.append(time.perf_counter() - t)
        extra = med(co) if kind == "B" else med(col) if kind == "C" else 0.0
        print(f"{kind}: owner's part alone {alone:.2f} ms | computation {med(cs):.2f} ms (+{med(cs) - med(base):.2f}) | everything done after {med(alls):.2f} ms | serial sum {med(base) + alone + extra:.2f} ms | cost over the computation alone {med(alls) - med(base):.2f} ms", flush=True)
    a.send(None); p.join(timeout=20)
