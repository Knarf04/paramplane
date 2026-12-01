"""Does a 531 MiB cross-GPU copy into GPU 0 slow computation on GPU 0, and does it depend on whether the copy is issued by the same
process (another stream) or by another process? Two kinds of computation: matrix products (arithmetic-bound) and fp16->fp32 casts of
a 531 MiB tensor (memory-bound, like the adapter's per-layer weight cast)."""
import multiprocessing as mp, statistics, sys, time
N = 531 << 20
R = 40

def make(kind, dev):
    import torch
    if kind == "matmul":
        a = torch.randn(4096, 4096, device=dev)
        def run(k):
            x = a
            for _ in range(k): x = (x @ a).clamp_(-1, 1)
            return x
    else:
        w = torch.randn(N // 2, device=dev, dtype=torch.float16)
        def run(k):
            s = None
            for _ in range(k): s = w.float()
            return s
    return run

def calibrate(run, dev, target=4.6e-3):
    import torch
    for k in range(1, 200):
        run(k); torch.cuda.synchronize(dev)
        t = time.perf_counter(); run(k); torch.cuda.synchronize(dev)
        if time.perf_counter() - t >= target: return k
    return 200

def copier(go, done, stop):
    import torch
    src = torch.randint(0, 255, (N,), dtype=torch.uint8, device="cuda:1"); dst = torch.empty(N, dtype=torch.uint8, device="cuda:0")
    st = torch.cuda.Stream(device="cuda:0")
    with torch.cuda.stream(st): dst.copy_(src)
    torch.cuda.synchronize("cuda:0"); torch.cuda.synchronize("cuda:1")
    done.set()
    while True:
        go.wait(); go.clear()
        if stop.is_set(): return
        with torch.cuda.stream(st): dst.copy_(src)
        torch.cuda.synchronize("cuda:0"); torch.cuda.synchronize("cuda:1")
        done.set()

if __name__ == "__main__":
    import torch
    med = lambda xs: 1e3 * statistics.median(xs)
    dev = "cuda:0"
    src = torch.randint(0, 255, (N,), dtype=torch.uint8, device="cuda:1"); dst = torch.empty(N, dtype=torch.uint8, device=dev)
    side = torch.cuda.Stream(device=dev)
    def copy_async():
        with torch.cuda.stream(side): dst.copy_(src)
    copy_async(); torch.cuda.synchronize(dev); torch.cuda.synchronize("cuda:1")
    ts = []
    for _ in range(R):
        t = time.perf_counter(); copy_async(); side.synchronize(); torch.cuda.synchronize("cuda:1"); ts.append(time.perf_counter() - t)
    copy_alone = med(ts)
    print(f"copy of 531 MiB from cuda:1 to cuda:0, alone: {copy_alone:.2f} ms ({N/2**30/(copy_alone/1e3):.0f} GiB/s)", flush=True)
    ctx = mp.get_context("spawn")
    go, done, stop = ctx.Event(), ctx.Event(), ctx.Event()
    p = ctx.Process(target=copier, args=(go, done, stop)); p.start(); done.wait(); done.clear()
    for kind in ("matmul", "cast"):
        run = make(kind, dev); k = calibrate(run, dev)
        def timed(before=None, after=None):
            xs = []
            for _ in range(R):
                torch.cuda.synchronize(dev); torch.cuda.synchronize("cuda:1")
                t = time.perf_counter()
                if before: before()
                run(k); torch.cuda.current_stream(torch.device(dev)).synchronize()
                tc = time.perf_counter() - t
                if after: after()
                xs.append((tc, time.perf_counter() - t))
            return med([x[0] for x in xs]), med([x[1] for x in xs])
        alone, _ = timed()
        same_c, same_all = timed(before=copy_async, after=lambda: (side.synchronize(), torch.cuda.synchronize("cuda:1")))
        other_c, other_all = timed(before=go.set, after=lambda: (done.wait(), done.clear()))
        print(f"{kind:6s} (x{k}): compute alone {alone:.2f} ms | with the copy from ANOTHER STREAM of this process: compute {same_c:.2f} ms, both done after {same_all:.2f} ms "
              f"| with the copy from ANOTHER PROCESS: compute {other_c:.2f} ms, both done after {other_all:.2f} ms | serial sum would be {alone + copy_alone:.2f} ms", flush=True)
    stop.set(); go.set(); p.join(timeout=20)
