"""Regression tests for the defects found by the independent review of 2026-11-28 (R1 to R7), each reproduced there on CPU."""
import os
import socket
import threading
import time

import pytest
import torch
from torch import nn

from paramplane import Client, Placement, Service, build_manifest, status
from paramplane.adapters import empty_parameters, module, prefix_units
from paramplane.errors import BackendUnavailable, OwnerLost, UnsupportedModel
from paramplane.protocol import Channel

from models import MIXED_UNITS, mixed_tensors


def wait_for(cond, seconds=10.0):
    t0 = time.time()
    while time.time() - t0 < seconds:
        if cond():
            return True
        time.sleep(0.05)
    return False


# ---- R1: the loss of an owner ends the cohort without anyone calling stop
def test_r1_owner_loss_is_enforced_by_the_service(endpoint):
    svc = Service.from_checkpoint(mixed_tensors(), Placement.sharded_stream(["cpu:0", "cpu:1"], slots=2), units=prefix_units(MIXED_UNITS)).start(endpoint)
    try:
        c = Client.connect(endpoint, device="cpu:0")
        with c.use("emb"):
            pass
        svc.procs[1].kill()
        assert wait_for(lambda: not os.path.exists(endpoint + ".json"))            # unpublished by the supervisor, no manual cleanup
        assert svc.lost and not svc.alive()
        with pytest.raises(OwnerLost):
            Client.connect(endpoint, device="cpu:0")
        with pytest.raises(OwnerLost):
            with c.use("head"):
                pass
    finally:
        svc.stop(force=True)


def test_r1_an_owner_refuses_work_once_a_peer_is_gone(endpoint):
    svc = Service.from_checkpoint(mixed_tensors(), Placement.sharded_stream(["cpu:0", "cpu:1"], slots=2), units=prefix_units(MIXED_UNITS)).start(endpoint)
    try:
        c = Client.connect(endpoint, device="cpu:0")
        svc._stopping = True                                                       # the service's supervisor is out of the picture: the owner must protect itself
        time.sleep(0.3)
        svc.procs[1].kill(); svc.procs[1].join()
        deadline = time.time() + 10
        err = None
        while time.time() < deadline and err is None:
            try:
                with c.use("head"):                                                # needs bytes of the dead owner's range
                    pass
                time.sleep(0.05)
            except OwnerLost as e:
                err = str(e)
        assert err is not None and "peer owner 1" in err
        with pytest.raises(OwnerLost):
            Client.connect(endpoint, device="cpu:0")                               # no new session on a partial cohort
    finally:
        svc._kill()


# ---- R2: a buffer stored in the checkpoint is private unless declared immutable
class Counting(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4)
        self.register_buffer("calls", torch.zeros((), dtype=torch.long))          # persistent and modified by forward
        self.register_buffer("table", torch.arange(4.0))                          # persistent and never modified

    def forward(self, x):
        self.calls += 1
        return self.fc(x) + self.table, int(self.calls)


class Outer(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = Counting()

    def forward(self, x):
        return self.inner(x)


@pytest.mark.parametrize("placement,device", [(Placement.shared_resident("cpu"), "cpu"), (Placement.sharded_stream(["cpu:0", "cpu:1"], slots=2), "cpu:0")])
def test_r2_stored_mutable_buffers_are_private(endpoint, placement, device):
    torch.manual_seed(0)
    ref = Outer().eval()
    x = torch.randn(2, 4)
    want = ref.inner.fc(x) + ref.inner.table

    def factory():
        with empty_parameters():
            return Outer()

    with Service.from_checkpoint(ref.state_dict(), placement, units=prefix_units(["inner"])).start(endpoint):
        with Client.connect(endpoint, device=device) as a, Client.connect(endpoint, device=device) as b:
            ma, mb = a.wrap(module(factory, shared_buffers=["inner.table"])), b.wrap(module(factory))
            (ya, na), (yb, nb) = ma(x), mb(x)
            assert (na, nb) == (1, 1) and torch.equal(ya, want) and torch.equal(yb, want)      # each worker counts for itself
            assert ma(x)[1] == 2 and int(mb.module.inner.calls) == 1
            assert all(o["verify"]["intact"] for o in status(endpoint, verify=True, full=True)["owners"])      # the checkpoint was not written
            if not a.streaming:
                assert a.verify(full=True)
                assert ma.module.inner.table.data_ptr() == a.resident()["inner.table"].data_ptr()      # declared immutable: shared
                assert ma.module.inner.calls.data_ptr() != a.resident()["inner.calls"].data_ptr()      # not declared: this worker's copy
                assert mb.module.inner.table.data_ptr() != b.resident()["inner.table"].data_ptr()
            else:
                assert ma.module.inner.table is None and mb.module.inner.table is not None         # shared: bound only inside the unit's call
            with pytest.raises(UnsupportedModel):
                a.wrap(module(factory, shared_buffers=["no-such-buffer"]))


# ---- R3: an output must not be a view of leased or shared weights
class Leaky(nn.Module):
    def __init__(self, leak=True):
        super().__init__()
        self.leak = leak
        self.w = nn.Parameter(torch.ones(3))

    def forward(self):
        return {"value": [self.w[:] if self.leak else self.w.clone()]}


class TwoUnits(nn.Module):
    def __init__(self, leak=True):
        super().__init__()
        self.a, self.b = Leaky(leak), Leaky(False)

    def forward(self):
        first = self.a()
        self.b()                                                                   # the single slot is reused here
        return first


def test_r3_outputs_aliasing_weights_are_refused(endpoint):
    ckpt = {"a.w": torch.ones(3), "b.w": torch.full((3,), 9.0)}
    with Service.from_checkpoint(ckpt, Placement.sharded_stream(["cpu:0", "cpu:1"], slots=1), units=prefix_units(["a", "b"])).start(endpoint):
        with Client.connect(endpoint, device="cpu:0") as c:
            with pytest.raises(UnsupportedModel) as e:
                c.wrap(module(lambda: TwoUnits(True)))()
            assert "view of its leased weights" in str(e.value)
            out = c.wrap(module(lambda: TwoUnits(False)))()
            assert torch.equal(out["value"][0], torch.ones(3))                     # a copy keeps its value after the slot is reused
            assert status(endpoint)["owners"][0]["pool"]["leases"] == 0
    with Service.from_checkpoint(ckpt, Placement.shared_resident("cpu")).start(endpoint):
        with Client.connect(endpoint, device="cpu") as c:
            with pytest.raises(UnsupportedModel):
                c.wrap(module(lambda: TwoUnits(True)))()
            assert torch.equal(c.wrap(module(lambda: TwoUnits(False)))()["value"][0], torch.ones(3))


# ---- R4: a checkpoint that changed after the manifest was built is refused, also where a tensor crosses a shard boundary
def test_r4_split_tensors_are_checked_whole(endpoint):
    old = {"x.w": torch.arange(4096, dtype=torch.float32)}
    new = {"x.w": torch.arange(4096, dtype=torch.float32) + 1000}
    man = build_manifest(old, units={"x": ["x.w"]})
    split = [Placement.sharded_stream(["cpu:0", "cpu:1"], slots=2, layout=lay, delivery=d, min_shard_bytes=64) for lay, d in (("param", "event"), ("flat", "sync"))]
    for placement in split + [Placement.shared_resident("cpu")]:               # in both layouts each owner holds half of the tensor
        with pytest.raises(BackendUnavailable) as e:
            Service.from_checkpoint(new, placement, manifest=man).start(endpoint)
        assert "checksum" in str(e.value) and not os.path.exists(endpoint + ".json")
    for placement in split:
        with Service.from_checkpoint(old, placement, manifest=man).start(endpoint) as svc:
            assert svc.plan.layout["split_tensors"] == 1
            with Client.connect(endpoint, device="cpu:1", expected_checkpoint=man.identity) as c, c.use("x") as w:
                assert not c.verify_unit(w)
            assert all(o["verify"]["intact"] for o in status(endpoint, verify=True, full=True)["owners"])


# ---- R5: connecting, authenticating and answering are all bounded
def _server(path, behave):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(path); s.listen(1)
    held = []

    def run():
        conn, _ = s.accept()
        held.append(conn)
        behave(conn)

    threading.Thread(target=run, daemon=True).start()
    return s, held


def test_r5_deadlines_cover_authentication_and_answers(endpoint):
    s, held = _server(endpoint, lambda conn: time.sleep(30))                       # accepts, then never authenticates
    t0 = time.time()
    with pytest.raises(OwnerLost):
        Channel(endpoint, b"k" * 32, None, timeout=0.3, connect_timeout=0.3)
    assert time.time() - t0 < 3.0
    s.close(); os.remove(endpoint)

    from multiprocessing.connection import Connection, answer_challenge, deliver_challenge

    def auth_then_silence(conn):
        c = Connection(conn.detach())
        deliver_challenge(c, b"k" * 32); answer_challenge(c, b"k" * 32)
        held.append(c)
        time.sleep(30)                                                             # reads nothing, answers nothing

    s, held = _server(endpoint, auth_then_silence)
    ch = Channel(endpoint, b"k" * 32, None, timeout=0.3)
    t0 = time.time()
    with pytest.raises(OwnerLost) as e:
        ch.ask("status")
    assert time.time() - t0 < 3.0 and "within" in str(e.value)
    with pytest.raises(OwnerLost) as e:
        ch.ask("status")                                                           # the channel is closed after a timeout: no late answer can be mistaken
    assert "closed" in str(e.value)
    s.close()


# ---- R7: a configuration the stepping forward has no term for is refused
def test_r7_biased_bamba_configurations_are_refused():
    transformers = pytest.importorskip("transformers")
    from paramplane.adapters import bamba_stepping
    base = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, attn_layer_indices=[1],
                mamba_n_heads=4, mamba_d_head=16, mamba_d_state=8)
    bamba_stepping(transformers.BambaConfig(**base))
    for flag, value in (("attention_bias", True), ("mlp_bias", True), ("mamba_proj_bias", True), ("mamba_conv_bias", False)):
        with pytest.raises(UnsupportedModel) as e:
            bamba_stepping(transformers.BambaConfig(**base, **{flag: value}))
        assert flag in str(e.value)


# ---- follow-up review (same day): residual cases of R3 and R5
class DeepLeak(nn.Module):
    def __init__(self, depth, cyclic=False):
        super().__init__()
        self.depth, self.cyclic = depth, cyclic
        self.w = nn.Parameter(torch.ones(3))

    def forward(self):
        out = self.w[:]
        for _ in range(self.depth):
            out = [out]
        if self.cyclic:
            box = {"self": None, "payload": out}
            box["self"] = box                                                      # a container that contains itself
            return box
        return out


class DeepTwo(nn.Module):
    def __init__(self, depth, cyclic=False):
        super().__init__()
        self.a, self.b = DeepLeak(depth, cyclic), Leaky(False)

    def forward(self):
        first = self.a()
        self.b()
        return first


@pytest.mark.parametrize("depth,cyclic", [(8, False), (40, False), (3, True)])
def test_r3_alias_inspection_has_no_depth_limit(endpoint, depth, cyclic):
    ckpt = {"a.w": torch.ones(3), "b.w": torch.full((3,), 9.0)}
    with Service.from_checkpoint(ckpt, Placement.sharded_stream(["cpu:0", "cpu:1"], slots=1), units=prefix_units(["a", "b"])).start(endpoint):
        with Client.connect(endpoint, device="cpu:0") as c:
            with pytest.raises(UnsupportedModel):
                c.wrap(module(lambda: DeepTwo(depth, cyclic)))()


def test_r5_a_trickled_answer_cannot_outlast_the_deadline(endpoint):
    from multiprocessing.connection import Connection, answer_challenge, deliver_challenge
    import pickle
    import struct

    def trickle(conn):
        c = Connection(conn.detach())
        deliver_challenge(c, b"k" * 32); answer_challenge(c, b"k" * 32)
        c.recv()
        payload = pickle.dumps({"ok": True})
        frame = struct.pack("!i", len(payload)) + payload
        try:
            for i in range(len(frame)):                                            # one byte every 40 ms: never idle for long, never finished in time
                os.write(c.fileno(), frame[i:i + 1])
                time.sleep(0.04)
        except OSError:
            pass                                                                   # the client gave up and closed: expected

    s, held = _server(endpoint, trickle)
    ch = Channel(endpoint, b"k" * 32, None, timeout=0.2)
    t0 = time.time()
    with pytest.raises(OwnerLost) as e:
        ch.ask("status")
    assert time.time() - t0 < 0.6 and "within" in str(e.value) and ch.conn is None
    s.close()


def test_coordinated_shutdown_releases_peer_mappings_first(endpoint):
    svc = Service.from_checkpoint(mixed_tensors(), Placement.sharded_stream(["cpu:0", "cpu:1", "cpu:2"], slots=2), units=prefix_units(MIXED_UNITS)).start(endpoint)
    with Client.connect(endpoint, device="cpu:1") as c, c.use("head"):
        pass
    key = open(endpoint + ".key", "rb").read()
    cohort = status(endpoint)["cohort"]
    for o in cohort["owners"]:                                                     # phase one by hand, on every owner
        ch = Channel(o["socket"], key, cohort["cohort"])
        assert ch.ask("release_peers")["released"]
        ch.close()
    st = status(endpoint)["owners"]
    assert all(o["draining"] and o["lost"] is None for o in st)                    # peers letting go is not an owner loss
    with pytest.raises(OwnerLost):
        Client.connect(endpoint, device="cpu:0")                                   # no new session once shutdown has begun
    assert svc.stop(force=True) and not os.path.exists(endpoint + ".json")


def test_r5_a_slowly_drained_request_cannot_outlast_the_deadline(endpoint):
    from multiprocessing.connection import Connection, answer_challenge, deliver_challenge

    def drain_slowly(conn):
        c = Connection(conn.detach())
        deliver_challenge(c, b"k" * 32); answer_challenge(c, b"k" * 32)
        try:
            for _ in range(200):                                                   # 4 KiB every 20 ms: the request never gets through in time
                os.read(c.fileno(), 4096)
                time.sleep(0.02)
        except OSError:
            pass

    s, held = _server(endpoint, drain_slowly)
    ch = Channel(endpoint, b"k" * 32, None, timeout=0.2)
    t0 = time.time()
    with pytest.raises(OwnerLost):
        ch.ask("status", blob=b"x" * (4 << 20))                                    # larger than the socket buffer
    assert time.time() - t0 < 0.7 and ch.conn is None
    s.close()
