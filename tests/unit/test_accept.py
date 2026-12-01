"""The benchmark acceptance rules against the saved H200 reports and deliberately failing copies of them."""
import copy
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
import accept  # noqa: E402

RUN = os.path.join(ROOT, "benchmarks", "results", "h200_run_20261129T035501Z")


def load(name):
    return json.load(open(os.path.join(RUN, name)))


def test_saved_reports_are_accepted():
    assert accept.synthetic(load("synthetic_report.json"), 8) == []
    assert accept.bamba(load("bamba_report.json"), expect_research=True, n_devices=4) == []


@pytest.mark.parametrize("edit,word", [
    (lambda r: r["runs"][3].__setitem__("bad_tensors", 1), "differ from the manifest"),
    (lambda r: r["runs"][0].__setitem__("owners_intact", False), "bytes changed"),
    (lambda r: r.__setitem__("same_fingerprint_in_every_placement", False), "between placements"),
    (lambda r: r["runs"].pop(2), "missing configurations"),
    (lambda r: r.__setitem__("runs", []), "no run"),
])
def test_synthetic_failures_are_rejected(edit, word):
    r = copy.deepcopy(load("synthetic_report.json"))
    edit(r)
    assert any(word in b for b in accept.synthetic(r, 8))


@pytest.mark.parametrize("edit,word", [
    (lambda r: r["runs"][2].__setitem__("identical_to_resident", False), "differ from resident"),
    (lambda r: r["runs"][1]["owners"][0].__setitem__("intact", False), "bytes changed"),
    (lambda r: r["runs"][0].__setitem__("max_abs_dlogit_vs_reference", 0.0653), "exceeds"),
    (lambda r: r["runs"][0].__setitem__("argmax_agreement", 0.99), "top-token agreement"),
    (lambda r: r["research_forward"]["blocks"]["256"].__setitem__("identical", False), "not identical"),
    (lambda r: r.pop("research_forward"), "comparison is missing"),
    (lambda r: r["runs"].pop(4), "missing configurations"),
])
def test_bamba_failures_are_rejected(edit, word):
    r = copy.deepcopy(load("bamba_report.json"))
    edit(r)
    assert any(word in b for b in accept.bamba(r, expect_research=True, n_devices=4))


def test_command_line_exit_codes(tmp_path):
    assert accept.main(["bamba", os.path.join(RUN, "bamba_report.json"), "--devices", "4", "--research"]) == 0
    r = load("synthetic_report.json")
    r["runs"][0]["bad_tensors"] = 2
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(r))
    assert accept.main(["synthetic", str(p), "--devices", "8"]) == 3


# ---- reports of this version (schema 2): the rules for layouts, event delivery and concurrent workers
DATA = os.path.join(ROOT, "tests", "data")


def smoke(name):
    return json.load(open(os.path.join(DATA, name)))


def test_smoke_reports_of_this_version_are_accepted():
    assert accept.synthetic(smoke("synthetic_smoke_report.json")) == []
    assert accept.bamba(smoke("bamba_smoke_report.json")) == []
    assert load("synthetic_report.json").get("schema") is None           # the saved H200 reports are the first version's and judged by its rules


def _first(runs, **want):
    return next(r for r in runs if all(r.get(k) == v for k, v in want.items()))


@pytest.mark.parametrize("edit,word", [
    (lambda r: _first(r["runs"], delivery="event").__setitem__("worker_device_syncs", 3), "device-wide synchronization"),
    (lambda r: _first(r["runs"], delivery="event").__setitem__("owner_device_syncs", 1), "device-wide synchronization"),
    (lambda r: _first(r["runs"], layout="param").__setitem__("owner_allocation_growth", [0, 4096]), "allocations grew"),
    (lambda r: _first(r["runs"], layout="param").__setitem__("quarantined_slots", 1), "quarantined"),
    (lambda r: _first(r["runs"], workers_per_device=2).__setitem__("units_completed", [36, 24]), "different numbers of units"),
    (lambda r: _first(r["runs"], layout="flat").__setitem__("bad_tensors", 1), "differ from the manifest"),
    (lambda r: _first(r["runs"], layout="flat").__setitem__("fingerprints_agree", False), "between aligned workers"),
    (lambda r: r.__setitem__("same_fingerprint_in_every_placement", False), "between placements"),
])
def test_synthetic_failures_of_this_version_are_rejected(edit, word):
    r = copy.deepcopy(smoke("synthetic_smoke_report.json"))
    edit(r)
    assert any(word in b for b in accept.synthetic(r))


def test_missing_configurations_of_this_version_are_named():
    r = smoke("synthetic_smoke_report.json")
    missing = [b for b in accept.synthetic(r, 2) if "missing configurations" in b]      # judged as a two-GPU run: replicated is absent in a one-GPU smoke run
    assert missing and "replicated" in missing[0]
    r["runs"] = [x for x in r["runs"] if not (x.get("layout") == "param" and x.get("delivery") == "sync")]
    assert "'param', 'sync'" in "".join(accept.synthetic(r, 2))


@pytest.mark.parametrize("edit,word", [
    (lambda r: _first(r["runs"], delivery="event").__setitem__("identical_to_resident", False), "differ from resident"),
    (lambda r: _first(r["runs"], delivery="event").__setitem__("worker_device_syncs", 2), "device-wide synchronization"),
    (lambda r: _first(r["concurrent"], workers_per_device=2).__setitem__("max_abs_dlogit_vs_resident", 0.01), "cross-process tolerance"),
    (lambda r: _first(r["concurrent"], workers_per_device=2).__setitem__("argmax_identical_to_resident", False), "cross-process tolerance"),
    (lambda r: _first(r["concurrent"], workers_per_device=2).__setitem__("tokens_completed", [1280, 640]), "different amounts of work"),
    (lambda r: _first(r["concurrent"], layout="param").__setitem__("owner_allocation_growth", [1, 0]), "growing owner allocations"),
    (lambda r: _first(r["concurrent"], placement="shared_resident")["owners"][0].__setitem__("intact", False), "bytes changed"),
])
def test_bamba_failures_of_this_version_are_rejected(edit, word):
    r = copy.deepcopy(smoke("bamba_smoke_report.json"))
    edit(r)
    assert any(word in b for b in accept.bamba(r))


def test_comparisons_pair_runs_that_differ_in_one_thing():
    cs = accept.comparisons(smoke("synthetic_smoke_report.json"))
    names = [c["comparison"] for c in cs]
    assert any("event vs sync delivery (param, depth 0)" in n for n in names) and any("param vs flat layout (event, depth 1)" in n for n in names)
    assert any("prefetch depth 1 vs 0 (flat, sync)" in n for n in names) and any("shared resident vs private copies, 2 workers" in n for n in names)
    assert any("aligned vs staggered" in n for n in names) and any("new path (param, event) vs first version (flat, sync)" in n for n in names)
    c = next(c for c in cs if "event vs sync delivery (param, depth 0)" in c["comparison"])
    assert "param/event depth 0" in c["first"] and "param/sync depth 0" in c["second"] and c["ratio_first_over_second"] > 0


# ---- the saved 8 x A100 run of this version (per-parameter layout, event delivery, peer and NVSHMEM transfer backends)
A100 = os.path.join(ROOT, "benchmarks", "results", "a100_run_20261130T205318Z")


def test_saved_a100_reports_are_accepted_and_complete():
    syn, bam = json.load(open(os.path.join(A100, "synthetic_report.json"))), json.load(open(os.path.join(A100, "bamba_report.json")))
    assert syn["schema"] == 2 and syn["backends"] == ["peer", "nvshmem"] and accept.synthetic(syn, 8) == []
    assert accept.bamba(bam, n_devices=4) == [] and len(bam["runs"]) == 33 and all(r["identical_to_resident"] for r in bam["runs"])
    done = json.load(open(os.path.join(A100, "COMPLETE.json")))
    assert done["complete"] and done["clean_teardown"] and done["ipc_lifetime_warnings"] == 0
    prov = json.load(open(os.path.join(A100, "provenance.json")))
    assert len(prov["gpus"]) == 8 and all("A100" in g["name"] for g in prov["gpus"])
    two = json.load(open(os.path.join(ROOT, "benchmarks", "results", "a100_two_workers_20261130", "bamba_two_workers_report.json")))
    assert accept.bamba(two, n_devices=4) == [] and not two.get("out_of_memory") and max(r["workers"] for r in two["concurrent"]) == 8
