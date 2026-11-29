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
