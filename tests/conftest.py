import os
import sys
import tempfile

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))


def pytest_addoption(parser):
    parser.addoption("--cuda", action="store_true", help="run the tests that need a CUDA GPU")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--cuda"):
        return
    skip = pytest.mark.skip(reason="needs --cuda")
    for item in items:
        if "cuda" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def endpoint():
    d = tempfile.mkdtemp(prefix="pp", dir="/tmp")            # short path: unix socket paths are limited
    yield os.path.join(d, "s")
    for f in os.listdir(d):
        os.remove(os.path.join(d, f))
    os.rmdir(d)
