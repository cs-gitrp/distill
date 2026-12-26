import importlib

import pytest


@pytest.mark.parametrize(
    "name", ["core", "gateway", "control", "learning", "engineer", "envs", "serving", "sdk", "mcp", "evals"]
)
def test_every_package_imports(name):
    assert importlib.import_module(f"distill_{name}").__doc__
