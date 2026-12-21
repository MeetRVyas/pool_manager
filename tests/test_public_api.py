"""The supported top-level API, version metadata and typing marker."""

from __future__ import annotations

import importlib
import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path

import pytest

import pool_manager

ROOT = Path(__file__).resolve().parent.parent


def test_every_exported_name_resolves_to_its_defining_object():
    for name, module_name in pool_manager._EXPORTS.items():
        assert getattr(pool_manager, name) is getattr(importlib.import_module(module_name), name)


def test_all_matches_the_export_table():
    assert sorted(pool_manager.__all__) == sorted([*pool_manager._EXPORTS, "__version__"])
    assert len(set(pool_manager.__all__)) == len(pool_manager.__all__)


def test_dir_lists_the_public_api():
    assert set(pool_manager.__all__) <= set(dir(pool_manager))


def test_star_import_exposes_the_public_api():
    namespace: dict[str, object] = {}
    exec("from pool_manager import *", namespace)
    assert set(pool_manager.__all__) <= set(namespace)


def test_unknown_attribute_raises_attribute_error():
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        pool_manager.nope  # noqa: B018


def test_submodule_import_paths_remain_valid():
    from pool_manager import llm
    from pool_manager.llm import get_llm
    from pool_manager.scheduler import AllEndpointsExhausted

    assert llm.get_llm is get_llm is pool_manager.get_llm
    assert pool_manager.AllEndpointsExhausted is AllEndpointsExhausted


def test_importing_the_package_does_not_load_provider_sdks():
    code = "import sys, pool_manager; sys.exit(any(m.split('.')[0].startswith('langchain') for m in sys.modules))"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, "import pool_manager should be lazy"


def test_version_matches_installed_metadata():
    assert pool_manager.__version__ == metadata.version("llm-pool-manager")


def test_version_matches_pyproject():
    pyproject = ROOT / "pyproject.toml"
    if not pyproject.exists():
        pytest.skip("pyproject.toml not available")
    declared = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    assert pool_manager.__version__ == declared


def test_package_ships_the_pep561_marker():
    assert (Path(pool_manager.__file__).parent / "py.typed").is_file()
