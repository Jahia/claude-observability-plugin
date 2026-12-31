from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

OPTIONS = {
    "LANGFUSE_PUBLIC_KEY": "pk-test",
    "LANGFUSE_SECRET_KEY": "sk-test",
    "LANGFUSE_BASE_URL": "https://langfuse.example.com",
}


@pytest.fixture
def backfill(hook_module: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """The script, on an empty folder of transcripts. hook_module installs the SDK stubs."""
    path = Path(__file__).resolve().parents[2] / "scripts" / "backfill_missing_turns.py"
    spec = importlib.util.spec_from_file_location("backfill_missing_turns", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(os, "environ", {k: v for k, v in os.environ.items() if "LANGFUSE" not in k})
    monkeypatch.setattr(sys, "argv", ["backfill", "--projects-dir", str(tmp_path)])
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return module


def test_the_hook_of_the_script_takes_the_options_of_the_plugin(backfill, monkeypatch):
    monkeypatch.setattr(backfill, "plugin_options", lambda: {**OPTIONS, "CC_LANGFUSE_CAPTURE_HISTORY": True})

    assert backfill.main() == 0
    assert sys.modules["langfuse_hook_backfill"].CAPTURE_HISTORY is True


def test_the_script_names_the_missing_value_and_stops(backfill, monkeypatch, capsys):
    monkeypatch.setattr(backfill, "plugin_options", lambda: {**OPTIONS, "LANGFUSE_BASE_URL": ""})

    assert backfill.main() == 2
    assert capsys.readouterr().err == "Set LANGFUSE_BASE_URL in the environment.\n"
