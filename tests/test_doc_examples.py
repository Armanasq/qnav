"""Executes every ```python block in README.md and docs/getting_started.md.

Documentation examples are part of the public contract: an API change that
breaks an example fails here before it reaches a user.
"""

import importlib.util
import pathlib
import re
import warnings

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOC_FILES = [
    ROOT / "README.md",
    ROOT / "docs" / "getting_started.md",
    ROOT / "docs" / "index.md",
    ROOT / "docs" / "guides" / "estimators.md",
    ROOT / "docs" / "guides" / "navigation.md",
    ROOT / "docs" / "guides" / "timing.md",
    ROOT / "docs" / "guides" / "validation.md",
    ROOT / "docs" / "guides" / "interop.md",
    ROOT / "docs" / "tutorials" / "attitude_on_real_data.md",
    ROOT / "docs" / "tutorials" / "ingest_raw_imu.md",
    ROOT / "docs" / "tutorials" / "noise_identification.md",
    ROOT / "docs" / "tutorials" / "gnss_outage.md",
]

_BLOCK_RE = re.compile(r"```python\n(.*?)```", re.S)


def _blocks():
    out = []
    for path in DOC_FILES:
        for i, m in enumerate(_BLOCK_RE.finditer(path.read_text(encoding="utf-8"))):
            out.append(pytest.param(m.group(1), id=f"{path.name}-block{i}"))
    return out


@pytest.mark.parametrize("code", _blocks())
def test_doc_example_executes(code):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # examples may demonstrate warning paths
        try:
            exec(compile(code, "<doc-example>", "exec"), {"__name__": "__doc_example__"})
        except ImportError as exc:
            missing = exc.__cause__ if isinstance(exc.__cause__, ModuleNotFoundError) else exc
            if (
                isinstance(missing, ModuleNotFoundError)
                and missing.name in {"scipy", "onnxruntime"}
                and importlib.util.find_spec(missing.name) is None
            ):
                pytest.skip(f"optional dependency {missing.name} is not installed")
            raise


def test_missing_optional_dependency_skips_example(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    code = "raise ImportError('optional') from ModuleNotFoundError(name='scipy')"
    with pytest.raises(pytest.skip.Exception):
        test_doc_example_executes(code)


def test_unexpected_import_error_fails_example(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    code = "raise ImportError('broken') from ModuleNotFoundError(name='unexpected')"
    with pytest.raises(ImportError, match="broken"):
        test_doc_example_executes(code)
