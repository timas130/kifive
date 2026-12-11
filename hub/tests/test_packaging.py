"""Packaging: what a plain ``pip install ./hub`` brings must run every documented command."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import numpy as np
import pytest

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def _deps(items: list[str]) -> dict[str, str]:
    return {re.split(r"[<>=!~ ;\[]", d, maxsplit=1)[0].lower(): d for d in items}


def test_model_and_blas_packages_are_core_dependencies() -> None:
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    deps = _deps(project["dependencies"])
    # `kifive-hub models fetch` converts (onnx) and verifies (onnxruntime) the phones' model;
    # `models quantize` needs ONNX Runtime >= 1.30 (QNN QDQ recipe)
    assert "onnx" in deps and deps["onnxruntime"] == "onnxruntime>=1.30"
    # the BLAS thread limit of the calibration solves needs threadpoolctl outside Linux
    assert deps["threadpoolctl"].startswith("threadpoolctl")
    extras = project["optional-dependencies"]
    assert _deps(extras["qnn"]) == {"onnxruntime-qnn": "onnxruntime-qnn"}       # models quantize --htp-check
    assert "models" not in extras


def test_blas_threads_are_limited_through_threadpoolctl() -> None:
    from threadpoolctl import threadpool_info

    from kifive_hub.calibration.blas import limit_blas_threads

    np.dot(np.ones(4), np.ones(4))                       # BLAS is loaded
    blas = [i for i in threadpool_info() if i["user_api"] == "blas"]
    if not blas and "accelerate" in np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"].lower():
        # the numpy / scipy wheels for macOS >= 14 on arm64 use Apple Accelerate, which has no
        # thread-count API (threadpoolctl cannot see or limit it)
        pytest.skip("numpy uses Apple Accelerate: no BLAS thread pool to limit")
    assert blas
    with limit_blas_threads(1):
        assert all(i["num_threads"] == 1 for i in threadpool_info() if i["user_api"] == "blas")
    assert [i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"] == [i["num_threads"] for i in blas]
