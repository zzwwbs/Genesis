"""Concurrent loads of one package module share one executed module.

Issue #307, implementation review round 1: a ``package:`` reference could be
refused as ``EXECUTOR_UNAVAILABLE``, and its top-level code could run more than
once, when two threads loaded the same build's module at the same time. The
loader registers the module in ``sys.modules`` before running it, so it must
hold a per-module lock across the check, the execution and the attribute lookup.
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from genesis.service import _load_package_callable

WORKERS = 8


def _build_with_slow_top_level(tmp_path: Path) -> tuple[Path, Path]:
    """A hand-made build whose module execution is slow enough for a second thread."""
    marker = tmp_path / "ran.txt"
    build = tmp_path / "build"
    code = build / "closure" / "code" / "rules.py"
    code.parent.mkdir(parents=True)
    code.write_text(
        "import time\n"
        "from pathlib import Path\n"
        f"with Path({str(marker)!r}).open('a') as ran:\n"
        "    ran.write('x')\n"
        "time.sleep(0.4)\n\n"
        "def score(invocation):\n"
        "    return {'value': 1}\n"
    )
    (build / "build_manifest.json").write_text(json.dumps({"package_closure_digest": "a" * 64}))
    return build, marker


def test_concurrent_loads_execute_a_package_module_once(tmp_path: Path) -> None:
    build, marker = _build_with_slow_top_level(tmp_path)
    barrier = threading.Barrier(WORKERS)
    loaded: list[Any] = []
    errors: list[BaseException] = []

    def load() -> None:
        try:
            barrier.wait()
            loaded.append(_load_package_callable(build, "package:rules:score"))
        except BaseException as exc:  # noqa: BLE001 - reported with the callers below
            errors.append(exc)

    threads = [threading.Thread(target=load) for _ in range(WORKERS)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not errors, errors
        assert len(loaded) == WORKERS
        assert all(function is loaded[0] for function in loaded)
        # The module's top-level code ran once, not once per concurrent caller.
        assert marker.read_text() == "x"
        assert loaded[0](None) == {"value": 1}
    finally:
        sys.modules.pop(f"genesis_package_{'a' * 16}_rules", None)


def test_a_build_without_a_closure_digest_is_refused(tmp_path: Path) -> None:
    """Without the digest, two arbitrary closure trees would share one name."""
    build, _marker = _build_with_slow_top_level(tmp_path)
    (build / "build_manifest.json").write_text(json.dumps({}))
    with pytest.raises(ValueError, match="package_closure_digest"):
        _load_package_callable(build, "package:rules:score")
