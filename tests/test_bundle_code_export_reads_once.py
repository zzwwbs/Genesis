"""The export writes the same bytes it hashed (Issue #347 review, round 1).

A check-then-reread would record ``carried`` for bytes whose digest was never
compared with the run's ``source_sha256``. The export now reads each located
file once and uses those bytes for both the digest and the copy.
"""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

import pytest

from genesis import service


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_the_export_writes_the_bytes_it_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "outside"
    root.mkdir()
    name = f"race_{uuid.uuid4().hex[:10]}"
    module = root / f"{name}.py"
    original = b"def outside(invocation):\n    return {'marks': 1}\n"
    module.write_bytes(original)
    monkeypatch.syspath_prepend(str(root))
    real_read_bytes = Path.read_bytes
    reads = 0

    def racing_read(path: Path) -> bytes:
        nonlocal reads
        if path == module and reads == 0:
            reads += 1
            data = real_read_bytes(path)
            # A writer changes the file after the first read and before the
            # export copies it. The export must publish the bytes it hashed.
            path.write_bytes(original + b"\n# changed after the digest\n")
            return data
        return real_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", racing_read)
    destination = tmp_path / "bundle"
    destination.mkdir()

    entry = service._bundle_study_code_entry(
        "outside",
        {"reference": f"{name}:outside", "source_sha256": _sha(original)},
        destination,
    )

    assert entry["status"] == "carried", entry
    (relative,) = entry["paths"]
    assert _sha((destination / relative).read_bytes()) == _sha(original)
