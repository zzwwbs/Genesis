"""Issue #457: the /compile error body keeps the base issue fields.

Carrying the compiler's dependency_section to the preview mark must not change
what ``POST /compile`` returns: each issue keeps exactly the fields the base
``ValidationRecord`` had, with no ``dependency_section`` key.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from genesis.app import create_app

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "clickbait_v6_operations"
BASE_FIELDS = {
    "code",
    "severity",
    "source_file",
    "json_pointer",
    "related_ids",
    "message",
    "remediation",
}


def test_the_compile_endpoint_issue_fields_are_as_on_the_base(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    package = workspace / "study"
    shutil.copytree(FIXTURE, package)
    path = package / "openness.yaml"
    document = yaml.safe_load(path.read_text())
    for process in document["processes"]:
        if process["id"] == "reflect":
            process["context_policy"] = "ghost-policy"
    path.write_text(yaml.safe_dump(document, sort_keys=False))

    client = TestClient(create_app(workspace), base_url="http://127.0.0.1")
    response = client.post("/compile", json={"source": "study", "output": "builds/ghost"})

    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert error["code"] == "COMPILE_INVALID"
    issues = error["issues"]
    assert any(issue["code"] == "REF_CONTEXT_POLICY" for issue in issues), issues
    for issue in issues:
        assert set(issue) == BASE_FIELDS, issue
