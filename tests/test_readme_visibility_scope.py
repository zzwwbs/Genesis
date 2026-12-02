"""The README's visibility-scope example is the shape the compiler accepts (Issue #149).

The bullet in Part 1 section 6 is the only place the README shows a per-account
follow feed. This test reads that declaration out of the README and compiles it,
so the documented example cannot drift from the compiler.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from tests.test_follow_feed_scope_compile import USERS, _compiles_clean, _users_state

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
EXAMPLE = "scope: {posts: {field: author, in: [{actor_record: state.users, list: follows}]}}"


def test_the_readme_visibility_scope_example_compiles(tmp_path: Path) -> None:
    text = README.read_text(encoding="utf-8")
    section = text.split("## 6. Key concepts for agents", 1)[1].split("\n## ", 1)[0]
    assert EXAMPLE in section
    scope = yaml.safe_load(EXAMPLE.removeprefix("scope: "))
    _compiles_clean(tmp_path, rule=scope["posts"], states=[_users_state(USERS)])
