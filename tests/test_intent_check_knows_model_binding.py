"""The intent check is told the session's model binding (Issue #269).

Finding AB of the second 2026-12-07 guided recheck: in experiment design the
intent check reported ``model: gemini-3.8-flash`` as ``unsupported`` because "the
researcher never specified" it, although the model came from the profile the
session runs on. The drafter is told that binding
(``GenesisService._session_profile_default_section``); the reader of the intent
check was not.

``assemble_intent_request`` takes a keyword-only ``model_profile`` (``id``,
``provider``, ``model``). With a well-formed profile the request carries a
section "# The session's model profile" after the declarations under review (and
the assumptions, when there are any) and before the approved declarations, and
its task carries a sentence, immediately before ``Return exactly:``, saying a
binding to that profile is not unsupported. Without one the request is
byte-identical to before. ``GenesisService._intent_check`` passes the profile
only for a stage that owns ``/models``.

Entry points: ``assemble_intent_request`` (``genesis.intent_check``), and
``GenesisService`` driven through answers, drafts, approvals and
``preview_elicitation_stage`` with the scripted heatwave provider, whose received
requests are read. Criterion 8 alone observes the assembled request with a spy
on ``genesis.service.assemble_intent_request``, because no provider call is made
when the profile cannot be read.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from tests.test_domain_keeps_stated_updates import BASE_INTENT_SHA256, FIXED_INTENT_INPUTS

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO / "workflows"
WORKFLOW_ID = "three-layer-study"
MODELS_STAGE = "experiment-design"

SECTION_HEADING = "# The session's model profile"
APPROVED_HEADING = "# Declarations already approved in other layers"
REVIEW_HEADING = "# Declarations under review"
ASSUMPTIONS_HEADING = "# What the draft records as assumptions"
RETURN_MARKER = "Return exactly:"

SECTION_PARAGRAPH = (
    "The researcher's session runs on model profile `<P>` (provider `<V>`, model `<M>`). "
    "The models section's binding (endpoint_ref, provider and model) comes from this "
    "profile: the drafter was offered it as the default binding for every model the "
    "study declares, unless the researcher's turns name another model or profile."
)
TASK_SENTENCE = (
    "A model bound to the session's model profile, as stated under \"The session's "
    'model profile", is not a choice the drafter made unsupported: do not report it '
    "as unsupported. A model or profile the researcher named that the draft does not "
    "bind is still reported as contradicted."
)
#: Updated on purpose by Issue #289: the exemption applies only to a true limitation.
ASSUMPTIONS_TASK_SENTENCE = (
    'A limitation the draft states under "What the draft records as assumptions" '
    "is not a silent omission when it is true: do not report a declaration as "
    "contradicted or unsupported for leaving out what such an assumption truly says "
    "the draft cannot express."
)
#: Issue #289 adds this sentence after the one above, a blank line between them.
CHECKED_SENTENCE_289 = (
    "Check each assumption against the declarations as you check a declaration. An "
    "assumption that says the draft does something no declaration does, such as a "
    "rule supplied, performed or assumed outside the package, by the platform or at "
    "run time, is contradicted. So is an assumption that says something cannot be "
    "expressed when the draft expresses it, or expresses the same kind of thing for "
    "another case, such as a grouping on another field. Report it with the "
    "assumption's target as the declaration and the assumption, quoted, as draft_says."
)

FIXED_PROFILE = {
    "id": "gemini-session",
    "provider": "openai-compatible",
    "model": "gemini-3.8-flash",
}
ASSUMPTIONS = [{"target": "/domain/states", "statement": "Concern is a scalar per user."}]

#: sha256 of ``assemble_intent_request(*FIXED_INTENT_INPUTS, model_profile=FIXED_PROFILE)``.
#: Computed by the Test Author for Issue #269 from the exact section and task
#: sentence of criteria 1 and 3, inserted where criteria 2 and 3 place them into
#: the base request whose digest is ``BASE_INTENT_SHA256``. Changed on purpose:
#: the request of a stage that owns ``/models`` now names the session's profile.
#: Updated on purpose by Issue #271 for the paragraph it adds to the shared task;
#: without that paragraph the digest is the 9aaa9e3 one,
#: 29142d7f9c57025eb81a9ea36feb24d7e66162f1b7101cfc85e0c3d92a3209b7.
MODEL_PROFILE_INTENT_SHA256 = "da8b5ddf540280143f3ade796b3da4badfd0b6257a4b57bc0616bbb07fec738c"

SENTINEL_CREDENTIAL = "sentinel-credential-k93-zz"

#: Profile fields that must never reach the request, with sentinel values.
SECRET_FIELDS = {
    "api_key": SENTINEL_CREDENTIAL,
    "api_key_env": "SENTINEL_KEY_ENV_77",
    "base_url": "https://sentinel-endpoint.private.test/v1",
    "endpoint": "sentinel-endpoint-value-41",
    "timeout_seconds": 917.5,
    "max_retries": 8123,
    "pool": "pools/sentinel-pool-5521.json",
}


def _load_test_module(name: str) -> ModuleType:
    """Load a sibling test module, so its helpers are the same ones."""
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_knows_binding_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TLS20 = _load_test_module("test_three_layer_study_2_0_drafts_the_factor_first")
HEATWAVE = TLS20.HEATWAVE
PROFILE = HEATWAVE.PROFILE


# --- helpers ---------------------------------------------------------------------


def _assemble(*args: Any, **kwargs: Any) -> str:
    from genesis.intent_check import assemble_intent_request

    return str(assemble_intent_request(*args, **kwargs))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _section(profile: dict[str, Any]) -> str:
    paragraph = (
        SECTION_PARAGRAPH.replace("<P>", str(profile["id"]))
        .replace("<V>", str(profile["provider"]))
        .replace("<M>", str(profile["model"]))
    )
    return f"{SECTION_HEADING}\n\n{paragraph}\n\n"


def _expected(base: str, profile: dict[str, Any]) -> str:
    """The base request with the section and the task sentence where the Issue puts them."""
    assert base.count(APPROVED_HEADING) == 1
    assert base.count(RETURN_MARKER) == 1
    with_section = base.replace(APPROVED_HEADING, _section(profile) + APPROVED_HEADING, 1)
    return with_section.replace(RETURN_MARKER, f"{TASK_SENTENCE}\n\n{RETURN_MARKER}", 1)


def _without_additions(request: str, profile: dict[str, Any]) -> str:
    return request.replace(_section(profile), "", 1).replace(f"{TASK_SENTENCE}\n\n", "", 1)


def _has_neither(request: str) -> bool:
    return (
        SECTION_HEADING not in request
        and TASK_SENTENCE not in request
        and "session's model profile" not in request
        and "default binding" not in request
    )


def _is_intent(prompt: str, stage_id: str) -> bool:
    return prompt.startswith("# What the researcher said, in their own words") and (
        f"\n{REVIEW_HEADING} (stage: {stage_id})\n" in prompt
    )


# --- criterion 1: the section ------------------------------------------------------


def test_the_request_carries_the_profile_section_exactly_once() -> None:
    request = _assemble(*FIXED_INTENT_INPUTS, model_profile=FIXED_PROFILE)
    assert request.count(SECTION_HEADING) == 1, request
    assert request.count(_section(FIXED_PROFILE)) == 1, request


@pytest.mark.parametrize(
    "profile",
    [
        {"id": "assistant", "provider": "openai-compatible", "model": "scripted-model"},
        {"id": "p-2", "provider": "answer-pool", "model": "pooled-model"},
    ],
)
def test_the_section_names_the_given_profile(profile: dict[str, Any]) -> None:
    request = _assemble(*FIXED_INTENT_INPUTS, model_profile=profile)
    assert _section(profile) in request, request


# --- criterion 2: where the section sits ------------------------------------------


def test_the_section_sits_between_the_declarations_under_review_and_the_approved_ones() -> None:
    base = _assemble(*FIXED_INTENT_INPUTS)
    request = _assemble(*FIXED_INTENT_INPUTS, model_profile=FIXED_PROFILE)
    assert request == _expected(base, FIXED_PROFILE)
    assert request.index(REVIEW_HEADING) < request.index(SECTION_HEADING)
    assert request.index(SECTION_HEADING) < request.index(APPROVED_HEADING)


def test_the_section_follows_the_assumptions_section() -> None:
    base = _assemble(*FIXED_INTENT_INPUTS, assumptions=ASSUMPTIONS)
    request = _assemble(*FIXED_INTENT_INPUTS, assumptions=ASSUMPTIONS, model_profile=FIXED_PROFILE)
    assert ASSUMPTIONS_HEADING in base
    assert request == _expected(base, FIXED_PROFILE)
    assert request.index(ASSUMPTIONS_HEADING) < request.index(SECTION_HEADING)
    assert request.index(SECTION_HEADING) < request.index(APPROVED_HEADING)


def test_the_section_precedes_the_stage_text_section() -> None:
    stage_text = "Compare every stated thing with the draft."
    base = _assemble(*FIXED_INTENT_INPUTS, stage_text)
    request = _assemble(*FIXED_INTENT_INPUTS, stage_text, model_profile=FIXED_PROFILE)
    assert request == _expected(base, FIXED_PROFILE)


# --- criterion 3: the task sentence ------------------------------------------------


def test_the_task_carries_the_sentence_once_immediately_before_return_exactly() -> None:
    request = _assemble(*FIXED_INTENT_INPUTS, model_profile=FIXED_PROFILE)
    assert request.count(TASK_SENTENCE) == 1, request
    assert f"\n\n{TASK_SENTENCE}\n\n{RETURN_MARKER}" in request, request
    task = request[request.index("# Your task") :]
    assert TASK_SENTENCE in task


def test_with_assumptions_both_sentences_precede_return_exactly_in_order() -> None:
    request = _assemble(*FIXED_INTENT_INPUTS, assumptions=ASSUMPTIONS, model_profile=FIXED_PROFILE)
    assert request.count(ASSUMPTIONS_TASK_SENTENCE) == 1
    assert request.count(TASK_SENTENCE) == 1
    # Updated on purpose by Issue #289: its checking sentence sits between the two.
    expected = (
        f"{ASSUMPTIONS_TASK_SENTENCE}\n\n{CHECKED_SENTENCE_289}\n\n"
        f"{TASK_SENTENCE}\n\n{RETURN_MARKER}"
    )
    assert expected in request, request


# --- criterion 4: absent or malformed profile keeps the bytes ----------------------


def _malformed_profiles() -> list[Any]:
    cases: list[Any] = [pytest.param(None, id="none"), pytest.param({}, id="empty_mapping")]
    for key in ("id", "provider", "model"):
        missing = dict(FIXED_PROFILE)
        missing.pop(key)
        cases.append(pytest.param(missing, id=f"{key}_missing"))
        for label, bad in (("empty", ""), ("int", 7), ("none", None), ("list", ["x"])):
            broken: dict[str, Any] = dict(FIXED_PROFILE)
            broken[key] = bad
            cases.append(pytest.param(broken, id=f"{key}_{label}"))
    return cases


@pytest.mark.parametrize("profile", _malformed_profiles())
def test_an_absent_or_malformed_profile_keeps_the_request_byte_identical(profile: Any) -> None:
    base = _assemble(*FIXED_INTENT_INPUTS)
    assert _assemble(*FIXED_INTENT_INPUTS, model_profile=profile) == base
    with_assumptions = _assemble(*FIXED_INTENT_INPUTS, assumptions=ASSUMPTIONS)
    assert (
        _assemble(*FIXED_INTENT_INPUTS, assumptions=ASSUMPTIONS, model_profile=profile)
        == with_assumptions
    )


def test_the_base_digests_hold_with_model_profile_none() -> None:
    base_module = _load_test_module("test_intent_check_reads_assumptions")
    domain_text = base_module._domain_2_0_text()
    assert _sha(_assemble(*FIXED_INTENT_INPUTS, model_profile=None)) == BASE_INTENT_SHA256
    assert (
        _sha(_assemble(*FIXED_INTENT_INPUTS, domain_text, model_profile=None))
        == base_module.BASE_DOMAIN_2_0_INTENT_SHA256
    )


def test_the_base_digests_hold_without_the_argument() -> None:
    base_module = _load_test_module("test_intent_check_reads_assumptions")
    assert _sha(_assemble(*FIXED_INTENT_INPUTS)) == BASE_INTENT_SHA256
    assert (
        _sha(_assemble(*FIXED_INTENT_INPUTS, base_module._domain_2_0_text()))
        == base_module.BASE_DOMAIN_2_0_INTENT_SHA256
    )


# --- criterion 5: only id, provider and model are rendered -------------------------


def test_further_profile_keys_never_reach_the_request() -> None:
    loaded = {**FIXED_PROFILE, **SECRET_FIELDS}
    request = _assemble(*FIXED_INTENT_INPUTS, model_profile=loaded)
    assert request == _assemble(*FIXED_INTENT_INPUTS, model_profile=FIXED_PROFILE)
    assert SECTION_HEADING in request
    for key, value in SECRET_FIELDS.items():
        # Criterion 1's paragraph itself contains "endpoint_ref", so a bare
        # "endpoint" substring check cannot pass; the serialized key cannot occur.
        assert f"{key}:" not in request, key
        assert str(value) not in request, value
    for fragment in ("sentinel", "private.test", "SENTINEL"):
        assert fragment not in request


# --- criterion 6: the new pinned digest --------------------------------------------


def test_the_expected_request_has_the_pinned_digest() -> None:
    """The digest is of the text the Issue gives, built without the new source."""
    assert _sha(_expected(_assemble(*FIXED_INTENT_INPUTS), FIXED_PROFILE)) == (
        MODEL_PROFILE_INTENT_SHA256
    )


def test_the_request_with_a_fixed_profile_has_the_pinned_digest() -> None:
    request = _assemble(*FIXED_INTENT_INPUTS, model_profile=FIXED_PROFILE)
    assert _sha(request) == MODEL_PROFILE_INTENT_SHA256


# --- the service ---------------------------------------------------------------------


def _session_2_0(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    return TLS20._session_2_0(tmp_path, monkeypatch)


def _intent_requests(provider: Any, stage_id: str) -> list[str]:
    return [prompt for prompt in provider.requests if _is_intent(prompt, stage_id)]


def _reconstructed_request(session: Any, stage_id: str) -> str:
    """``assemble_intent_request`` without a profile, on the inputs of the current preview."""
    view = session.view()
    preview = view["pending_preview"]
    stage = TLS20._registry().get(WORKFLOW_ID, view["workflow_version"]).stage(stage_id)
    owned = {path.strip("/") for path in stage.owned_paths}
    files = preview["yaml_files"]
    under_review = {
        name: text for name, text in files.items() if name.removesuffix(".yaml") in owned
    }
    upstream = {
        name: text for name, text in files.items() if name.removesuffix(".yaml") not in owned
    }
    turns = [(turn["stage_id"], turn.get("answer") or "") for turn in view["turns"]]
    return _assemble(
        turns,
        stage_id,
        under_review,
        upstream,
        stage.intent_check,
        assumptions=preview.get("assumptions"),
    )


def _draft_binds_the_profile(session: Any) -> None:
    models = yaml.safe_load(session.view()["pending_preview"]["yaml_files"]["models.yaml"])
    assert models["models"], models
    for model in models["models"]:
        assert model["endpoint_ref"] == PROFILE["id"], model
        assert model["model"] == PROFILE["model"], model


# --- criterion 7: the 2.0 experiment-design and domain previews --------------------


def test_the_2_0_experiment_design_intent_request_names_the_session_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _session_2_0(tmp_path, monkeypatch)
    try:
        session.approve_until(MODELS_STAGE)
        session.answer_and_draft()
        session.service.preview_elicitation_stage(session.session_id)
        _draft_binds_the_profile(session)
        requests = _intent_requests(session.provider, MODELS_STAGE)
        assert len(requests) == 1, len(requests)
        [request] = requests
        assert request.count(_section(PROFILE)) == 1, request
        assert request.count(TASK_SENTENCE) == 1, request
        assert f"{TASK_SENTENCE}\n\n{RETURN_MARKER}" in request
        assert _without_additions(request, PROFILE) == _reconstructed_request(session, MODELS_STAGE)
    finally:
        session.close()


def test_the_2_0_domain_intent_request_in_the_same_session_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _session_2_0(tmp_path, monkeypatch)
    try:
        session.approve_until("domain")
        session.answer_and_draft()
        session.service.preview_elicitation_stage(session.session_id)
        requests = _intent_requests(session.provider, "domain")
        assert requests, "no domain intent request was sent"
        request = requests[-1]
        assert _has_neither(request), request
        assert request == _reconstructed_request(session, "domain")
        # The same session's experiment-design request does carry the section.
        session.service.approve_elicitation_stage(session.session_id, approved_by="researcher")
        session.answer_and_draft()
        session.service.preview_elicitation_stage(session.session_id)
        [models_request] = _intent_requests(session.provider, MODELS_STAGE)
        assert _section(PROFILE) in models_request
    finally:
        session.close()


def test_no_2_0_stage_other_than_experiment_design_gets_the_additions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _session_2_0(tmp_path, monkeypatch)
    try:
        session.approve_until(MODELS_STAGE)
        for stage_id in ("study-foundation", "openness", "theory", "domain"):
            requests = _intent_requests(session.provider, stage_id)
            assert requests, f"no {stage_id} intent request was sent"
            for request in requests:
                assert _has_neither(request), stage_id
    finally:
        session.close()


# --- criterion 7: the 1.0 experiment-design preview --------------------------------


def test_the_1_0_experiment_design_intent_request_names_the_session_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    monkeypatch.setenv("GENESIS_WORKFLOWS", str(WORKFLOWS))
    fixture = yaml.safe_load(HEATWAVE.FIXTURE.read_text())
    service = HEATWAVE._service(tmp_path)
    provider = HEATWAVE.HeatwaveProvider(fixture)
    service._elicitation_provider = lambda _profile_id, **_kwargs: provider
    try:
        session, _attempts, preview = HEATWAVE._drive(service, fixture, stop_stage=MODELS_STAGE)
        assert preview is not None
        assert session["workflow_version"] == "1.0"
        requests = _intent_requests(provider, MODELS_STAGE)
        assert len(requests) == 1, len(requests)
        [request] = requests
        assert request.count(_section(PROFILE)) == 1, request
        assert request.count(TASK_SENTENCE) == 1, request
        for stage_id in ("study-foundation", "openness", "theory", "domain"):
            for other in _intent_requests(provider, stage_id):
                assert _has_neither(other), stage_id
    finally:
        service.close()


# --- criterion 8: a profile that cannot be read ------------------------------------


class _Spy:
    """Wraps ``genesis.service.assemble_intent_request`` and records each call."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import genesis.service

        self.calls: list[tuple[tuple[Any, ...], dict[str, Any], str]] = []
        real = genesis.service.assemble_intent_request

        def wrapper(*args: Any, **kwargs: Any) -> str:
            result = real(*args, **kwargs)
            self.calls.append((args, kwargs, result))
            return result

        monkeypatch.setattr(genesis.service, "assemble_intent_request", wrapper)

    def requests_for(self, stage_id: str) -> list[str]:
        return [result for args, _kwargs, result in self.calls if _is_intent(result, stage_id)]


def _drafted_experiment_design(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    session = _session_2_0(tmp_path, monkeypatch)
    session.approve_until(MODELS_STAGE)
    session.answer_and_draft()
    return session


def test_a_removed_profile_leaves_the_preview_advisory_and_omits_the_additions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _drafted_experiment_design(tmp_path, monkeypatch)
    try:
        store = session.service._model_profiles_path()
        profiles = json.loads(store.read_text())
        profiles.pop(PROFILE["id"])
        store.write_text(json.dumps(profiles))
        spy = _Spy(monkeypatch)
        before = len(session.provider.requests)
        view = session.service.preview_elicitation_stage(session.session_id)
        assert view["pending_preview"] is not None
        check = view["pending_preview"]["intent_check"]
        assert check["status"] == "unavailable", check
        assert len(session.provider.requests) == before, "generate was called"
        assert not _intent_requests(session.provider, MODELS_STAGE)
        requests = spy.requests_for(MODELS_STAGE)
        assert len(requests) == 1, len(requests)
        assert _has_neither(requests[0]), requests[0]
    finally:
        session.close()


@pytest.mark.parametrize("error", [OSError, ValueError, TypeError])
def test_an_unreadable_profile_store_leaves_the_preview_and_omits_the_additions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    from genesis.service import GenesisService

    session = _drafted_experiment_design(tmp_path, monkeypatch)
    try:

        def unreadable(self: Any) -> dict[str, Any]:
            raise error("profile store unreadable")

        monkeypatch.setattr(GenesisService, "_load_model_profiles", unreadable)
        spy = _Spy(monkeypatch)
        view = session.service.preview_elicitation_stage(session.session_id)
        assert view["pending_preview"] is not None
        assert view["pending_preview"]["intent_check"]["status"] in {"unavailable", "ok"}
        requests = spy.requests_for(MODELS_STAGE)
        assert len(requests) == 1, len(requests)
        assert _has_neither(requests[0]), requests[0]
    finally:
        session.close()


# --- criterion 9: the request_digest cache still holds ------------------------------

BINDING_FINDING = {
    "verdict": "unsupported",
    "declaration": "models.models.heat-agent.model",
    "researcher_said": None,
    "draft_says": "model: scripted-model",
    "consequence": "the study runs on a model the researcher never named",
}


def test_re_previewing_an_unchanged_experiment_design_draft_reads_it_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _drafted_experiment_design(tmp_path, monkeypatch)
    provider = session.provider
    original = provider.generate

    def generate(request: Any) -> Any:
        if _is_intent(request.prompt, MODELS_STAGE):
            provider.requests.append(request.prompt)
            return provider._respond({"findings": [BINDING_FINDING]})
        return original(request)

    provider.generate = generate
    try:
        first = session.service.preview_elicitation_stage(session.session_id)
        first_check = first["pending_preview"]["intent_check"]
        assert first_check["status"] == "ok", first_check
        first_ids = [finding["id"] for finding in first_check["findings"]]
        assert first_ids, first_check
        second = session.service.preview_elicitation_stage(session.session_id)
        second_check = second["pending_preview"]["intent_check"]
        assert second_check["status"] == "ok", second_check
        assert [finding["id"] for finding in second_check["findings"]] == first_ids
        requests = _intent_requests(provider, MODELS_STAGE)
        assert len(requests) == 1, len(requests)
        # The one request read is the one that tells the reader the binding.
        assert _section(PROFILE) in requests[0], requests[0]
    finally:
        session.close()


# --- criterion 10: the finding AB regression ----------------------------------------


def test_finding_ab_the_reader_is_told_the_binding_comes_from_the_session_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At dev 5633fa0 the request names neither the profile id nor where the model came from."""
    session = _drafted_experiment_design(tmp_path, monkeypatch)
    try:
        session.service.preview_elicitation_stage(session.session_id)
        _draft_binds_the_profile(session)
        [request] = _intent_requests(session.provider, MODELS_STAGE)
        review_start = request.index(f"{REVIEW_HEADING} (stage: {MODELS_STAGE})")
        review_end = request.index("\n# ", review_start + 1)
        outside_review = request[:review_start] + request[review_end:]
        assert f"model profile `{PROFILE['id']}`" in outside_review, outside_review
        assert f"model `{PROFILE['model']}`" in outside_review
        assert "binding (endpoint_ref, provider and model) comes from this profile" in request
        assert "do not report it as unsupported" in request
    finally:
        session.close()
