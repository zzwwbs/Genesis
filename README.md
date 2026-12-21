# GENESIS — GENerative Environment for Simulation of Interactive Systems

GENESIS is research infrastructure for studying open-ended social processes with generative simulation. It is a local-first Python system: a study is authored as a versioned, approved study package, compiled into an immutable build, executed locally, and recorded in SQLite with content-addressed objects. Runs export as integrity-checked evidence bundles and as flat analysis tables (CSV and Parquet) for the researcher's own statistics.

## Background

Many social and sociotechnical processes are open-ended: people and organisations respond to rules, platforms and one another in ways that cannot be fully anticipated. Agent-based models can simulate how such processes unfold, but what agents can do is usually fixed in advance. Generative AI lets selected behaviours and content take shape during a simulation instead, which opens new questions for research — and makes it harder to keep the link between a study's theory, its model and its evidence.

## Objectives

GENESIS helps researchers use generative AI in simulation without losing control of the study:

- **Theory-driven design** — decide explicitly where generation is allowed, what role it plays, and in what context it operates.
- **Specification separate from execution** — a study is a versioned, reviewable package, independent of the software that runs it.
- **Traceable evidence** — every run records what each agent saw and produced, so results can be inspected, compared across runs and replayed.
- **Researchers in charge** — AI assists with specifying and running studies; decisions about theory, design and interpretation stay with the researcher.

The rules that make that true are:

- **Declaration before code.** On the guided path and in agent mode, study code is declared before it runs, in specification terms that compile checks and the runtime enforces; an imported package's undeclared code is accepted only by import and labelled opaque.
- **Code as an escape hatch.** A fixed rule is expressed by a core executor when one can carry it; package code is for a rule no core executor can express, and says in its declaration why.
- **Agent edits as previewed proposals.** Agent mode works through the same elicitation session, package and record as the guided path; its edits are proposals, previewed with evidence before they alter the specification, never applied directly.
- **Human approval of every stage.** Only the researcher approves a stage; an agent never approves its own package, and each function's declaration is previewed with the code.
- **A re-run and a replay each say what they reproduce.** A re-run is a new realization; a full replay reuses recorded model outputs and re-runs study code live after its hash check, and reports whether its result matches the source or is not comparable. Package code covers new studies, while a process supplied at run time by the caller keeps the stated limitation that a replay does not reproduce it.
- **Extensions are shared code only.** The extension executor stays for code shared across studies, installed and versioned; the evidence bundle names its id, version and hash, and study-specific rules go in the package.

A fixed rule is declared with `mode: operations` when it is routing items along a relation, aggregating records by group under a predicate, or ranking or taking the top k. The rest stays package code: sampling per pair and any random draw, arithmetic or a derived value, a union of two lists, keeping the latest k per key, and updating a relation from responses. The core admits an operation only when it is stated without domain nouns, is needed by two unrelated studies, is one mechanism and is checked at compile. The heatwave test study (`tests/fixtures/heatwave_feeds/`) declares its closed rules this way and is the worked example. The recorded clickbait v6 study implements its closed rules in package code; a test copy that is not published re-declares them with operations and gives the code version's results.

This README provides two instruction sets:

- **[Part 1 — Instructions for an AI agent](#part-1--instructions-for-an-ai-agent)**: authoring, compiling, running and analysing a study headlessly.
- **[Part 2 — Instructions for a human researcher](#part-2--instructions-for-a-human-researcher)**: the approval-gated browser workflow.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'    # '.[dev]' adds pytest, ruff and mypy; 'pip install -e .' is enough to run
python -m pytest -q        # optional
genesis version
genesis serve --workspace ./genesis-workspace
```

Open http://127.0.0.1:8000/ui for the browser workflow or http://127.0.0.1:8000/docs for the API console.

The server has no authentication: it accepts only requests addressed to this machine (or the host given to `--host`), so do not expose it to untrusted networks. `--host 0.0.0.0` (or `::`) therefore still answers only `localhost`/`127.0.0.1` names; to reach it from another machine pass `--host <this machine's address>`.

---

# Part 1 — Instructions for an AI agent

## 1. Configure an OpenAI-compatible model

Generative processes call a model through a **model profile**; deterministic-only studies need none. Give the profile a base URL, a model name, and the name of the environment variable that holds the key:

```bash
export OPENAI_API_KEY="your-key"
genesis serve --workspace ./genesis-workspace
```

```python
from genesis.service import GenesisService

svc = GenesisService("./genesis-workspace")
svc.create_model_profile(
    {
        "id": "openai-default",
        "provider": "openai-compatible",
        "model": "<model>",
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
    }
)
svc.test_model_profile("openai-default")
```

With `api_key_env` the key is read from the environment at request time and stored nowhere. A key pasted into a profile as `api_key` is kept in the workspace's local profile store and never returned by any read; it is never written into a study package, build, run record or export. Compilation makes no provider calls. A study's `models.yaml` names a profile through `endpoint_ref`; a run refuses a local profile whose model or provider has drifted from the package. A model bound through `endpoint_ref` runs at the `max_concurrency` of the local profile that reference names, and `--max-concurrency PROFILE=N` takes that local profile's id.

A package model may name only a provider GENESIS has an adapter for: `openai-compatible` or `answer-pool`. Any other provider — for example `google` — is reported at compile as the warning `MODEL_PROVIDER_UNSUPPORTED`, and a run refuses it with `MODEL_PROVIDER`. `genesis validate` and `genesis compile` print it, with every other warning the build's `validation_report.json` holds, in the `warnings` list of the JSON they write.

A model a run would call — one bound by a `generative` or `semantic-evaluator` process — must resolve to a local profile: its `endpoint_ref` when it names one, else its own id. When no local profile has that id, compile and the guided preview report the warning `MODEL_PROFILE_UNRESOLVED`, naming the profile id to create or the `endpoint_ref` to point at an existing profile; a run refuses it with `MODEL_PROFILE`. Creating that profile clears the warning at the next compile or preview. `genesis validate` and `genesis compile` print that warning too, in the same `warnings` list. A compile finds the workspace at the directory the package and `--output` share; `genesis validate` finds it at the directory the package and `--output` share, or, without `--output`, at the directory the package and the current directory share — never at its temporary validation build.

`genesis compile -o` and `genesis validate -o` create the missing parent directories of the output. A compile keeps the build it writes. Validate keeps no build: it removes the build and the directories it created, deepest first, and stops at the first directory that existed before it ran. Neither removes anything that existed before the command.

A package model may declare `capabilities: [structured-output]`. When such a model runs a `generative` or `semantic-evaluator` process with an output schema, and its profile's provider is `openai-compatible`, GENESIS sends that schema on every request as `response_format` `json_schema` — the build's catalog schema, named by its schema id cut to 64 characters, without `strict` mode. An explicit `response_format` in the profile's or the package model's parameters wins and is sent unchanged. If the provider rejects the added format with HTTP 400, the call is retried once without it and the invocation's `provider_metadata.degraded_parameters` records `response_format`; an explicit format is never dropped this way.

A reply that is exactly one Markdown-fenced JSON block — three backticks, an optional `json` info string, the JSON, then three backticks — is read as that JSON, so a model that wraps its answer in a fence still satisfies the output schema. The trace records the reply exactly as received, fences included: `raw_response` and `raw_response_hash` are the provider's text, not the stripped body. A reply with text around the fence, more than one block, or a tilde fence is still read as plain text.

## 2. The canonical study package

A study is 7 YAML files plus optional `prompts/`, `schemas/`, `data/` and `code/` directories:

- `study.yaml` — identity and summary
- `theory.yaml` — constructs, theory functions, relations (with executable precedence and lag bindings), feedback
- `openness.yaml` — processes: model-backed (`generative`, `semantic-evaluator`) or closed (`computational`, `deterministic`, `stochastic`, `rule`, `state-transition`, `operations`, `recorded_artifact`, `extension`), each with a context policy
- `domain.yaml` — states, actors, artifacts, visibility policies (what each process may see, and scopes that keep only an actor's own records or feed — see **Visibility scope** in section 6), initialisation
- `protocol.yaml` — time model, factors or conditions, random streams, matching
- `outcomes.yaml` — datasets (analysis tables), simple outcome summaries, declared traces
- `models.yaml` — the model profiles generative processes use

The optional `code/` directory carries study code that belongs to the package: `<module>.py` files, and `code/declarations.yaml`, which declares each function the package binds and the assumption it carries (section 5).

The package fixes **what the study is**. How much of it to realise — replications, which conditions, which data worlds, an event cap — is chosen per run (section 4), so the build hash identifies one study rather than one sample size. The guided workflow's grammar, with worked templates, lives under `workflows/three-layer-study/`.

## 3. The compiler refuses what would silently do nothing

A declaration that compiles but is never read looks like a working design. The compiler refuses, with a named error, among others:

- a condition gate, availability rule or visibility `allow` entry that resolves to nothing (for example an artifact name where a state is expected — artifacts reach a model under `inputs`);
- a declared factor that no predicate, trigger, availability rule, context `allow` entry or executor parameter reads (`FACTOR_UNREAD`), because every cell would run the same study; a factor read only in study code is named in the executor's parameters, for example `reads_condition: [condition.factors.<factor>]`;
- two or more conditions that differ in nothing a predicate, trigger, availability rule, context `allow` entry or executor parameter reads (`CONDITIONS_INDISTINGUISHABLE`), because every one of them would run the same study; read a value that differs between them, for example `condition.<key>`, at one of those sites;
- an actor source whose first segment is not a state id (`ACTOR_SOURCE_NOT_STATE_ID`), because a state id must be lowercase kebab-case: name `official-accounts` rather than `official_accounts`. This also binds an empirically seeded state when its `initialization.state_field` is used as an actor source, so `state_field: creator_pool` with `actors.source: creator_pool.rows` is refused and both places need `creator-pool`. Only the first segment of `actors.source` and `actors.per.source` names a state, and the segments after it are keys inside that state (`population.creator_list` is accepted);
- a state-effect field that is not a state id (`STATE_EFFECT_NOT_STATE_ID`), for the same reason: the domain can declare only kebab-case state ids, so `state_effects: [{field: creator_memory, op: set}]` is refused and the message names `creator-memory`, the id it should have been;
- a visibility `allow` that hands a state marked `indexed_by: phase` or `indexed_by: day` whole to actors with no phase gate (`CONTEXT_TIME_INDEXED_UNGATED`), because the state holds a value for each phase or day and the actors would see the future on day 1. The entry is refused whether it names the state (`timeline`, `state.timeline`, a sub-path) or is the bare root `state`, which hands over every marked state. Gate each such allow on `protocol.phase` in the rule the runtime applies to that entry, record the decision in `whole_view`, or scope that exact allow entry to the current phase: the allow must name the state whole, the value type must be `array`, `object` or `json`, the scope must be keyed by that exact entry, its `in` must be `protocol.phase` alone, and its `field` must be `day` or `phase`. Marking is opt-in, so a package that marks no state is unchanged;
- a `whole_view` entry the policy does not allow, or one with an empty reason (`CONTEXT_WHOLE_VIEW_INERT`), because it records a decision about nothing: a whole-view acceptance must name a path the policy allows and give the researcher's reason;
- a model prompt with no `{context}` placeholder, so the model would answer blind;
- an inert `deterministic` process that declares `outputs` or `state_effects` (`EXECUTOR_INERT`), because that mode's executor returns nothing and the work would silently not happen; bind a mode that produces it, or mark the executor `supplied_at_run_time: true` when the run supplies it;
- a trigger or dependency key the scheduler never reads, a non-integer round, an immediate cycle (including one formed only when theory edges merge with declared ones);
- a `termination` other than `{type: end_time, at: <time_model.end>}`, and an unknown `trace_policy.retention` value;
- an outcome whose source, aggregation, missingness, window or join the evaluator would ignore or cannot compute;
- an empirical `data_source` outside the package, and output actor/phase fields a schema cannot hold.

## 4. Headless run

```python
from genesis.service import GenesisService

svc = GenesisService("./genesis-workspace")
draft = svc.create_specification({...})       # or svc.import_package("imports/<dir>")
# An edited package becomes the existing specification's next draft version:
draft = svc.import_package("imports/<dir>", specification_id="<id>", into_existing=True)
# Only the researcher approves the specification; an agent does not.
svc.approve_specification("<id>", draft["version"], "<researcher-id>")
compiled = svc.compile_study(None, "builds/<id>", specification_id="<id>")
svc.create_run({"id": "exp-1", "study_id": "<id>", "build": compiled["path"]})

# Plan first (no calls), then realise conditions x replications as runs.
svc.execute_protocol("exp-1", replications=1, max_events=2000, plan_only=True)
# The plan reports model_calls.per_run and .total as the worst case (every retry
# attempt and schema repair spent), and model_calls.expected_per_run and
# .expected_total as the count when every attempt succeeds first time;
# model_calls.note says which pair is which and what neither pair counts.
svc.execute_protocol("exp-1", replications=1, max_events=2000,
                     only_conditions=["<condition-id>"], parallel=True, worker_kind="thread")

svc.trace_run("exp-1-<condition-id>-1")
svc.export_run("exp-1-<condition-id>-1", "exports/run")      # one run's evidence bundle
svc.export_experiment("exp-1", "exports/exp-1-tables")        # every cell, stacked tables
```

The approval above is the researcher's: an agent does not approve its own package. A package brought in with `import_package` (or `genesis import`) is labelled imported without an elicitation record: its provenance states `origin: imported`, and a run of its build states `imported_without_elicitation_record: true` in its manifest.

A stored specification keeps `protocol.phases`, `model_freezing`, a theory delay's `rounds` and unknown `matching` keys across edits so that nothing is erased unseen; `genesis drop-unread <workspace> --specification <id> [--version <n>]` saves a new draft without them and prints what it removed.

`worker_kind="process"` starts child processes, so a script whose top-level code calls `execute_protocol` needs an `if __name__ == '__main__':` guard; without it the protocol fails with `PROCESS_POOL_FAILED` instead of a bare forkserver error. For a single run without a protocol, `svc.execute_run("<run-id>")` executes it (deterministic-only studies can pass `executor_overrides`). `max_events` is a spend guard: a run stopped by it is stored with `status: completed`, the same status a finished run has, but its execution record carries `stopped_by: max_events`, which is what marks it as truncated, and `export_experiment`'s `experiment.json` lists it with `complete: false` and `stopped_by: ["max_events"]`. A protocol leaves a cell the cap stopped out of `aggregates` and lists it under `capped_runs`, so a truncated cell is not averaged with the full ones; re-run it under a larger cap or a new experiment id.

**Interruptions.** Every completed call is committed before the next starts, so a run continues from its last committed event:

- **Pause** (`POST /runs/{id}/pause`, `genesis pause`) stops a run once the calls in flight finish; **resume** (`svc.resume_run`, `POST /runs/{id}/resume`, `genesis resume --run-id <id>`) continues it — also after GENESIS was restarted, or when the process running it stopped. A run that pauses itself on a provider condition writes `paused` and its `paused_by` reason in one transaction. If that write fails, the run is failed with a `failed_by` whose `error` begins `RUN_PAUSE_NOT_RECORDED:` and names the pause; if even that failure cannot be written, the run is left as an interrupted run, which `resume` continues. Resuming a replay child continues the replay: it is given the recorded executors and attempt allowance rebuilt from its stored mode and boundary and the source's records as they are at the resume, so a recorded step calls no provider; a child whose source cannot be read is refused with `REPLAY_RESUME_REFUSED` before it changes.
- **A refused command is one line, not a traceback.** When GENESIS refuses a command — a run whose lease another process holds, a resume of a cancelled run, a missing record — `genesis` prints the refusal's `CODE: message` on stderr and exits 1. A run whose process fails is reported as `RUN_FAILED` with the run id, process, phase and the reason its latest execution recorded under `failed_by`, and also exits 1. Any other error is a fault in GENESIS and still shows its traceback.
- **Provider problems pause instead of failing.** Rate limits, timeouts and server errors are retried with back-off first. If the provider still cannot serve a call — out of credit (HTTP 402), a rejected key (401/403, or HTTP 400 with `API_KEY_INVALID`), rate limiting or an outage that outlasts the retries — the run pauses, the call is not counted as a failure, and the run's latest execution records why (`paused_by`); when every attempt timed out, that record says so, with the configured timeout in seconds and the retry count. The pause is written with its reason in one write, so a paused run always says why; a pause that cannot be written fails the run with `RUN_PAUSE_NOT_RECORDED:` and the pause reason recorded, and when even that reason cannot be written the run is left as an interrupted run. Fix the cause, then resume. A protocol reports such cells under `paused_runs`. A model process that spends its last attempt on output that breaks its schema, or on a reply that cannot be read, pauses the same way with `paused_by.kind` `output_invalid`; resuming retries that invocation with fresh attempts numbered after the failed ones. Errors in the study itself (an invalid request, a bug in study code) still fail the run, and the run's latest execution records `failed_by`, with kind `process_failed` (naming the process, actors, phase, invocation, attempt and event) or `run_error` (a failure not tied to one attempt). A protocol cell the engine refuses before it starts is marked failed with `failed_by` of kind `refused` and the refusal as its error, while a cell refused because another execution holds it (`RUN_ALREADY_EXECUTING`) or the machine is out of disk (`OPERATIONS_BLOCKED`) is left exactly as it was.
- **One process per run.** Executing a run takes a lease in the workspace database, renewed while it runs. Another process asking to execute the same run is refused; a lease whose holder crashed expires after two minutes and can then be taken over.
- `retry_policy` is `{max_attempts, failure_policy: fail_run|use_declared_fallback|skip_with_event, fallback_outputs}`; `max_attempts` counts the first attempt, so "retry up to n times" is `max_attempts: n+1`; any other key is refused at compile.
- **Dataset operators.** A field's `op` is `copy`, `literal`, `arithmetic`, `comparison` or `conditional`; `arithmetic` takes `add|subtract|multiply|divide`, `comparison` takes `eq|ne|lt|lte|gt|gte`, `where` takes `eq|ne|lt|lte|gt|gte|truthy|falsy`, and a `conditional` condition takes `eq|ne|lt|lte|gt|gte|truthy|falsy`. A dataset has no `in` operator; `in` belongs only to the shared predicate grammar.

### Authoring through an elicitation session in agent mode

An agent authors a study through an elicitation session in agent mode, the same session, package and record the guided path uses. Start the session with `start_elicitation` (`POST /elicitation/sessions`) passing `specification_id`, `model_profile_id`, `mode: agent` and an `agent_id`; `researcher_id` defaults to `researcher`. In agent mode the `agent_id` must differ from `researcher_id`, `"assistant"` and `model_profile_id`, so the record can tell the agent from the researcher and from the model profile.

The agent records each researcher statement as a turn with `record_elicitation_statement` (`POST /elicitation/sessions/{session_id}/statements`, with `recorded_by` its `agent_id` and an optional `question`). That call makes no model call, covers no decision and changes no specification: it is the researcher's own words in the record, and the agent cannot advance the guided clarification loop by restating them.

The agent proposes a stage's edit with `propose_elicitation_edit` (`POST /elicitation/sessions/{session_id}/proposals`, with `proposed_by` its `agent_id`). Each proposal targets the session's current stage, and the stages are proposed and approved in workflow order. The proposal is a `SpecificationPatch` whose `evidence` entries cite the recorded turns in `source_turns`. The proposal is previewed and does not alter the specification until the researcher approves the stage. A proposal is applied to the stored specification, not to a pending guided draft, so a prompt that only the guided draft carried must be proposed at `/prompts/<id>`, and the preview's `REF_PROMPT` refusal says so.

Package code is proposed at the `openness` stage, once the earlier stages are approved and the session reaches it, as operations on `code/<module>.py` and `code/declarations.yaml`; a proposal that touches `code/` at any other stage is refused with `PATCH_PATH_FORBIDDEN`. Section 5 describes study code. Each bound declaration states its `assumption`, its `rationale` and its `evidence_refs` citing the recorded turns that asked for it; the openness preview refuses one that states no `evidence_refs` as `DECLARATION_UNSTATED`. A malformed `code/declarations.yaml` is refused at the openness preview as `DECLARATION_INVALID`. A declared parameter that no context item, input or package name matches, or that the binding process's context policy does not allow, is refused at the domain preview as `DECLARATION_PARAMETER_UNDECLARED`. The final stage and `compile_study` still refuse both.

Every compile error in an elicitation preview carries `blocking`, and, when it does not block, `clears_at` naming the later stage that clears it. A declared state or artifact read or write the domain has not declared yet, and a theory feedback slot the consumer's policy does not yet allow, are cleared at domain. The mark changes no approval.

A guided session that needs study code is refused with `GUIDED_NEEDS_STUDY_CODE`. Continue it in agent mode with `change_elicitation_mode` (`POST /elicitation/sessions/{session_id}/mode`, with `mode`, `requested_by` the session's `researcher_id` and an `agent_id`), and return to guided the same way; the change keeps one session and one package, keeps the pending draft and clears its preview.

Only the session's `researcher_id` approves a stage, through `approve_elicitation_stage` (`POST /elicitation/sessions/{session_id}/approve`, with `approved_by`). In an agent session, or in a session that has ever changed mode, an approver other than the session's `researcher_id` is refused with `STAGE_APPROVAL_REQUIRED`; the agent never approves its own package, at any stage.

```python
from genesis.service import GenesisService

svc = GenesisService("./genesis-workspace")
session = svc.start_elicitation({
    "specification_id": "<id>",
    "model_profile_id": "<profile>",
    "mode": "agent",
    "agent_id": "<agent-id>",
    "researcher_id": "<researcher-id>",
})
session_id = session["session_id"]
svc.record_elicitation_statement(
    session_id, "<what the researcher said>", recorded_by="<agent-id>", question="<question>"
)
# The session starts at the first stage, study-foundation; each later stage,
# including the code proposal at openness, follows in workflow order.
svc.propose_elicitation_edit(
    session_id,
    {
        "stage_id": "study-foundation",
        "base_specification_version": 1,
        "operations": [
            {"op": "replace", "path": "/study/title", "value": "<title>"},
        ],
        "evidence": [{"target": "/study", "source_turns": [1]}],
    },
    proposed_by="<agent-id>",
)
# The researcher approves the previewed stage; the agent does not approve its own package.
svc.approve_elicitation_stage(session_id, approved_by="<researcher-id>")
```

## 5. Implementing processes

- **Computational** processes declare `executor.parameters.entry_point` as `package:<module>:<function>` for study code in the package (described below), or `module:function` for outside code accepted by import. The function receives a `ProcessInvocation` with `actor_ids`, `phase`, `condition`, a read-only `context` scoped by the process's context policy (collections are frozen — test with `collections.abc.Mapping`, never `isinstance(dict)`), and `inputs` (resolved artifact instances, keyed by instance id, value under `value`). It returns a `ProcessResult` or a plain mapping, and a state is also written from an output the process declares in its `state_effects`; "The study-code contract" below states the signature, return forms, state and artifact routes, and what the declaration must name. Reference implementations live in `tests/executor_functions.py`.
- **Run-supplied executors.** A `deterministic` process whose executor the run supplies through `executor_overrides` — a test harness, an embedded runner, or another caller that passes a callable — must declare `supplied_at_run_time: true` on its executor: `executor: {mode: deterministic, supplied_at_run_time: true}`. Without the marker, compile refuses the process with `EXECUTOR_INERT` when it declares `outputs` or `state_effects`, because the mode's own executor returns `{}` and the work would silently not happen. The marker is accepted only on `deterministic`; every other mode produces its own work and is refused if it carries the marker. A run that supplies no executor for a marked process is refused before it starts with `RUN_EXECUTOR_NOT_SUPPLIED`, naming every unsupplied process; supply each through `executor_overrides`. A replay is not refused, and a new replay child of a build with a marked process records the unsupplied processes in `replay_unsupplied_processes`.
- **Generative** processes declare `prompt_ref` (a plain-text `prompts/<id>.txt` template; context reaches the model only through `{context}` or `{context.<path>}`, with `{phase}` and `{actor_ids}` also filled), an `outputs` artifact with a JSON Schema (Draft 2020-12), and `openness_rationale` / `closure_rationale`. The model must return schema-valid JSON. Condition labels and engine provenance are removed from what the model sees.
- **Engine-filled fields.** An output may declare `actor_fields: [<field>]` and `phase_fields: [<field>]`; the engine writes the acting actor's id and the round there, over whatever the model returned. Use them for any field a later step joins on — a model asked to repeat an id back gets it wrong. The experiment-design drafting text asks for each such field in the output's schema, typed `string` for an actor field and `integer` for a phase field. The openness preview warns when a model process with actors leaves them out, so the declaration is made at the stage that owns it.

### Choosing an executor for a fixed rule

A fixed rule is one with no model call. Pick the closed executor that can express it; a declarative one reads only the context its policy admits, while study code receives the whole invocation.

- `state-transition` — for a rule that replaces, raises, extends or edits one or more states. It needs `parameters.operations`, a list of `{op, state, value}` or `{op, state, value_from}`; `value_from` is a dotted path into the invocation namespace (`condition`, `inputs`, `protocol.phase`, and the rest), read through the context policy. The operations are `set | increment | append | add-relation | remove-relation`; any other op is refused. `increment`, `append`, `add-relation` and `remove-relation` also read the state's current value, so the policy must admit that state. Declare each state it writes in `state_effects` as `{field, op}`.
- `operations` — for a fixed rule expressed as an ordered list of core operations. It needs `parameters.operations`, a list of entries each with an `op`, its parameters, an optional `id` and optional `writes`; a later operation reads an earlier one as `result:<id>`. Every read is resolved through the context policy, never from the raw invocation. A state may be read bare or under `state.`, whichever spelling the policy allows; when the spelling written is delivered, it is the one read. Every write must be declared in `outputs` (for `{output: <artifact_type>}`) or in `state_effects` with its op and key (for `{state, op, key}`), or the run is refused with `OPERATION_WRITE_UNDECLARED` before any process runs. The core operations are `route | aggregate | rank`. Each event of an operations process records, per operation in order, its `id`, its `op` and the SHA-256 of its canonical JSON result.
- `rule` — for a fixed decision table. It needs `parameters.rules`, a list in which each rule has a `when` predicate and the literal `outputs` and `state_effects` it returns; the first rule whose `when` holds answers, and an optional `parameters.default` answers when no rule does. A `when` path is read through the context policy, not from the invocation. The executor computes nothing from what it reads: the outputs and state values a rule declares are literals. To compute from a value, use code.
- `computational` — for a rule that computes what no core operation expresses: sampling per pair, a union of two lists, arithmetic or a derived value, keeping the latest k per key, or updating a relation from responses. It needs `parameters.entry_point` as `package:<module>:<function>` for study code in the package, or `module:function` for outside code accepted by import; the function receives a `ProcessInvocation` and returns a `ProcessResult` or a mapping (the **Computational** bullet above). This is study code, described next.
- `stochastic` — for a rule that draws random values. It needs `parameters.function` as `package:<module>:<function>` for study code in the package, or `module:function` for outside code accepted by import; the function receives the invocation and a `random.Random` seeded per invocation, so a replay draws the same values. This is study code too.
- `recorded_artifact` — for an artifact the run records rather than computes. It needs `parameters.outputs`, the mapping it returns on every invocation.
- `extension` — for an executor the service has registered. It needs an `extension_ref` the service has registered under that id; a run with an unregistered extension is refused with `EXECUTOR_UNREGISTERED`. A resume, replay or conformance check of a run whose recorded used extension changed or is no longer registered is refused as changed code.
- `deterministic` — the mode whose own executor returns nothing. Use it for a process that declares no work, or with `supplied_at_run_time: true` when the run supplies its callable through `executor_overrides`. Without the marker, a process that declares `outputs` or `state_effects` is refused with `EXECUTOR_INERT`, because that work would silently not happen; a process that declares neither compiles unmarked. A run that supplies no executor for a marked process is refused before it starts with `RUN_EXECUTOR_NOT_SUPPLIED`, unless it is a replay.

`rule` and `state-transition` return each state they write whole. Declare the state in `state_effects` as `field` and `op` only, without `from`, and write the whole new value. Neither executor can loop over actors, aggregate, rank or sample per pair. Routing along a relation, aggregating and ranking use `operations`, whose parameters, keys and checks are described above; sampling per pair still needs code, `computational` or `stochastic`. The 2.0 openness stage text states the same split (`workflows/three-layer-study/stages/10-openness.yaml`). The stage text also states that an operation's `writes` is a list whose entries are `{output: <artifact_type>}` or `{state, op, key}`, that a mixed rule may be split into an `operations` process and a remainder that needs code, and that a code-needing process is not marked `supplied_at_run_time`.

The heatwave test study (`tests/fixtures/heatwave_feeds/`) shows how a rule splits between the two processes. In the heatwave test study, the follow feed is one `route`, and the followed-plus-top-3 feed is `route`, `aggregate` and `rank` in one operations process followed by a code process for the union. The recorded clickbait v6 study implements `distribute`, `settle` and `top_3_leaderboard` in package code. A test copy that is not published splits each into an operations process followed by a code process: for the discovery draw and feed order, the zero rows, exposures and sanction, and the entry projection, respectively. That copy's runs give the code version's results. `apply_responses` stays package code in that copy as in v6. A per-actor carrier between the two processes is an output artifact declared with `lifecycle_scope: round`, and a whole-round carrier is a state written with `op: set`.

**A declarative executor reads only what its context policy admits.** A `rule`'s `when` paths and a `value_from` path are resolved from the process's authorised context, not from the invocation, so each path they name must appear in the policy's `allow`: `condition.factors.<factor>`, the input artifact, the event path, or the state. An `increment`, `append`, `add-relation` or `remove-relation` op also reads the state's current value, so the policy must admit that state; a `set` with a literal `value` reads nothing. A path the policy omits resolves to nothing: the rule falls to `default`, and the run reports no error.

A reset, a decision table, and the visibility policy the decision table reads through:

```yaml
# state-transition: empty the round's articles at phase 0
- id: reset-articles
  executor:
    mode: state-transition
    parameters:
      operations:
        - {op: set, state: articles, value: []}
  context_policy: public
  state_effects:
    - {field: articles, op: set}
  trigger: {phase: 0, repeat: false}
```

```yaml
# rule: the first matching rule answers, default answers when none does
- id: apply-penalty
  executor:
    mode: rule
    parameters:
      rules:
        - when: {path: condition.factors.governance, op: eq, value: strict}
          outputs:
            governance-decision: {penalty: 0.5}
      default:
        outputs:
          governance-decision: {penalty: 0.0}
  context_policy: rule-context
  outputs:
    - {artifact_type: governance-decision, schema_ref: governance-decision}
  trigger: {phase: 0, repeat: false}
```

```yaml
# domain.yaml: the rule's when path is read only if the policy admits it
visibility:
  - id: rule-context
    allow:
      - condition.factors.governance
```

Remove `condition.factors.governance` from `rule-context`'s `allow`, and every cell answers with the default even though the package compiles clean.

### Study code: where it lives and how it is pinned

Study code is for a rule the declarative executors cannot express. New study code — on the guided path, in agent mode, or in a headless package — lives inside the package, in Python modules under `code/`, and one `code/declarations.yaml` declares every function the package binds. A `computational` process names a function as `package:<module>:<function>` in `parameters.entry_point`; a `stochastic` process names it the same way in `parameters.function`.

The declaration is data, read before any code loads. Each `functions` entry names the function's `id`, `module` and `function`; states its `assumption` (the researcher's requirement in specification terms) and its `rationale` (why no core executor carries it); lists the `parameters` it reads and the state and artifact paths it `reads` and `writes`; and sets `draws_random` true exactly for a `stochastic` function. Compile checks the declaration against the package, and the runtime refuses an effect or output the declaration does not name.

```yaml
# code/declarations.yaml: one entry per package function
schema_version: "1.0"
study_id: tone-study
functions:
  - id: tone-score
    module: scoring
    function: score
    assumption: "Under the tone condition, a post carries the cell's tone."
    rationale: "No core executor carries a rule that selects a value by the cell's tone."
    draws_random: false
    reads:
      condition:
        - condition.factors.tone
```

```python
# code/scoring.py: study code carried by the package
def score(invocation):
    return {"tone": invocation.context.data["condition"]["factors"]["tone"]}
```

```yaml
- id: score
  executor:
    mode: computational
    parameters:
      entry_point: package:scoring:score
      reads_condition:
        - condition.factors.tone
  context_policy: score-context
  trigger: {phase: 0, repeat: true}
```

```yaml
# domain.yaml: the context view admits the factor the function reads
visibility:
  - id: score-context
    allow:
      - condition.factors.tone
```

The build's closure carries `code/`, and `source_hash` covers those bytes, so a changed byte of a module or of `code/declarations.yaml` changes the build hash. A run loads the function from the build's own `closure/code/<module>.py`, never from the editable package directory or a module on `sys.path`, under the package-unique module name `genesis_package_<package_closure_digest[:16]>_<module>`. The closure digest is part of that name, so two studies cannot collide, and a build with different code loads under a different name. The run manifest records the module's `source_sha256` and the declaration's digest beside the reference.

Compile refuses a declaration that names code the package does not carry with `DECLARATION_NO_CODE`, one whose bound function states no `assumption` or `rationale` with `DECLARATION_UNSTATED`, a read the package does not declare with `DECLARATION_READ_UNDECLARED`, a write the package cannot hold with `DECLARATION_WRITE_UNDECLARED`, and a declaration whose `draws_random` disagrees with its process's mode with `DECLARATION_RANDOM_MODE`. At the openness preview a malformed declaration is refused as `DECLARATION_INVALID`. At the domain preview a declared parameter that no context item, input or package name matches, or that the binding process's context policy does not allow, is refused as `DECLARATION_PARAMETER_UNDECLARED`. The final stage and `compile_study` still refuse both. A `package:` reference that no declaration binds is refused with `PACKAGE_CODE_UNDECLARED` unless the package is one accepted by import. At run time, an effect or output the declaration does not name is refused with `PACKAGE_CODE_EFFECT_UNDECLARED`. A run whose outside code cannot be located is refused with `RUN_CODE_UNPINNED`, unless the executor is supplied through `executor_overrides`. A resume whose code or declaration changed since the run was frozen is refused with `RUN_CODE_CHANGED`, and a replay with `REPLAY_CODE_CHANGED`: restore that code, or start a new run. A used extension the run recorded is checked the same way: a changed or no-longer-registered one is refused with the same two codes, naming the extension.

A factor read only in study code is invisible to the compiler. Name it on the executor's parameters as `reads_condition: [condition.factors.<factor>]`; without that, the compiler refuses the factor with `FACTOR_UNREAD`, or the conditions with `CONDITIONS_INDISTINGUISHABLE`, because every cell would run the same study. The function receives the whole `ProcessInvocation`: `invocation.condition` is the cell's condition (`{"id": ..., "factors": {...}}`), set by the run whatever the process's `context_policy` says, while `invocation.context.data` holds only the paths that policy admits. So a function that reads `invocation.condition["factors"]["<factor>"]` needs no policy entry, and one that reads the factor through `invocation.context` needs `condition.factors.<factor>` in the policy's `allow`. `reads_condition` tells the compiler the factor is used; it does not add the factor to either place. The example above reads the factor through `invocation.context`, so its policy admits it and the declaration states it in `reads.condition`.

A plain mapping a function returns is its `outputs`; an output whose key is a state field the process declares in its `state_effects` writes that state under the declared effect (whole value for a plain `set`, or the declared `op` and `key`), and a `ProcessResult` writes its `state_effects` directly. The study-code contract below states both routes.

Outside code is the import-only path. A `module:function` reference to code outside the package is accepted for a package accepted by import: the process is labelled outside code, the run manifest pins its reference and the file's `source_sha256`, and the reproducibility bundle carries a verified copy or names it missing. An elicitation session never produces one: a guided or agent session that reaches `openness` with such a process is refused with `GUIDED_NEEDS_STUDY_CODE`. Direct compile does not make that refusal; it belongs to the session.

### The study-code contract

This subsection states the contract between the runtime and a study-code function: the signature each executor mode calls, what a function may return, where its inputs reach it, and how its return value writes state or records an artifact.

```python
from genesis.runtime import ProcessResult

# ProcessResult's fields and their defaults; status is `succeeded`, `failed` or `skipped`.
result = ProcessResult(
    status="succeeded",
    outputs={"signal-report": {"summary": "registered"}},
    state_effects={"evidence-count": 1},
    events=(),
    scheduling_effects=(),
    metadata={},
)
```

A `computational` function is called as `f(invocation)` through `CallableExecutor` and receives one `ProcessInvocation`. It may return a `ProcessResult` or a `mapping`: a mapping is used as the result's `outputs` (`ProcessResult(outputs=<mapping>)`). A `stochastic` function is called as `f(invocation, rng)` through `StochasticExecutor`, where `rng` is a `random.Random` seeded from the invocation (`random.Random(invocation.seed)`); it must return a `mapping`, used as the result's `outputs` directly, and returning a `ProcessResult` is refused with a `TypeError`.

`ProcessResult` is `from genesis.runtime import ProcessResult`, a frozen dataclass with the fields `status` (default `"succeeded"`; the accepted values are `succeeded`, `failed` and `skipped`), `outputs` (default `{}`), `state_effects` (default `{}`), `events` (default `()`), `scheduling_effects` (default `()`) and `metadata` (default `{}`).

**How a state reaches the function.** `invocation.context` is a read-only `ContextEnvelope` whose `data` holds only what the process's context policy admits, and each allowed path is placed at the same dotted position it was written in the policy's `allow` list. So `allow: [scores]` delivers the value at `invocation.context.data["scores"]`, while `allow: [state.scores]` delivers it at `invocation.context.data["state"]["scores"]`; the two spellings are different keys. A state the policy does not admit is absent from `invocation.context.data`, not present in it.

**The condition and the inputs.** `invocation.condition` is always the cell's condition, `{"id": ..., "factors": {...}}`, whatever the process's context policy says, so a function reads a factor at `invocation.condition["factors"]["<factor>"]`. Reaching a factor through `invocation.context` still requires `condition.factors.<factor>` in the policy's `allow`; the "Study code: where it lives and how it is pinned" subsection above describes that route and `reads_condition`. `invocation.inputs` is always resolved from the process's declared `inputs`, keyed by artifact instance id with the artifact's value under `value` (`invocation.inputs[<instance id>]["value"]`), regardless of the context policy. The policy gates only the `inputs` namespace in `invocation.context.data`: that namespace appears when the policy admits `inputs`, and a declaration whose `reads.artifacts` names an artifact the policy does not admit is refused at compile with `DECLARATION_READ_UNDECLARED`.

**How state is written.** A result's `state_effects` may take either form: a mapping `{field: whole value}` or a list of `{field, op, value}` effects with an optional `key` (and `reducer` for `custom`). The list form accepts the ops `set`, `increment`, `append`, `put`, `add-relation`, `remove-relation`, `remove` and `custom`. When a result carries no `state_effects`, the runtime derives state effects from its outputs: when every declared effect in the process's `state_effects` is a plain whole-field `set` (no `key`, op `set`), each output whose key is a declared state field writes that state whole as `{field: value}`; when any declared effect has a `key` or an op other than `set`, the declared effect is applied to the output instead, reading the output named by the effect's `from` (defaulting to the field) and applying its `op` and `key` (a `key` of `actor` writes under the acting actor's id). That outputs-to-declared-state route is the only way a `stochastic` function writes state, since it returns a mapping.

**How an output becomes an artifact.** An output whose key is an artifact id in the build's artifact catalogue is stored as an artifact instance for the run, and the process must declare that artifact in its `outputs` (with `artifact_type` and `schema_ref`) for the package to compile. For a declaration-bound process, the declaration's `writes.artifacts` must name every such artifact and its `writes.states` must name every state the result writes; otherwise the result is refused before anything commits with `PACKAGE_CODE_EFFECT_UNDECLARED`. One function returns an artifact beside a state write in one `ProcessResult` carrying both `outputs` and `state_effects`.

The examples below use one module and one package; each function is bound by one process and one declaration entry.

```python
# code/contract.py
from genesis.runtime import ProcessResult


def copy_score(invocation):
    value = invocation.context.data["state"]["scores"]
    return ProcessResult(state_effects={"copied": value})


def read_condition(invocation):
    factor = invocation.condition["factors"]["signal"]
    return {"signal-code": 1 if factor == "low" else 2}


def advance_offset(invocation):
    return ProcessResult(
        state_effects=[
            {"field": "offset", "op": "increment", "value": 2},
        ]
    )


def draw_value(invocation, rng):
    return {"draw-value": rng.randint(1, 6)}


def emit_report(invocation):
    return ProcessResult(
        outputs={"signal-report": {"summary": "registered"}},
        state_effects={"evidence-count": 1},
    )
```

```yaml
# domain.yaml: states, the artifact catalogue and the context policies
states:
  - id: scores
    value_type: integer
    initial: 7
  - id: copied
    value_type: integer
    initial: 0
  - id: signal-code
    value_type: integer
    initial: 0
  - id: offset
    value_type: integer
    initial: 1
  - id: draw-value
    value_type: integer
    initial: 100
  - id: evidence-count
    value_type: integer
    initial: 0
artifacts:
  - id: signal-report
    artifact_type: signal-report
    schema_ref: signal-report
    visibility: private
    lifecycle_scope: round
visibility:
  - id: copy-policy
    allow: [state.scores]
  - id: empty-policy
    allow: []
```

```yaml
# openness.yaml: processes binding the module
- id: copy-score
  executor:
    mode: computational
    parameters:
      entry_point: package:contract:copy_score
  context_policy: copy-policy
  trigger: {phase: 0, repeat: false}
  state_effects:
    - {field: copied, op: set}
- id: read-condition
  executor:
    mode: computational
    parameters:
      entry_point: package:contract:read_condition
      reads_condition:
        - condition.factors.signal
  context_policy: empty-policy
  trigger: {phase: 0, repeat: false}
  state_effects:
    - {field: signal-code, op: set}
- id: advance-offset
  executor:
    mode: computational
    parameters:
      entry_point: package:contract:advance_offset
  context_policy: empty-policy
  trigger: {phase: 0, repeat: false}
  state_effects:
    - {field: offset, op: increment}
- id: draw-value
  executor:
    mode: stochastic
    parameters:
      function: package:contract:draw_value
  context_policy: empty-policy
  trigger: {phase: 0, repeat: false}
  state_effects:
    - {field: draw-value, op: increment}
- id: emit-report
  executor:
    mode: computational
    parameters:
      entry_point: package:contract:emit_report
  context_policy: empty-policy
  trigger: {phase: 0, repeat: false}
  outputs:
    - {artifact_type: signal-report, schema_ref: signal-report}
  state_effects:
    - {field: evidence-count, op: set}
```

```yaml
# code/declarations.yaml: one entry per function
schema_version: "1.0"
study_id: contract-study
functions:
  - id: copy-score
    module: contract
    function: copy_score
    assumption: "The copied marker records the fixed initial score."
    rationale: "No core executor copies one fixed state into another."
    draws_random: false
    reads:
      states: [scores]
    writes:
      states: [copied]
  - id: read-condition
    module: contract
    function: read_condition
    assumption: "The signal condition sets the cell's code."
    rationale: "No core executor maps a condition factor to a code without a policy read."
    draws_random: false
    reads:
      condition: [condition.factors.signal]
    writes:
      states: [signal-code]
  - id: advance-offset
    module: contract
    function: advance_offset
    assumption: "Each invocation advances the offset by two."
    rationale: "No core executor performs arithmetic on the declared state value."
    draws_random: false
    writes:
      states: [offset]
  - id: draw-value
    module: contract
    function: draw_value
    assumption: "Each invocation draws a seeded value from one to six."
    rationale: "No core executor draws a random integer into a state."
    draws_random: true
    writes:
      states: [draw-value]
  - id: emit-report
    module: contract
    function: emit_report
    assumption: "Each invocation emits a report artifact and records its count."
    rationale: "No core executor emits an artifact beside a state write."
    draws_random: false
    writes:
      states: [evidence-count]
      artifacts: [signal-report]
```

### The `code/declarations.yaml` reference

`code/declarations.yaml` is read as data before any package code loads. Its top-level keys are:

- `schema_version` — required; the string `"1.0"`, the only accepted value.
- `study_id` — required; the package's `study_id` string, which must match `study.yaml`.
- `functions` — required; a list of declaration entries.

An unknown top-level key is refused as `DECLARATION_INVALID`. Each entry in `functions` admits these keys:

- `id` — required; a stable identifier naming the declaration.
- `module` — required; the single Python identifier of the module under `code/` (no dotted or path forms).
- `function` — required; the module-scope function name the entry binds.
- `draws_random` — required; a boolean, true exactly for a `stochastic` function and false for a `computational` one.
- `assumption` — a string; required for a bound declaration, which must state it (a blank or absent value is refused as `DECLARATION_UNSTATED`).
- `rationale` — a string; required for a bound declaration, which must state it (a blank or absent value is refused as `DECLARATION_UNSTATED`).
- `evidence_refs` — a list of non-empty strings citing the recorded turns that asked for the function; required for a bound declaration of an elicitation package (one whose record's `origin` is `"elicitation"`). A value present but stating no ref is refused as `DECLARATION_UNSTATED`; a value that is not a list of strings is refused as `DECLARATION_INVALID` at `…/evidence_refs`; both refusals state this form.
- `parameters` — a list of `{name, type}` string pairs, optional. Each name names a condition path (`condition.…`), a context item the context policy allows (`context.data.…`), a process input (`inputs.…`), `phase` or `actor_ids` (or one of the always-declared `condition`, `condition.factors`, `context.data` and `inputs`), and never a setting in the executor's `parameters`. A malformed value is refused as `DECLARATION_INVALID` with the `{name, type}` form; an undeclared name is refused as `DECLARATION_PARAMETER_UNDECLARED` naming these roots and the executor-setting exclusion.
- `reads` — an optional mapping whose admitted keys are `artifacts`, `condition` and `states`; each value is a list of strings. A value that is not a mapping or an entry that is not a list of strings is refused as `DECLARATION_INVALID`, and the message names these admitted keys; an unknown key is refused as `DECLARATION_INVALID` naming the admitted keys.
- `writes` — an optional mapping whose admitted keys are `artifacts` and `states`; each value is a list of strings, with the same refusals as `reads`.
- `imports` — an optional list of strings naming modules the function imports.

For a bound declaration (one whose `module` and `function` match a process's `package:<module>:<function>` reference), `assumption` and `rationale` are required, and under an elicitation record `evidence_refs` is required too. An elicitation package's bound declaration must therefore state all three. An unbound declaration and an imported package are not required to state `evidence_refs`. A declaration that names a key outside these lists is refused as `DECLARATION_INVALID`.

### Checking the package against the research design

No intent check reads a package authored on the agent path. The guided workflow's Intent check compares a draft with what the researcher said in the conversation; seven YAML files written by hand have no conversation for it to read, so nothing compares the package with the researcher's statements. Do two things instead.

**The declarations are the requirement-to-declaration map.** Each statement the researcher made is carried by a declaration, and each declaration states the requirement it carries: its `assumption` says in specification terms what rule the researcher asked for, its `rationale` says why code is needed and what the function does, and its `evidence_refs` cites the recorded turns that asked for it. A package with an elicitation record must state `evidence_refs` on every bound declaration, and compile refuses one that does not with `DECLARATION_UNSTATED`. The openness preview refuses a bound declaration that states no `evidence_refs` as `DECLARATION_UNSTATED`, so openness cannot be approved until the agent states them. The domain preview refuses a declared read the binding process's context policy does not admit as `DECLARATION_READ_UNDECLARED`, so the domain proposal must allow it before the domain stage can be approved. The final stage and `compile_study` still refuse both faults. The declarations therefore travel in the package with the code, and the build pins both. A requirement a declarative executor carries is still traced to its file and id — for example `domain.yaml`'s visibility policy `public`, or `openness.yaml`'s process `apply-penalty` — and the researcher sees the declarations with the code before approving the package. The declarations are the map, and they are part of the build.

**Unit-test every function.** For each `computational` and `stochastic` function, write a test that calls it with a constructed `ProcessInvocation` — the actors, phase, condition and context the process will see — and asserts the rule the researcher stated: who receives what, what a value is worth, when a condition applies. A `stochastic` function also takes a `random.Random`; pass one you seeded so the assertion is repeatable. Run these tests before compiling. For example:

```python
import random

from genesis.runtime import ContextEnvelope, ProcessInvocation
from tests.executor_functions import computational_double, stochastic_tick

invocation = ProcessInvocation(
    "inv-1",
    "run-1",
    "score",
    actor_ids=("creator-1",),
    context=ContextEnvelope("public", "inv-1", {"counter": 3}, "digest"),
)
assert computational_double(invocation) == {"counter": 6}  # the rule: doubled
rng = random.Random(7)  # seeded, so the assertion is repeatable
assert 0 <= stochastic_tick(invocation, rng)["counter"] <= 5  # the rule: a tick in 0..5
```

### State ids are lowercase kebab-case

Every state id is lowercase kebab-case: lowercase letters and digits, words joined by single hyphens, starting with a letter — `creator-revenues`, never `creator_revenues` or `CreatorRevenues`. The same id names the state everywhere: `domain` states, `actors.source` and `actors.per.source` (first segment only), `state_effects` fields, visibility `allow` entries and `initialization.state_field`. The compiler matches the ids it is given, so an underscore in one place declares or reads a different state; section 3's `ACTOR_SOURCE_NOT_STATE_ID` and `STATE_EFFECT_NOT_STATE_ID` are its checks of that rule.

### Compile warnings to treat as questions

A compile can succeed with warnings: the build's `validation_report.json` lists them, and `genesis validate` and `genesis compile` print them in the `warnings` list of the JSON they write. A warning is not a refusal, but it names a place where the package says less than the study means. Read each one before running, and put its question to the researcher; do not run past it.

- `STATE_NEVER_WRITTEN` — a declared state that no process effect writes. With an `initial:` value it is fixed at that value for the whole run, which is right for fixed data and wrong if a process was meant to write it; without one it is never seeded. Question: is this fixed data, or a state some process should write?
- `CONTEXT_UNBOUNDED` — a visibility `allow` path that hands a whole collection to every actor with no `scope`, `cardinality` or `aggregate`, such as an `exchanges` path that grows every round or a list state handed over whole. Question: should the view be scoped or capped, or is the whole history intended? A `whole_view` entry with a reason records that decision.
- `OPENNESS_UNJUSTIFIED` — a `generative` process that no theory mapping references. Question: which theory decision makes this generation necessary, and where is it recorded?
- `FEEDBACK_SLOT_UNFED` — a visibility `allow` for a `feedback.<slot>` that no theory feedback declares as its `context_slot`. Question: which feedback writes into this slot, or is the channel dead?
- `READS_MANY_WRITES_ONE` — a process reads every instance of an artifact and answers with one record naming one instance. Question: should it run once per instance (`actors.per`), or answer with a list?
- `TRIGGER_ROUNDS_WITHOUT_REPEAT` — a condition trigger lists several rounds without `repeat: true`, so it fires once, in the first of them. Question: should it repeat in each listed round?
- `TIME_MODEL_END_DEFAULT` — no `time_model.end` is declared, so the run stops after 100 rounds. Question: what end did the researcher intend?
- `MODEL_PROVIDER_UNSUPPORTED` — a package model names a provider with no adapter. Question: which supported provider should it use? A run refuses it.
- `CONTEXT_POLICY_UNBOUND` — a visibility policy no process binds. Question: which process should use it, or should it be removed?
- `ACTOR_SOURCE_UNDECLARED_KEY` — an actor source reads a key the state's declared initial does not hold. Question: does a process write that key before the run reads it?
- `INPUT_ARTIFACT_TYPE_ONLY` — a process reads an artifact id that nothing produces; only its type is produced. Question: does a producer key its output by that id, or is the input empty in every round?
- `OUTPUT_ENGINE_FIELD_UNDECLARED` — a generative or semantic-evaluator process with actors declares an output without `actor_fields`, or a repeating one declares an output without `phase_fields`, so the model, not the engine, would write the actor id or the round. Question: should the engine write the actor id or the round into a named output field (`actor_fields`, `phase_fields`), or does nothing join on it?

## 6. Key concepts for agents

- **Timing.** `dependencies: {after: [<process>]}` orders processes **within a round**. A lag is declared explicitly: `delay: {rounds: 1}` for every edge, or `delay: {per_dependency: {<process>: 1}}`; a theory precedence relation can carry `lag_rounds`. A `trigger` is `{phase: N, repeat: true}`, `{type: condition, predicate: {...}, repeat: true}` or `{type: event, event: <id>}`.
- **Condition gates** read factor levels at `condition.factors.<factor_id>` and the round at `protocol.phase`.
- **Time-indexed state.** A state that holds a value for each phase or day is marked `indexed_by: phase` or `indexed_by: day`; nothing in its value tells a timeline from a lookup table, so the marking is what the compiler reads. The marking is opt-in, and a state without it compiles as before. Every visibility `allow` that can hand such a state to actors is checked: a **path entry** names the marked state (`timeline`, `state.timeline`, or any sub-path of either), and the **bare root `state`** is checked against every marked state the domain declares, because it hands over the whole state mapping. The entry is accepted only when one of three things holds. Either the rule the runtime applies to that entry -- the path-keyed `available_when` rule if there is one, otherwise the policy-wide rule, with `domain.availability` merged in and inline predicate keys read as a predicate -- is a phase gate: a numeric `after_round` or `before_round`, or a predicate that reads `protocol.phase` under `all`/`any`/`not`. Or the policy records the entry's path in `whole_view` with a non-empty reason saying the whole view is intended. Or the policy scopes that exact allow entry to the current phase: the allow must name the state whole (not the bare root, not a sub-path), the state's value type must be `array`, `object` or `json` (`object` when undeclared), the scope must be keyed by that exact allow entry, its `in` must be `protocol.phase` alone, and its `field` must be `day` or `phase` -- the shape in which the runtime's `_apply_scope` filters a list or mapping element by element, so each actor sees only its own day's record. A scope on any other field, a union selector, or the other spelling does nothing and is refused. A `whole_view` path is also exempt from the `CONTEXT_UNBOUNDED` warning, which asks for exactly that record. An entry listed in `redact` is never handed over and is not checked. A gate that always passes, such as `after_round: 0`, still counts: compile checks that a gate is applied, and what it says is the researcher's decision. A `whole_view` key the policy does not allow, or an empty reason, is refused with `CONTEXT_WHOLE_VIEW_INERT`.
- **Visibility scope.** A visibility policy's `scope` maps a path in the policy's `allow` to `{field, in}` — no other key is accepted (`CONTEXT_SCOPE_INVALID`) — and keeps the elements of that collection whose `field` value is one of the identities `in` resolves to; when that value is a list, the element is kept if any entry is one of them. Source order is kept, and nothing is added implicitly: a policy that wants the acting actor's own rows names `actor.ids`. `in` is one entry or a list of entries, and their results are unioned; a selector that resolves to nothing gives the empty view, not an error. A string selector is `actor.ids`, `state.<declared field>...` or `protocol.phase`, and a name the package does not declare is refused at compile (`CONTEXT_SCOPE_INVALID`); every other `protocol.*` path is refused with the same code. `protocol.phase` resolves to the acting invocation's phase — the same value an availability gate reads as `protocol.phase` — and a record is kept when its scoped field equals that phase, so `scope: {timeline: {field: day, in: protocol.phase}}` hands over only the record for the current day. `${actor}` binds each acting actor in turn and the results are unioned, so `state.follows.${actor}` reads a relation keyed by actor id; an actor id that is a digit may not index a list by position through `${actor}` — that is refused, pointing at the `actor_record` entry — and the entry is the way to reach a list of records. It is written `{actor_record: state.<path>, list: <field>, id_field: <field>}`, where `id_field` defaults to `id`; each acting actor's own record is the one whose `id_field` equals the actor id, compared as strings, and the identities in that record's `list` are unioned over the acting actors. The follow feed is `scope: {posts: {field: author, in: [{actor_record: state.users, list: follows}]}}`, over a `users` state of `{id, follows}` records. The population is a list or tuple of mappings; absent or `None` gives nothing; every record carries a string or integer id, and ids equal as strings are refused; only a matched record's list is read, an absent or `None` list gives nothing, and a list that is not a list, or an entry that is not a scalar, is refused. At run time only the acting actors' lists are read and checked. At compile a declared inline `initial` is checked for every record — the compiler cannot know which records will act — with `CONTEXT_SCOPE_INVALID`, `CONTEXT_SCOPE_FIELD_UNKNOWN` or `CONTEXT_SCOPE_LIST_UNKNOWN`, and a non-empty population in which no record carries the named list is refused with `CONTEXT_SCOPE_LIST_UNKNOWN`; a population a process or a file supplies is checked when context is assembled, and an `actor_record` naming an undeclared state is `CONTEXT_SCOPE_STATE_UNKNOWN`. A state seeded by `initialization.mode: empirical` with a `state_field` holds the `{origin, data_source, rows}` envelope, so an `actor_record` entry names `state.<field>.rows`. A seeded state used as an actor source must have a kebab-case `state_field` (`creator-pool`, not `creator_pool`), because the source's first segment is held to the state-id pattern (`ACTOR_SOURCE_NOT_STATE_ID`). An `actor_record` entry naming the envelope itself (`state.<field>`) or a branch whose next segment is not `rows` (`state.<field>.users`) is refused at compile with `CONTEXT_SCOPE_INVALID`. That check looks only at the segment after the seeded state: a deeper path under `rows` is not refused at compile, and the check does not apply to string selectors.
- **Terminal round.** A process with `terminal_skip: true` does not run in the final round (`time_model.end`), which leaves that round for settlement-type processes. The default is `false`.
- **Measurement isolation.** A process that scores or labels generated content declares `measurement: true`. Its outputs never reach behaviour unless the design declares a `measurement_use` (a `source`, a `when` predicate over `condition` and `protocol.phase`, and a `rationale`) — for example a detector score that sets revenue only under a sanction condition. `tools/check_measurement_isolation.py` checks a source package.
- **Immutability and provenance.** Builds, events, artifacts and state snapshots are content-hashed. Replays (`full` / `artifact` / `partial` / `branch`) reconstruct traces from the same records. Run bundles carry the run manifest, events, artifacts, state history, the package closure and integrity digests, and import into any workspace; `reproducibility` mode also carries the executable build. Carried study code is restored on import, loaded by a replay in a fresh workspace, and carried again by a re-export. Code that cannot be carried is named missing and why.
- **Storage.** Events, states and artifacts are recorded in the workspace's SQLite database, addressed by content digest. A payload under 64 KiB (`_INLINE_OBJECT_LIMIT` in `genesis.persistence`) is kept in the database itself, written in the same transaction as the row that names it, so a commit costs no per-object file or directory sync for it; a payload at or above that stays a file under `.genesis/objects/`, which the durable mode syncs before that commit. On Linux the file is fsynced, renamed into place, and its directory fsynced before the commit that names it. On macOS `os.fsync` does not make the drive flush its own cache (that takes `fcntl(F_FULLFSYNC)`), so a power loss can still lose recently written data — object files and SQLite's own writes alike, SQLite syncing under its default `fullfsync=OFF`. On native Windows the directory is not opened or synced, where opening one is refused; the file is flushed by `os.fsync` and the rename's durability rests on the file system's metadata journal (NTFS). Object files written by an earlier GENESIS version are not converted into the database: they keep being read from their files. A workspace opened by this version is at schema 12, which an older GENESIS build cannot open.
- **Durability mode.** A workspace runs in one of two durability modes, chosen in `.genesis/settings.json` in the workspace. To opt into the fast mode, make that file exactly:

  ```json
  {"durability": "fast"}
  ```

  The default is durable: no settings file, or a file with no `"durability"` key, is the durable mode, and `{"durability": "durable"}` says so explicitly. The durable mode keeps every committed row and object across a process crash, an operating-system crash and a power loss, within the platform limits the Storage bullet above states (on macOS `os.fsync` does not flush the drive's cache, which takes `fcntl(F_FULLFSYNC)`, so a power loss can still lose recently written data; on native Windows the directory is not synced); it syncs each file-backed object file before the commit that names it — an inline payload under 64 KiB is covered by that SQLite transaction instead — and runs SQLite at `synchronous=FULL`. The fast mode keeps every committed row and object across a process crash, but not across an operating-system crash or a power loss, after which committed runs may be lost or the database corrupted; it skips the object file syncs and the directory open, and runs SQLite at `synchronous=OFF`. Switching a workspace back to durable does not make writes made in fast mode durable: only writes made after the switch carry the durable guarantee. The mode is read each time a GENESIS process opens the workspace; every process, including a study's process-pool workers, reads it then, so change the setting only while no GENESIS process (a `genesis serve`, a CLI command or a running study) has the workspace open; a process already open keeps the mode it opened with until it is restarted. Any other `"durability"` value, malformed JSON, a file that is not a JSON object, or a file that cannot be read is refused with `DURABILITY_MODE_INVALID`, and the workspace is not opened. `genesis doctor [workspace]` reports the mode as `"durability"` in its output, `"durable"` or `"fast"`. The Run tab of `/ui` shows the mode the serving process opened with, and says how to change it and what fast mode risks; `GET /system/durability` returns that same value to the page.
- **Trace selection for evidence.** Declare the traces a study reports in `outcomes.yaml` before running, and render them with `GET /runs/{id}/natural-trace?trace=<id>`. Browsing by actor (`?actor=&phase=`) is for inspection, not evidence.

## 7. Analysis tables and outcomes

Analysis is data-first: GENESIS supplies the tables, the researcher computes the statistics.

- **Datasets** in `outcomes.yaml` define flat tables — one row per article, detection, response, and so on — from `artifacts` (by `artifact_type`), `events` (a `path` to a list on each event) or `state` (`final` or `each_completed_round` snapshots). `explode: <path>` gives one row per element of a list or entry of a mapping (a feed's items, a settlement keyed by id); `fields` derive columns with `copy`, `literal`, `arithmetic`, `comparison` or `conditional`; `where` filters rows.
- **Every row carries its cell**: `run_id`, `experiment_id`, `condition_id`, `replication`, and a `factor_<id>` column per factor, written by the engine.
- **Exports.** A run bundle contains `datasets/<id>.csv`, `datasets/<id>.parquet` and `datasets/dictionary.json`. `genesis export --run-id <id> --output <dir>` writes one run's bundle, and `genesis export --experiment <id> --output <dir>` (`export_experiment`; API `POST /experiments/{id}/export`) stacks every cell into one table per dataset with `experiment.json`, which lists each run and whether it completed. Export is refused when neither `--run-id` nor `--experiment` is given. `genesis import-run <workspace> --bundle <dir>` imports a run bundle copied inside the workspace (`import_run`; API `POST /runs/import`); an imported run keeps the bundle's replay lineage under `manifest.origin.replay_lineage` without becoming a local replay child, and a re-export writes it back into `replay_lineage.json`. A full, partial or branch replay of an imported replay child runs from the imported records when they reach every recorded success, and is otherwise refused with `REPLAY_ANCESTOR_MISSING` naming the ancestor before any run is made; the recovery is to replay the source in the workspace that holds it or import its reproducibility bundle and replay it. `genesis backup <workspace> --output <file>` backs up the whole local database and the object files it references, and `genesis integrity-check <build-dir>` verifies a compiled build directory. A relative `--output` of `genesis export` and `genesis backup` is relative to the workspace.
- **Import.** `genesis import <workspace> -o <dir> [--run-id <id>] [--into-existing] [--expected-version <n>]` imports a package directory as a new specification, or with `--into-existing` re-imports it as that specification's next draft version, replacing its content while leaving earlier snapshots untouched. `--expected-version <n>` refuses the re-import unless the specification is at version `n`. A relative `-o <dir>` is relative to the workspace. The API is `POST /imports` with `into_existing` and `expected_version`.
- **Revised analyses.** What a study measures may change after its runs; what it ran may not. `export_experiment(..., analysis_build="builds/<newer>")` applies a newer build's datasets and outcomes, and is refused unless every file that determined execution is byte-identical.
- **Outcomes** are simple summaries over a dataset or a built-in source: `count`, `sum`, `mean` (a mean of a true/false column is a proportion), `distribution` or `trajectory`, with `grouping`, equality `filters`, `missingness: {policy: exclude|zero}` and `window: {time_field, start, end}`. Differences between cells, difference-in-differences and similar estimates are computed from the exported tables.

## 8. Useful endpoints

| Purpose | Endpoint |
|---|---|
| List runs / studies / builds / experiments | `GET /runs` · `GET /studies` · `GET /builds` · `GET /experiments` |
| Read one run | `GET /runs/{id}` · `genesis status --run-id <id>` (the response carries `estimated_cost_summary` with `total`, `priced_results`, `unpriced_results`, `discarded_priced`, `discarded_unpriced`, `discarded_unknown` and `incomplete`) |
| Model profiles | `GET/POST /llm/profiles` · `POST /llm/profiles/{id}/test` |
| Import a package | `POST /imports` (`source`, optional `specification_id`, `into_existing`, `expected_version`) |
| Plan or realise a protocol | `POST /runs/{id}/protocol` (`replications`, `only_conditions`, `initializations`, `max_events`, `plan`, `parallel`, `max_workers`, `max_concurrency`) |
| Execute, pause, resume, cancel a run | `POST /runs/{id}/execute` · `POST /runs/{id}/pause` · `POST /runs/{id}/resume` (executes) · `POST /runs/{id}/cancel` |
| Trace events | `GET /runs/{id}/events` |
| Declared / per-actor trace | `GET /runs/{id}/natural-trace[?trace=&actor=&phase=]` |
| Outcomes | `GET /runs/{id}/outcomes` |
| Analysis tables | `GET /runs/{id}/datasets` · `GET /runs/{id}/datasets/{name}?offset=&limit=` |
| Export a run / an experiment | `POST /exports` · `POST /experiments/{id}/export` |
| Import a run bundle | `genesis import-run <workspace> --bundle <dir>` · `POST /runs/import` |
| Compiled process graph / read a build back | `GET /builds/{ref}/processes` · `POST /builds/{ref}/readback` |
| Durability mode the serving process uses | `GET /system/durability` |
| Replays | `POST /runs/{id}/replays` (`full` / `artifact` / `partial` / `branch`) |
| Conformance check of a completed run | `genesis conformance-check <workspace> --run-id <id>` (no API route); it makes a full replay child, prints one JSON report and exits 0 only when `status` is `conforms`, 1 otherwise |
| Elicitation sessions | `POST /elicitation/sessions` (`specification_id`, `model_profile_id`, `workflow_id`, `researcher_id`, `mode`, `agent_id`) · `POST /elicitation/sessions/{session_id}/statements` (`statement`, `recorded_by`, `question`) |
| Elicitation proposals and mode | `POST /elicitation/sessions/{session_id}/proposals` (`proposal`, `proposed_by`) · `POST /elicitation/sessions/{session_id}/mode` (`mode`, `requested_by`, `agent_id`) |
| Approve an elicitation stage | `POST /elicitation/sessions/{session_id}/approve` (`approved_by`, `acknowledged_findings`) |

---

# Part 2 — Instructions for a human researcher

This part walks through the browser workflow at `/ui`. Every state-changing step is approval-gated: a draft cannot be compiled until it is approved.

## 1. Models

Open `/ui` → **Models**. Enter a profile ID, the OpenAI-compatible base URL, the model name, and the name of an environment variable that holds the API key (for example `OPENAI_API_KEY`). The key is supplied in one of two ways: by that environment variable, which GENESIS reads at request time and does not store, or pasted into the optional API-key field, which keeps it in this workspace's local profile store and never returns it from a read endpoint. Set the variable before starting the server:

```bash
export OPENAI_API_KEY="your-key"
genesis serve --workspace ./genesis-workspace
```

The optional **Max concurrency** (1–64) and **Max retries** (0–10) fields say how a run talks to the provider: how many model calls this profile may run at once, and how many times a provider error is retried after the first request before the run pauses. Leaving either field empty saves `null` and resets it to its default (1 and 3). **Save model profile** writes the profile; **Load saved profile** reads the profile named in Profile ID back into the form, leaving the pasted-key field empty, so a saved profile can be changed without retyping it. A save that follows a load updates that version and asks no overwrite question. Then **Check key** and **Test connection**. Deterministic-only studies can skip this step.

## 2. Specification — guided three-layer elicitation

Open `/ui` → **Specification** and **Start guided specification**. Authoring is conversational and stage by stage; the stages, questions, templates and invalidation rules live under `workflows/three-layer-study/` and can be changed without code. The shipped package is `three-layer-study` 2.0; version 1.0 is kept complete under `workflows/three-layer-study/versions/1.0/`, so a session that recorded 1.0 is served exactly as before. In 2.0, study foundation drafts the treatment factors under `/protocol/factors` — each with a kebab-case id and its levels, where each level is a plain string, number or boolean, never a record, and the id every later stage reads as `condition.factors.<id>` — the domain stage is shown them and gates the treatment on an approved one, and experiment design builds on them without declaring, renaming or removing one. At experiment design the intent check is told that declared factors with an empty `conditions` list are fully crossed, so the request tells the reader not to report an empty list beside factors as missing, while a stated cell the crossing does not give is still reported as contradicted. A factor the researcher named is kept when an error names it: study foundation and experiment design are told never to remove or rename it to clear an error, and the error is cleared instead by wiring a site that reads the factor, reopening the stage that owns that site. The theory stage is shown the dependencies openness declares and the mechanism ids the domain declares, read as compile reads them, and is told not to restate a listed edge as a theory precedence or bind a process as a mechanism. The openness stage refuses a state-effect field or an actor source that is not a kebab-case state id, so every state name it accepts has the form the domain can declare, and the domain stage asks for a state for every state the approved openness names, under the same id. Its drafting text states that every `artifact_type` is a kebab-case id. A session keeps the workflow version it recorded when it started, so a package changed mid-session does not re-route the conversation in progress: every action on an existing session is served that version's stage text, questions, templates and response schemas, never the package the root now points at. To change the stage order without touching a session begun under the old one, keep the old package complete under `versions/<version>/` inside the workflow package — its own `workflow.yaml`, `stages/`, `templates/`, `instructions.md` and `schemas/` (both `assistant-evaluation.schema.json` and `specification-patch.schema.json` are required) — and raise the top-level package to the new version; new sessions get the top-level package, and the listing endpoints show only its latest version. The portal's stage rail and stage titles show a session the stages of the version it recorded, and `GET /elicitation/workflows/{id}?version=<v>` serves a held version, refusing one not held with `WORKFLOW_VERSION_UNKNOWN`; without `version` the single-workflow endpoint serves the latest, and the listing shows the latest only. A session whose recorded version is no longer held is refused with `WORKFLOW_VERSION_UNKNOWN` by every action except cancel, which still works so the researcher can discard it.

At the openness, domain and experiment-design stages the assistant asks how the study is wired: what each process reads and writes — state seen through its `context_policy`, or an artifact another declared process produces — how each state a process reads is seeded, and where each treatment is read, naming the approved site that reads each factor and the factor id that site uses. The drafting model receives the same questions with the stage's draft request. The experiment-design draft also offers the session's own model profile — its id as `endpoint_ref`, its provider and its model — as the default `/models` binding unless the researcher names another model or profile, and never its endpoint or credential.

1. **Answer the question.** The assistant asks one question at a time, with three editable suggestions; select, edit or ignore them — a free-form answer is first-class evidence.
2. **Generate stage draft** and **Review generated changes**: YAML diff, full files, evidence, validation.
   The **Intent** check reads the draft against what you said and lists anything that differs. It reads each recorded assumption against the draft and reports as a contradiction one that states something the draft does not do, including a false claim that something cannot be expressed. It also goes through each thing you said for the stage: a field, grouping or condition you stated that the draft leaves out is reported as a contradiction to acknowledge. It is advisory: acknowledge a finding or revise the stage. For a stage that declares models, the check is told the session's own model profile, so a binding to it is not reported as unsupported while a model or profile you named otherwise still is. A stage may ask the check for a comparison of its own: the domain stage asks it to compare the updates you stated with those the draft declares, so a stated update with no matching entry is reported as a contradiction to acknowledge.
3. **Approve this stage.** Approval writes a new immutable package version; **Request revision** returns to clarification.
   At the openness stage, approval also refuses any process whose executor needs study code, because the guided path cannot build it: a `deterministic` executor marked `supplied_at_run_time: true` (the run would have to supply the callable), an unmarked `deterministic` executor that declares outputs or state effects (an inert executor, which produces nothing), a `computational` executor (its `parameters.entry_point` is study code) and a `stochastic` executor (its `parameters.function` is study code). The preview and the refusal name each such process and say the guided path cannot build it without study code; build such a study through the agent path (Part 1), where the study code is written and bound. The refusal also names each factor stated at study foundation (`/protocol/factors`) whose only readers in the draft are refused processes, and says the design cannot be run on the guided path without it; a code-bound executor names the factors its rule reads in `parameters.reads_condition`, so the check has a read to see. Executors the package builds itself — `generative`, `rule`, `state-transition`, `operations`, `recorded_artifact`, `extension`, and a `deterministic` process that declares no work — are not refused. The openness stage text offers the `rule`, `state-transition` and `operations` executors for fixed rules the package can build itself, and says that sampling per pair and what the operations cannot express need code instead. A rule the researcher leaves out of the package is recorded as an assumption that it is not built: no process performs it, and the study runs without it. For an operations process, an error caused only by a missing state or visibility declaration is deferred to the domain stage and refused there. The 2.0 openness stage text also states that an operation's `writes` is a list whose entries are `{output: <artifact_type>}` or `{state, op, key}`, that a mixed rule may be split into an `operations` process and a remainder that needs code, and that a code-needing process is not marked `supplied_at_run_time`.
   If no draft is pending, for example because the draft call failed, **Edit draft YAML** still opens on the accepted package's owned sections. Edit one section, review the preview and its evidence, and approve it as you would a generated draft. With a draft pending, an edit is evidence for the section it changes; the draft's evidence and assumptions for the draft's other operations are kept as they were. On the agent path, the openness preview refuses a bound declaration that states no `evidence_refs` as `DECLARATION_UNSTATED`, so openness cannot be approved until the agent states them. Its domain preview refuses a declared read the binding process's context policy does not admit as `DECLARATION_READ_UNDECLARED`, which the domain proposal fixes by allowing the read; the final stage and `compile_study` still refuse both faults. The openness preview refuses a malformed declaration as `DECLARATION_INVALID`. The domain preview refuses a declared parameter that no context item, input or package name matches, or that the binding process's context policy does not allow, as `DECLARATION_PARAMETER_UNDECLARED`. The final stage and `compile_study` still refuse both.
4. **Reopening an upstream stage** keeps its accepted sections as the pending draft, so a change is one edit, a preview and an approval, and marks the stages that depend on it for review. A dependent stage's pending draft is kept too: when the session reaches that stage again it is awaiting approval with that draft, marked for review, and its preview checks it against the revised upstream. A marked stage can be edited and previewed from its accepted sections and approved without a new message; previewing those unchanged sections runs no intent check, while an edit's preview runs one as a draft's does. A marked stage approved with no edit is judged by the same checks its preview shows, so an error that belongs to a later stage is deferred and does not block it; when the approval is refused, the message names the error, the stage that owns it, and whether to edit this stage or reopen an earlier one. A stage that was never approved is approved through an edit or a draft, not from its accepted sections alone. Re-approve the marked stages to continue.
5. After the final stage the package is approved and versioned, ready to compile.

Unfinished sessions live in memory only: a restart discards them, while every accepted version survives. Alternatively, write the seven YAML files yourself and use **Import package**; **Inspect package** and **Show checklist** report what is missing.

The assistant asks for its reply format whenever the provider reports structured output and the profile sets no `response_format`. The evaluation call asks for its reply model's schema, sending the `AssistantEvaluation` JSON schema as `response_format` `json_schema`; the schema constrains values such as a checklist `proposed_status` to their allowed set. The draft call sends `{"type": "json_object"}` instead of the `SpecificationPatch` schema, because a patch's operation values are free-form: a provider that fits them to the enclosing patch schema can mangle nested content, so the schema is given in the draft prompt and the reply is validated against it after. A provider that refuses the evaluation call's schema with HTTP 400 is retried once with `{"type": "json_object"}`, and the attempt's entry in `last_assistant_attempts` records `degraded_parameters`; a 400 to the draft call's `json_object` has no other format to fall back to, so the draft fails as `ASSISTANT_UNAVAILABLE` and the attempt records no degradation. An explicit `response_format` in the profile's parameters wins on both calls and is sent unchanged.

## 3. Run

Open `/ui` → **Run**:

1. **Compile approved draft.** Compilation is deterministic, makes no provider calls, and produces an immutable build (`builds/<study>/`) with validation and integrity manifests — or the refusals described in Part 1, section 3.
2. **Read this build back** (optional): a model restates the compiled study in plain language, blind to your stated intent, so you can check it says what you meant.
3. **Plan — costs nothing** shows how many runs and events a choice of replications, conditions, worlds, event cap, parallelism and model-call concurrency implies. **Execute protocol** then runs exactly the planned settings, so changing any of them requires a new plan. **Run cells in parallel** dispatches the cells together; **Workers** (default 4, sent only when parallel is ticked; empty leaves the server's default) sets how many run at once. A model-call **concurrency override** caps how many calls are in flight: one number for every profile, or comma-separated `profile=N` entries. Leave the override empty for each profile's own limit; the server checks the range and the profile ids.
4. Every run freezes a manifest: build and compiler hashes, model and prompt versions, condition, random streams and seeds, the seed scheme its draws use (recorded as `seed_scheme`: `per-round-attempt` or the older `per-actor`), data provenance, and the event cap. A run recorded before the scheme was kept is read by its manifest's date: one first executed before 2026-11-21T13:07:22Z resumes and replays with the seeds it drew then. A `generated_at` that carries no timezone is read as UTC.
5. **Run control** — pick a running, paused or created run to **Pause**, **Resume** or **Cancel** it. The panel also shows the run's estimated cost from `GET /runs/{id}`'s `estimated_cost_summary`: the `total` and its priced, unpriced and unknown counts, including the discarded calls. When the summary's `incomplete` is true, a warning beside the total says the total is incomplete and how many results and discarded calls are unpriced or of unknown cost. Failed runs are listed too: each shows why it failed (`failed_by`'s kind, process, actors, phase and error, or a statement that GENESIS did not record the reason) with its controls disabled. A created run is labelled by what the protocol did with it: `(protocol template; not dispatched by the protocol)` for a protocol's template, `(protocol cell; not started)` for a cell it did not start, and `(created; not started)` for any other created run; running, paused and failed runs keep their status. Selecting a created cell shows a note naming the template run whose protocol created it: run that protocol again with the same settings to dispatch the cell. A model-call concurrency override beside **Resume** takes the same `N` or `profile=N, …` forms, so a run paused by a rate limit can resume at a lower limit; an empty field keeps the run's own limits. A run that paused itself because its model provider could not serve it (out of credit, a rejected key, an outage) shows the reason here; so does one whose model process exhausted its attempts on invalid output (`paused_by.kind` `output_invalid`), with the process, actors and phase it was working on. The pause reason is written with the paused status in one write. A pause that could not be written fails the run with a `failed_by` whose error begins `RUN_PAUSE_NOT_RECORDED:` and names the pause, shown here as why it failed; if even that failure could not be written, the run is left as an interrupted run, which **Resume** continues. Fix it, then resume.
6. **Workspace durability** shows the mode this serving process writes under, read from `GET /system/durability`: `durable` or `fast`. The mode is set in `.genesis/settings.json` in the workspace, where `{"durability": "fast"}` selects fast mode. Change it only while no GENESIS process has the workspace open, then restart; in fast mode an operating-system crash or a power loss may lose committed runs or corrupt the database.

## 4. Outputs

Open `/ui` → **Outputs** and choose a run under **Explore run** (completed runs are preferred; imported bundles appear too):

- **Dashboard**, **Evaluate outcomes**, **Show run trace**, **Trace explorer**, **Process map**.
- **Declared traces** / **Declared trace** — the traces the study declared, rendered deterministically (evidence-grade). **Trace by actor…** follows any actor's chain for inspection.
- **Analysis tables** — **List datasets for run**, then page through any dataset. An optional analysis build applies a newer outcome plan to the same runs.
- **Export an experiment** — stacks every cell of an experiment into one CSV/Parquet table per dataset.
- **Export evidence bundle** and **Import run bundle…** — the full, integrity-checked evidence for one run.

Replays of recorded runs are available through `POST /runs/{id}/replays` and the Run tab's replay controls.

## 5. Package layout (for maintainers)

- `genesis.specification` — canonical Pydantic models and validation contracts.
- `genesis.compiler` — package loading, cross-layer validation, deterministic builds, integrity manifests.
- `genesis.theory_execution` — executable bindings of theory relations and feedback.
- `genesis.runtime` — invocation/result contracts, context views, state and artifact stores, scheduler, executors, run controller.
- `genesis.information_timing` / `genesis.measurement` — simultaneous-batch timing and measurement isolation.
- `genesis.providers` — provider adapters, model blinding, deterministic and recorded providers.
- `genesis.persistence` / `genesis.state_encoding` — SQLite WAL coordinator, content-addressed objects, compact state history.
- `genesis.service` / `genesis.app` / `genesis.cli` — the application service, HTTP API and command line.
- `genesis.elicitation` / `genesis.assistant` / `genesis.checklists` / `genesis.readback` / `genesis.intent_check` — guided authoring and its checks.
- `genesis.outcome_plan` / `genesis.analysis` — datasets, outcome evaluation and table export.
- `genesis.evidence` / `genesis.execution_manifest` / `genesis.provenance` / `genesis.replay` / `genesis.tracing` — bundles, manifests, lineage, replay and traces.
- `genesis.extensions` — explicitly enabled workspace extensions.

## 6. Development

```bash
ruff check src tests tools
ruff format --check src tests tools
mypy src
python -m pytest -q
python tools/smoke_check.py    # the CLI end to end: init, validate, compile, run, outcomes
```

CI runs the lint, format and type checks, the test suite and `tools/smoke_check.py` on a clean checkout. `tools/check_measurement_isolation.py` validates study assets and `tools/check_traceability.py` validates the requirements-traceability map for development; the map that check reads is not part of this repository, and neither check is a gate in CI.

External commands are disabled. Network model providers require an explicitly configured OpenAI-compatible profile and researcher-supplied credentials. Workspace extensions must be explicitly enabled and are trusted code.
