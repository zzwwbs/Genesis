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

A study is 7 YAML files plus optional `prompts/`, `schemas/` and `data/` directories:

- `study.yaml` — identity and summary
- `theory.yaml` — constructs, theory functions, relations (with executable precedence and lag bindings), feedback
- `openness.yaml` — processes: model-backed (`generative`, `semantic-evaluator`) or closed (`computational`, `deterministic`, `stochastic`, `rule`, `state-transition`, `recorded_artifact`, `extension`), each with a context policy
- `domain.yaml` — states, actors, artifacts, visibility policies (what each process may see, and scopes that keep only an actor's own records or feed — see **Visibility scope** in section 6), initialisation
- `protocol.yaml` — time model, factors or conditions, random streams, matching
- `outcomes.yaml` — datasets (analysis tables), simple outcome summaries, declared traces
- `models.yaml` — the model profiles generative processes use

The package fixes **what the study is**. How much of it to realise — replications, which conditions, which data worlds, an event cap — is chosen per run (section 4), so the build hash identifies one study rather than one sample size. The guided workflow's grammar, with worked templates, lives under `workflows/three-layer-study/`.

## 3. The compiler refuses what would silently do nothing

A declaration that compiles but is never read looks like a working design. The compiler refuses, with a named error, among others:

- a condition gate, availability rule or visibility `allow` entry that resolves to nothing (for example an artifact name where a state is expected — artifacts reach a model under `inputs`);
- a declared factor that no predicate, trigger, availability rule, context `allow` entry or executor parameter reads (`FACTOR_UNREAD`), because every cell would run the same study; a factor read only in study code is named in the executor's parameters, for example `reads_condition: [condition.factors.<factor>]`;
- a model prompt with no `{context}` placeholder, so the model would answer blind;
- a trigger or dependency key the scheduler never reads, a non-integer round, an immediate cycle (including one formed only when theory edges merge with declared ones);
- a `termination` other than `{type: end_time, at: <time_model.end>}`, and an unknown `trace_policy.retention` value;
- an outcome whose source, aggregation, missingness, window or join the evaluator would ignore or cannot compute;
- an empirical `data_source` outside the package, and output actor/phase fields a schema cannot hold.

A stored specification keeps `protocol.phases`, `model_freezing`, a theory delay's `rounds` and unknown `matching` keys across edits so that nothing is erased unseen; `genesis drop-unread <workspace> --specification <id> [--version <n>]` saves a new draft without them and prints what it removed.

It warns about softer risks, such as a condition trigger listing several rounds without `repeat: true` (it fires once). A declared state that no process effect writes is reported too: one with an `initial:` value is reported as fixed at that value for the whole run, which is right for fixed data and wrong if a process was meant to write it; one without an `initial:` value is reported as never seeded.

## 4. Headless run

```python
from genesis.service import GenesisService

svc = GenesisService("./genesis-workspace")
draft = svc.create_specification({...})       # or svc.import_package("imports/<dir>")
# An edited package becomes the existing specification's next draft version:
draft = svc.import_package("imports/<dir>", specification_id="<id>", into_existing=True)
svc.approve_specification("<id>", draft["version"], "agent")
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

`worker_kind="process"` starts child processes, so a script whose top-level code calls `execute_protocol` needs an `if __name__ == '__main__':` guard; without it the protocol fails with `PROCESS_POOL_FAILED` instead of a bare forkserver error. For a single run without a protocol, `svc.execute_run("<run-id>")` executes it (deterministic-only studies can pass `executor_overrides`). `max_events` is a spend guard: a run stopped by it is stored with `status: completed`, the same status a finished run has, but its execution record carries `stopped_by: max_events`, which is what marks it as truncated, and `export_experiment`'s `experiment.json` lists it with `complete: false` and `stopped_by: ["max_events"]`. A protocol leaves a cell the cap stopped out of `aggregates` and lists it under `capped_runs`, so a truncated cell is not averaged with the full ones; re-run it under a larger cap or a new experiment id.

**Interruptions.** Every completed call is committed before the next starts, so a run continues from its last committed event:

- **Pause** (`POST /runs/{id}/pause`, `genesis pause`) stops a run once the calls in flight finish; **resume** (`svc.resume_run`, `POST /runs/{id}/resume`, `genesis resume --run-id <id>`) continues it — also after GENESIS was restarted, or when the process running it stopped.
- **A refused command is one line, not a traceback.** When GENESIS refuses a command — a run whose lease another process holds, a resume of a cancelled run, a missing record — `genesis` prints the refusal's `CODE: message` on stderr and exits 1. A run whose process fails is reported as `RUN_FAILED` with the run id, process, phase and the reason its latest execution recorded under `failed_by`, and also exits 1. Any other error is a fault in GENESIS and still shows its traceback.
- **Provider problems pause instead of failing.** Rate limits, timeouts and server errors are retried with back-off first. If the provider still cannot serve a call — out of credit (HTTP 402), a rejected key (401/403, or HTTP 400 with `API_KEY_INVALID`), rate limiting or an outage that outlasts the retries — the run pauses, the call is not counted as a failure, and the run's latest execution records why (`paused_by`); when every attempt timed out, that record says so, with the configured timeout in seconds and the retry count. Fix the cause, then resume. A protocol reports such cells under `paused_runs`. A model process that spends its last attempt on output that breaks its schema, or on a reply that cannot be read, pauses the same way with `paused_by.kind` `output_invalid`; resuming retries that invocation with fresh attempts numbered after the failed ones. Errors in the study itself (an invalid request, a bug in study code) still fail the run, and the run's latest execution records `failed_by`, with kind `process_failed` (naming the process, actors, phase, invocation, attempt and event) or `run_error` (a failure not tied to one attempt). A protocol cell the engine refuses before it starts is marked failed with `failed_by` of kind `refused` and the refusal as its error, while a cell refused because another execution holds it (`RUN_ALREADY_EXECUTING`) or the machine is out of disk (`OPERATIONS_BLOCKED`) is left exactly as it was.
- **One process per run.** Executing a run takes a lease in the workspace database, renewed while it runs. Another process asking to execute the same run is refused; a lease whose holder crashed expires after two minutes and can then be taken over.
- `retry_policy` is `{max_attempts, failure_policy: fail_run|use_declared_fallback|skip_with_event, fallback_outputs}`; any other key is refused at compile.

## 5. Implementing processes

- **Computational** processes declare `executor.parameters.entry_point = "module:function"`. The function receives a `ProcessInvocation` with `actor_ids`, `phase`, `condition`, a read-only `context` scoped by the process's context policy (collections are frozen — test with `collections.abc.Mapping`, never `isinstance(dict)`), and `inputs` (resolved artifact instances, keyed by instance id, value under `value`). Return a `ProcessResult` with `outputs` and declared `state_effects`. Reference implementations live in `tests/executor_functions.py`.
- **Generative** processes declare `prompt_ref` (a plain-text `prompts/<id>.txt` template; context reaches the model only through `{context}` or `{context.<path>}`, with `{phase}` and `{actor_ids}` also filled), an `outputs` artifact with a JSON Schema (Draft 2020-12), and `openness_rationale` / `closure_rationale`. The model must return schema-valid JSON. Condition labels and engine provenance are removed from what the model sees.
- **Engine-filled fields.** An output may declare `actor_fields: [<field>]` and `phase_fields: [<field>]`; the engine writes the acting actor's id and the round there, over whatever the model returned. Use them for any field a later step joins on — a model asked to repeat an id back gets it wrong.

## 6. Key concepts for agents

- **Timing.** `dependencies: {after: [<process>]}` orders processes **within a round**. A lag is declared explicitly: `delay: {rounds: 1}` for every edge, or `delay: {per_dependency: {<process>: 1}}`; a theory precedence relation can carry `lag_rounds`. A `trigger` is `{phase: N, repeat: true}`, `{type: condition, predicate: {...}, repeat: true}` or `{type: event, event: <id>}`.
- **Condition gates** read factor levels at `condition.factors.<factor_id>` and the round at `protocol.phase`.
- **Visibility scope.** A visibility policy's `scope` maps a path in the policy's `allow` to `{field, in}` — no other key is accepted (`CONTEXT_SCOPE_INVALID`) — and keeps the elements of that collection whose `field` value is one of the identities `in` resolves to; when that value is a list, the element is kept if any entry is one of them. Source order is kept, and nothing is added implicitly: a policy that wants the acting actor's own rows names `actor.ids`. `in` is one entry or a list of entries, and their results are unioned; a selector that resolves to nothing gives the empty view, not an error. A string selector is `actor.ids` or `state.<declared field>...`, and a name the package does not declare is refused at compile (`CONTEXT_SCOPE_INVALID`). `${actor}` binds each acting actor in turn and the results are unioned, so `state.follows.${actor}` reads a relation keyed by actor id; an actor id that is a digit may not index a list by position through `${actor}` — that is refused, pointing at the `actor_record` entry — and the entry is the way to reach a list of records. It is written `{actor_record: state.<path>, list: <field>, id_field: <field>}`, where `id_field` defaults to `id`; each acting actor's own record is the one whose `id_field` equals the actor id, compared as strings, and the identities in that record's `list` are unioned over the acting actors. The follow feed is `scope: {posts: {field: author, in: [{actor_record: state.users, list: follows}]}}`, over a `users` state of `{id, follows}` records. The population is a list or tuple of mappings; absent or `None` gives nothing; every record carries a string or integer id, and ids equal as strings are refused; only a matched record's list is read, an absent or `None` list gives nothing, and a list that is not a list, or an entry that is not a scalar, is refused. At run time only the acting actors' lists are read and checked. At compile a declared inline `initial` is checked for every record — the compiler cannot know which records will act — with `CONTEXT_SCOPE_INVALID`, `CONTEXT_SCOPE_FIELD_UNKNOWN` or `CONTEXT_SCOPE_LIST_UNKNOWN`, and a non-empty population in which no record carries the named list is refused with `CONTEXT_SCOPE_LIST_UNKNOWN`; a population a process or a file supplies is checked when context is assembled, and an `actor_record` naming an undeclared state is `CONTEXT_SCOPE_STATE_UNKNOWN`. A state seeded by `initialization.mode: empirical` with a `state_field` holds the `{origin, data_source, rows}` envelope, so an `actor_record` entry names `state.<field>.rows`; an entry naming the envelope itself (`state.<field>`) or a branch whose next segment is not `rows` (`state.<field>.users`) is refused at compile with `CONTEXT_SCOPE_INVALID`. That check looks only at the segment after the seeded state: a deeper path under `rows` is not refused at compile, and the check does not apply to string selectors.
- **Terminal round.** A process with `terminal_skip: true` does not run in the final round (`time_model.end`), which leaves that round for settlement-type processes. The default is `false`.
- **Measurement isolation.** A process that scores or labels generated content declares `measurement: true`. Its outputs never reach behaviour unless the design declares a `measurement_use` (a `source`, a `when` predicate over `condition` and `protocol.phase`, and a `rationale`) — for example a detector score that sets revenue only under a sanction condition. `tools/check_measurement_isolation.py` checks a source package.
- **Immutability and provenance.** Builds, events, artifacts and state snapshots are content-hashed. Replays (`full` / `artifact` / `partial` / `branch`) reconstruct traces from the same records. Run bundles carry the run manifest, events, artifacts, state history, the package closure and integrity digests, and import into any workspace; `reproducibility` mode also carries the executable build.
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
- **Exports.** A run bundle contains `datasets/<id>.csv`, `datasets/<id>.parquet` and `datasets/dictionary.json`. `genesis export --run-id <id> --output <dir>` writes one run's bundle, and `genesis export --experiment <id> --output <dir>` (`export_experiment`; API `POST /experiments/{id}/export`) stacks every cell into one table per dataset with `experiment.json`, which lists each run and whether it completed. Export is refused when neither `--run-id` nor `--experiment` is given. `genesis import-run <workspace> --bundle <dir>` imports a run bundle copied inside the workspace (`import_run`; API `POST /runs/import`). `genesis backup <workspace> --output <file>` backs up the whole local database and the object files it references, and `genesis integrity-check <build-dir>` verifies a compiled build directory. A relative `--output` of `genesis export` and `genesis backup` is relative to the workspace.
- **Import.** `genesis import <workspace> -o <dir> [--run-id <id>] [--into-existing] [--expected-version <n>]` imports a package directory as a new specification, or with `--into-existing` re-imports it as that specification's next draft version, replacing its content while leaving earlier snapshots untouched. `--expected-version <n>` refuses the re-import unless the specification is at version `n`. A relative `-o <dir>` is relative to the workspace. The API is `POST /imports` with `into_existing` and `expected_version`.
- **Revised analyses.** What a study measures may change after its runs; what it ran may not. `export_experiment(..., analysis_build="builds/<newer>")` applies a newer build's datasets and outcomes, and is refused unless every file that determined execution is byte-identical.
- **Outcomes** are simple summaries over a dataset or a built-in source: `count`, `sum`, `mean` (a mean of a true/false column is a proportion), `distribution` or `trajectory`, with `grouping`, equality `filters`, `missingness: {policy: exclude|zero}` and `window: {time_field, start, end}`. Differences between cells, difference-in-differences and similar estimates are computed from the exported tables.

## 8. Useful endpoints

| Purpose | Endpoint |
|---|---|
| List runs / studies / builds / experiments | `GET /runs` · `GET /studies` · `GET /builds` · `GET /experiments` |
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
| Elicitation (scripted authoring) | `POST /elicitation/sessions` with `workflow_id: three-layer-study` |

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

Open `/ui` → **Specification** and **Start guided specification**. Authoring is conversational and stage by stage; the stages, questions, templates and invalidation rules live under `workflows/three-layer-study/` and can be changed without code.

At the openness, domain and experiment-design stages the assistant asks how the study is wired: what each process reads and writes — state seen through its `context_policy`, or an artifact another declared process produces — how each state a process reads is seeded, and where each treatment is read, naming the approved site that reads each factor and the factor id that site uses. The drafting model receives the same questions with the stage's draft request. The experiment-design draft also offers the session's own model profile — its id as `endpoint_ref`, its provider and its model — as the default `/models` binding unless the researcher names another model or profile, and never its endpoint or credential.

1. **Answer the question.** The assistant asks one question at a time, with three editable suggestions; select, edit or ignore them — a free-form answer is first-class evidence.
2. **Generate stage draft** and **Review generated changes**: YAML diff, full files, evidence, validation.
   The **Intent** check reads the draft against what you said and lists anything that differs. It is advisory: acknowledge a finding or revise the stage.
3. **Approve this stage.** Approval writes a new immutable package version; **Request revision** returns to clarification.
   If no draft is pending, for example because the draft call failed, **Edit draft YAML** still opens on the accepted package's owned sections. Edit one section, review the preview and its evidence, and approve it as you would a generated draft. With a draft pending, an edit is evidence for the section it changes; the draft's evidence and assumptions for the draft's other operations are kept as they were.
4. **Reopening an upstream stage** keeps its accepted sections as the pending draft, so a change is one edit, a preview and an approval, and marks the stages that depend on it for review. A marked stage can be edited and previewed from its accepted sections and approved without a new message; previewing those unchanged sections runs no intent check, while an edit's preview runs one as a draft's does. A stage that was never approved is approved through an edit or a draft, not from its accepted sections alone. Re-approve the marked stages to continue.
5. After the final stage the package is approved and versioned, ready to compile.

Unfinished sessions live in memory only: a restart discards them, while every accepted version survives. Alternatively, write the seven YAML files yourself and use **Import package**; **Inspect package** and **Show checklist** report what is missing.

The assistant asks for its reply format whenever the provider reports structured output and the profile sets no `response_format`. The evaluation call asks for its reply model's schema, sending the `AssistantEvaluation` JSON schema as `response_format` `json_schema`; the schema constrains values such as a checklist `proposed_status` to their allowed set. The draft call sends `{"type": "json_object"}` instead of the `SpecificationPatch` schema, because a patch's operation values are free-form: a provider that fits them to the enclosing patch schema can mangle nested content, so the schema is given in the draft prompt and the reply is validated against it after. A provider that refuses the evaluation call's schema with HTTP 400 is retried once with `{"type": "json_object"}`, and the attempt's entry in `last_assistant_attempts` records `degraded_parameters`; a 400 to the draft call's `json_object` has no other format to fall back to, so the draft fails as `ASSISTANT_UNAVAILABLE` and the attempt records no degradation. An explicit `response_format` in the profile's parameters wins on both calls and is sent unchanged.

## 3. Run

Open `/ui` → **Run**:

1. **Compile approved draft.** Compilation is deterministic, makes no provider calls, and produces an immutable build (`builds/<study>/`) with validation and integrity manifests — or the refusals described in Part 1, section 3.
2. **Read this build back** (optional): a model restates the compiled study in plain language, blind to your stated intent, so you can check it says what you meant.
3. **Plan — costs nothing** shows how many runs and events a choice of replications, conditions, worlds, event cap, parallelism and model-call concurrency implies. **Execute protocol** then runs exactly the planned settings, so changing any of them requires a new plan. **Run cells in parallel** dispatches the cells together; **Workers** (default 4, sent only when parallel is ticked; empty leaves the server's default) sets how many run at once. A model-call **concurrency override** caps how many calls are in flight: one number for every profile, or comma-separated `profile=N` entries. Leave the override empty for each profile's own limit; the server checks the range and the profile ids.
4. Every run freezes a manifest: build and compiler hashes, model and prompt versions, condition, random streams and seeds, the seed scheme its draws use (recorded as `seed_scheme`: `per-round-attempt` or the older `per-actor`), data provenance, and the event cap. A run recorded before the scheme was kept is read by its manifest's date: one first executed before 2026-11-21T13:07:22Z resumes and replays with the seeds it drew then. A `generated_at` that carries no timezone is read as UTC.
5. **Run control** — pick a running, paused or created run to **Pause**, **Resume** or **Cancel** it. Failed runs are listed too: each shows why it failed (`failed_by`'s kind, process, actors, phase and error, or a statement that GENESIS did not record the reason) with its controls disabled. A created run is labelled by what the protocol did with it: `(protocol template; not dispatched by the protocol)` for a protocol's template, `(protocol cell; not started)` for a cell it did not start, and `(created; not started)` for any other created run; running, paused and failed runs keep their status. Selecting a created cell shows a note naming the template run whose protocol created it: run that protocol again with the same settings to dispatch the cell. A model-call concurrency override beside **Resume** takes the same `N` or `profile=N, …` forms, so a run paused by a rate limit can resume at a lower limit; an empty field keeps the run's own limits. A run that paused itself because its model provider could not serve it (out of credit, a rejected key, an outage) shows the reason here; so does one whose model process exhausted its attempts on invalid output (`paused_by.kind` `output_invalid`), with the process, actors and phase it was working on. Fix it, then resume.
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
