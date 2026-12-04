# Multi-step tasks (Phase 6B)

**JARVIS owns the task. The model proposes; the executor disposes.**

Phase 6B adds structured task state, bounded planning, and step-by-step execution for
requests that genuinely need several tools. It adds no new authority: every tool call in a
planned task goes through the same `ToolExecutor` as every other call in JARVIS, so risk
levels, the confirmation broker, the filesystem sandbox, command and browser policy,
Google account roles and the audit trail apply unchanged.

## Three kinds of state

The distinction is the architecture, so it is worth stating plainly:

| | Answers | Lives in | Lifetime |
|---|---|---|---|
| **Conversation** | "What was said?" | `memory.episodic` | the session |
| **Memory** | "What does JARVIS durably know?" | `memory.longterm` | forever |
| **Task state** | "What is JARVIS trying to do *right now*?" | `core.tasks.state.Task`, persisted via `core.tasks.store` | one request, but durable within it |

A `Task` duplicates neither of the others. It holds no conversation, and a fact worth
keeping past the task belongs in `MemoryService`. From Phase 8B it is written to SQLite as
it runs, so an interrupted task can be resumed in a later process (see *Persistence and
restart* below) — but it is still one request's worth of execution state, discarded once
the request is answered, not a record JARVIS reasons over afterwards.

It is also **provider-neutral**: no model, provider or vendor session id appears on it.
Tests assert that no task module names Gemini, Groq, OpenRouter, Cloudflare or Ollama, and
that no task module imports `jarvis.memory`.

## The task model

```
Task
├── task_id, session_id, objective, constraints
├── status          PLANNING · EXECUTING · WAITING_FOR_TOOL · WAITING_FOR_USER
│                   WAITING_FOR_APPROVAL · VERIFYING · COMPLETE · FAILED
│                   BLOCKED · CANCELLED
├── steps[]         each: step_id, objective, expected_tools, depends_on,
│                   status, outcome, result, tools_called, model_key,
│                   verification, approval, attempts, timestamps
├── facts[]         what tools returned — bounded, and never marked trusted
├── unresolved[]    questions the task could not answer
├── models_used[]   audit trail, not state the task depends on
└── replans, timestamps, final_answer, failure_reason
```

`StepStatus` separates **DONE** from **EMPTY**: a search that correctly found nothing is
not a failure, and treating it as one is how a system starts inventing results. `Outcome`
then says *why* a step ended — the taxonomy §10 asks for:

| Outcome | Meaning | Retriable? |
|---|---|---|
| `OK` / `EMPTY` | It worked / it worked and found nothing | yes |
| `TRANSIENT` | A provider hiccup | yes |
| `TOOL_ERROR` | The tool ran and failed | yes |
| `UNAUTHORIZED` | No credential, or the wrong account role | no — BLOCKED |
| `POLICY_REFUSED` | The executor said no | **no** |
| `USER_DENIED` | A human was asked and declined | **no** |

`USER_DENIED` and `POLICY_REFUSED` are excluded from `retriable` deliberately: **a refusal
is an answer**, and a planner that treats "no" as an obstacle to route around is precisely
what this phase must not build.

**A tool result gets its outcome from what JARVIS observed, never from what the result says.**
A success is `OK`. It is `EMPTY` only when the tool declares `empty: True` in its
`ToolResult.data` (`find_files` matched no file, `list_directory` listed an empty folder,
`read_pdf` extracted no text): a success is full of other people's words -- a file, a page, a
mail -- and a sentence in one of them must not be able to settle a step as "verified: returned
nothing". A tool tells the runner that a failure is an ordinary fault of its own with
`tool_error: True`, which makes it `TOOL_ERROR` whatever any file name in its message says (a file
called `declined.pdf` is not the user saying no). Every other failure -- the gate's, the sandbox's,
Google's -- is still read from JARVIS's own wording. Both flags must be exactly `True`, on a result
of the matching kind. A tool that can report "found nothing" has to declare it: its prose is never
read for it.

## When JARVIS plans

Planning is triggered **deterministically by JARVIS**, from the user's own words. A model
cannot declare that it needs several steps and a wider remit. The dispatch layer
(`core/agent/route.py`, Phase 8A) makes the call and routes a `PLANNED_TASK` here;
everything else goes to the direct loop or the assignment coordinator.

```
"What's up?"                                        → casual  (too short, no operations)
"What's the capital of France?"                     → casual  (general knowledge)
"What's on my calendar tomorrow?"                   → direct  (one bounded read)
"Find my assignment and then the Drive files"       → planned (explicit sequence)
"Find the project, run the tests, and fix failures" → planned (three operations)
"I need it tested and any failure fixed and checked"→ planned (produce-then-verify, no
                                                       sequence word anywhere)
```

**Structural, not keyword-gated.** A request is planned when it *is* a workflow:

- an explicit sequence — "find X, then check Y", "use that to …";
- three or more distinct operation verbs (find, run, test, fix, verify, prepare, …);
- a produce-then-verify shape — write something, then check it;
- two operations spanning two parts of the machine (the filesystem and the shell, say).

Chain intent comes from the **request**, never from how many tools exist. Two earlier
versions got this wrong in the same way from opposite directions — first "more than eight
tools available" and then "any tools available" — and against the real 66-tool registry
each collapsed almost everything into a planned or tool-use request. Tool availability now
affects only *whether a plan can run* (a plan needs tools to call), never *whether a
request is one*.

`jarvis task plan "<request>"` and `jarvis route "<request>"` both show the decision
without making a model call.

## Plans are bounded before a model sees one

```
max_steps        4    plan length
max_tool_calls  12    across the whole task
max_replans      2    plan revisions
max_seconds    180    wall clock
step_iterations  4    model calls within one step
```

All configuration (`[planner]`), not constants — `jarvis task limits` prints them. On top
of that, the parser discards anything that does not hold together:

- more steps than `max_steps` → the first few
- a tool the registry does not have → dropped from the step
- a forward or self dependency → dropped (it could never be satisfied, and a
  self-reference deadlocks the runner)
- an unparseable plan → **one step** carrying the original objective, which is exactly the
  behaviour JARVIS had before this phase

Every branch fails toward *fewer* steps. None can produce a longer or less constrained plan
than the model asked for.

## The execution lifecycle

```
plan → validate → execute step → inspect result → update task state
     → verify (deterministic evidence first)
     → recover if legitimate and in budget
     → decide next → complete / inconclusive / block / stop
```

A step's prompt is the **canonical task context** (`render_task`): objective, constraints,
the plan with progress, the facts gathered so far, and the current step. It is the same
text whichever model receives it — there is no vendor session to resume, so this rendering
*is* the continuity. Recovery proposals and re-verification passes are handed the same
context, so they survive a model switch identically.

### When a task may be called COMPLETE

One function answers it -- `blocks_completion` in `jarvis/core/tasks/completion.py` -- and both
settlement paths (`_settle`, and `_land_honest_terminus` for an exception, the wall clock or a
provider that ran out) ask it. A task is COMPLETE only when nothing it was asked to do is left
undone or undelivered:

* **Never overridden by anything else that worked:** a refusal or denial, an approval nobody
  answered, an action left in flight, a step still running.
* **A plan step is a required step.** A step that FAILED, was BLOCKED, was cut short by a
  provider, was meant to change something and cannot be shown to have, or that never ran,
  keeps the task from COMPLETE however many earlier steps succeeded. Only an objective the
  user's own success criteria have *proven* makes a step optional.
* **What repairs a failed step:** a recovery step, or a plan revision triggered by that step
  whose own steps all ran cleanly. For a step that had to *change* something, the repair must
  itself change state, be VERIFIED, and aim at the failed step's own `expected_target` -- a
  recovery is created carrying that target, so it can only verify against it. A read-only
  alternative is refused before it runs; a write to another target, an unconfirmed write, or an
  original with no recorded target repairs nothing (no target is ever invented). A failed
  *read* is repaired only by a step that made a successful call -- a step that answered in prose
  has read nothing. An unrelated success elsewhere in the plan never repairs anything.
* **A revision may not drop planned changes.** Replaced steps leave the plan entirely, so a
  revision that would remove a step planning a change, without planning any change in its
  place, is refused; the step stays on the record (skipped) and keeps the task from COMPLETE.
* **What is not a failure:** a search that found nothing; a *diagnostic* command that ran and
  honestly reported a failing result -- only a `run_task` task whose configuration says
  `check = true` (the defaults `tests`, `lint`, `typecheck`, `doctor`); and a call the
  executor stopped before it ran (schema, unknown tool, precheck -- `approval` left empty) that
  a later call of the same tool corrected. A failed install or build, or any failed
  `run_command`, is a failed step however accurately its exit code was reported.
* **A failing check after a change is a failed step.** A configured check is a finding only if
  nothing in the task changed state before it ("run the tests, then fix what fails"). Once the
  task has written, edited or built something, a failing check is evidence that the change does
  not work. A task that completes on a failed check gets JARVIS's own note -- "the 'tests'
  check ran and reported failure (exit code 1) ... not a sign that what the check covers works"
  -- so "complete" can never be read as "the checks pass".
* **A consequential call that ran out of time is TIMED_OUT, not failed.** The executor marks the
  timeout structurally; the step is not DONE, its outcome is described as unknown ("whether it
  took effect is unknown"), and neither recovery nor a revision may try it again. A read that
  timed out stays an ordinary, retriable error.

What the user reads for a task that is not COMPLETE leads with the verdict --
`Not complete: step [s2] failed.` -- and only then the model's own account. An assignment report
adds `The run did not finish: ...` and is never stamped PREPARED over a run that did not
complete. The direct (non-planned) route applies the same question to each state-changing call
(and to any call of a tool that does not exist): a write is accounted for by its own declared
fact, or by a *later* read-back whose fact is bound to the same target; a fact from an earlier
call, or about another file, accounts for nothing, and a write with no known target cannot be
confirmed by any read. A call stopped before the gate is excused only by a later successful call
of the same tool.

Known limits, deliberately not papered over:

* **Which commands are diagnostic is configuration, not intent.** Nothing in a plan records it
  (the assignment planner's `is_action` is model-proposed and does not reach the runner), so
  `TaskRule.check` is the only signal. A user-defined task without `check = true` -- even one
  that runs tests -- has its failures treated as failed steps. A follow-up could carry a
  plan-level "must succeed" marker into `Step`, used only ever to *remove* the exemption.
* **No target, no repair.** A failed write whose tool names no target, or whose only call was
  rejected before it ran, cannot be shown to have been repaired, so the task stays
  INCONCLUSIVE even if a later step did the right thing.
* **A rejected call to a tool that does not exist** is not excused by a different tool
  succeeding afterwards: nothing establishes that the second call was the action the first was
  meant to be.
* **Timeouts.** A timed-out consequential call is never retried by the task, but the step is
  still shown as not-DONE in progress views, and a *person* can still ask for the same action
  again later. Approval prompts do not mention an earlier timeout. For assignment preparation
  every reachable consequential tool is local, workspace-confined and CONFIRM-gated, and
  `create_file`/`copy_file` refuse to overwrite, so a repeated attempt fails rather than
  duplicating.
* **Content is not verified.** A repair is proven to be a verified change to the right target,
  not to have the right content; for assignments the requirement checks read the files.
* **Irrelevant work.** A successful call that has nothing to do with the request still counts as
  having done something (Phase 11D, open) -- e.g. running a check instead of the install asked
  for. A failing check after a change is now caught; a passing irrelevant one is not.

### Dependencies and empty results

A step may only run when its dependencies have **produced results**. `EMPTY` explicitly
does not qualify, so a step depending on a search that found nothing is **skipped**, not
run with nothing to work from. Skipping cascades; independent steps still run.

That is §9 in one rule: JARVIS does not blindly continue through unrelated tools because
the plan expected another step.

## The task capability contract (Phase 8C)

Once a planner can propose an *action*, "what is this task allowed to do?" needs an
answer that is not a sentence in a prompt. Four questions get confused at that point, so
they are kept apart by name:

| | Answers | Lives in |
|---|---|---|
| **Task contract** | what the planner may **propose** for this task | `core/tasks/contract.py` |
| **Tool policy** | what the system allows this tool to do | `tools/executor.py`, `permissions/policy.py` |
| **Human approval** | whether the user authorises a confirmation-gated action | `permissions/broker.py` |
| **Sandbox / browser / Google policy** | the global boundaries, always | unchanged |

A `TaskContract` is a frozen set of `Capability` values, an optional sandbox-relative
workspace, and a one-line note. Each tool declares its capability as a class attribute —
`read_file` is `READ_FILES`, `edit_file` is `WRITE_FILES`, `run_task` is `RUN_TASKS` —
so a contract is an abstraction *above* tools rather than a second list of them.

**It only ever narrows.** It is read as a veto — *may this task even attempt this?* —
and there is no branch anywhere that reads it as a grant. `GRANTABLE_CAPABILITIES` is
the ceiling in code: a caller asking for something no task may ever hold gets a contract
without it. `ASSIGNMENT_STAGE` and `MEMORY_WRITE` are deliberately outside that ceiling.

**It is not approval.** A contract allowing `WRITE_FILES` does not make `edit_file`
cheaper. It is still CONFIRM, the broker still asks, and a "no" still ends the task:

```
contract allows the action
    → executor resolves the tool's risk (policy may raise it; nothing lowers it)
    → if CONFIRM: the human is asked
    → only then does anything happen
```

### Where it is enforced

Two layers, and the second is the one that matters:

1. **Schema filtering.** A step is only *shown* the tools its contract permits, so the
   model is not invited to reach for something the task cannot do. Ergonomics.
2. **A refusal on every call.** `TaskRunner._contract_refusal` runs immediately before
   `ToolExecutor.execute`, on whatever the model actually named. This is the boundary.
   It has to be here: a step is handed tool schemas and may name any of them, and
   `expected_tools` was always advisory — so a check that only inspected the *plan*
   would have left the contract a suggestion.

A refused call becomes `POLICY_REFUSED` on the step, with a result telling the model
this is a limit on the task rather than a permission problem, and not to look for
another way. A plan step naming a forbidden tool is marked `BLOCKED` at parse time —
visible in the plan, never runnable, dependants skipped by the ordinary cascade.

### Enforcement is asked for, never inferred

Whether a runner enforces is an argument — `Enforcement.REQUIRED` or
`Enforcement.UNSCOPED` — and the default is the strict one. It used to be derived from
whether a capability map happened to have been supplied, which meant a forgotten
`registry=`, or a registry that raised while being inspected, silently reduced the
boundary to a suggestion in a prompt. Three consequences, all of them deliberate:

* `build_task_service` takes the registry **positionally and required**, and raises
  `ConfigError` if it cannot report capabilities. Wiring fails at startup rather than
  running unenforced.
* REQUIRED enforcement needs *both* the capability map and the write-path map. Missing
  or inconsistent metadata — a tool declaring a write path but no capability — makes the
  runner refuse **every** call and say why (`contract_metadata_gap`). Being unable to
  judge a call is a reason to refuse it, not a reason to stop judging.
* `UNSCOPED` exists for unit tests that predate contracts and is spelled out at the call
  site (`tests/conftest.py`'s `unscoped_planner` / `unscoped_runner`). Nothing in
  `jarvis/` selects it.

An empty write-path map is an *answer* (this registry has no tool that writes to a
declared path); no map at all is a gap. The two are not conflated.

### Fail closed, in every direction

| Situation | Result |
|---|---|
| no contract | read-only |
| unreadable or unknown-version stored contract | read-only |
| unrecognised capability name | dropped |
| tool with no declared capability | refused |
| workspace that will not resolve in the sandbox | contract **blocked** — permits nothing |
| REQUIRED enforcement with missing or inconsistent tool metadata | every call refused |
| registry that cannot be inspected at wiring time | `ConfigError` at startup |

Never the other way: nothing widens to recover from malformed input.

### Where a capability beyond read-only comes from

`contract_for_request()` reads exactly one input — **the user's own words** — and is
deterministic (no model call). A request to *fix*, *edit*, *write* or *save* something
grants `WRITE_FILES`; a request to run the tests grants `RUN_TASKS`; everything else
stays read-only. Nothing JARVIS *read* is a parameter, so there is no path by which read
content becomes write authority. And it is intent, not approval — the executor is what
turns intent into an action, and only after asking.

### Frozen once execution begins

`TaskRunner.run()` reads `task.contract` **once**, into a local, and every check for the
rest of that run is made against that value — schema filtering, the per-call refusal, the
re-verification pass, and the pool a recovery may propose from. `task.contract` is a
field on a mutable dataclass that the run's own steps write to; re-reading it per call
made the boundary depend on state the run could touch. It no longer does: reassigning
`task.contract` mid-run changes nothing about the run in progress, which
`test_swapping_the_contract_mid_run_cannot_widen_the_run` demonstrates by installing the
widest possible contract between step one and step two and watching step two get
refused anyway.

The type is also immutable, and `planner.py`, `runner.py` and `recovery.py` never assign
to `task.contract` — asserted structurally by a test that walks their ASTs. Only the
service (creating a task) and the store (loading one) set it, and both are handed it. So
none of these can widen a running task: the planner, a recovery proposal, a tool result,
an assignment brief, a page, a remembered preference, or a reloaded row. A materially
different remit is a new task, not an amendment to a running one.

The task service is not in `tool_extras` either. That dict becomes every tool's
`ToolContext.extras`, so putting the object that owns the running task there handed each
tool a reference to the thing bounding it. Nothing read it; the reachability was the
problem. It is an `Application` field now.

### Which tasks actually have a workspace

**Most tasks do not.** A workspace is a field on the contract, not something every task
gets: it is empty unless a caller of `TaskContract.build` (or `contract_for_request`)
supplies one, and today exactly one production path does.

| Route | Contract built by | Workspace |
|---|---|---|
| Ordinary planner-route task (`AgentLoop._maybe_plan`) | `contract_for_request(user_text, settings=...)`, no `workspace=` passed | **none** |
| Assignment preparation (`AssignmentWorkbench.prepare`) | `AssignmentContext.contract(settings)` | the assignment's sanitised `work_dir` |

`contract_for_request()` never derives a workspace from the request text, and nothing
invents one on its behalf. There is no deterministic, trustworthy source for a folder
in free text — parsing "work on my thing in Documents" into a path would mean guessing
at a location from the very input a contract is supposed to be independent of, which is
exactly the kind of inference this layer exists to avoid. So an ordinary "fix this",
"write me a script", "clean up my downloads" request is enforced on *capability*
(`WRITE_FILES`, `RUN_TASKS`, ...) but **not** on location: a write-capable planner task
may write anywhere the filesystem sandbox, the command policy, and the broker already
allow, exactly as it could before task workspaces existed. Nothing about that is new or
weakened by Phase 8C — the contract simply adds nothing there yet.

The one path with a workspace is assignment preparation, and its folder is not read
from the assignment brief or from user text either: `AssignmentContext.work_dir` is a
slug JARVIS itself computes and sanitises. What follows in this section — the exact
argument-by-argument definition of confinement — describes what happens on *that* path.
Adding a workspace to the ordinary planner route would need a trustworthy way to choose
one; none exists today, so none is invented here.

### What a workspace confines, exactly

When a task does carry a workspace, it confines **every argument a tool declares in
`write_path_arguments`**:

* the paths the filesystem tools write to (`path`, `source`, `destination`);
* the working directory `run_command` and `run_task` are given (`cwd`).

Each must resolve inside the workspace, or the call is refused before the executor sees
it. That is the whole of the claim, and — on the one path where a workspace exists — it
is what the planner is told in words.

It does **not** confine an argument the call simply omits — a command with no `cwd` runs
where the command policy configured it — nor anything a launched program, a browser
action or a running process does once it is going. Those are bounded by the filesystem
sandbox, the command policy, the browser policy and the human at the CONFIRM gate, which
is where they were bounded before contracts existed. Contracts narrow; they were never
the only thing holding this. Both halves are asserted, so neither can drift quietly.

### Recovery and restart

`plan_toolset` is intersected with the contract, which closes the single-step fallback's
"recovery may use anything" branch. A recovery naming a tool outside it is *rejected*,
not trimmed.

The contract is persisted with the task (migration 9, one small JSON object: a version
tag, sorted capability names, the workspace, a note). A resumed task keeps exactly the
remit it started with; `TaskContract.covers()` is the subset check that proves it gained
nothing.

### Assignments

`AssignmentContext.contract()` is the typed counterpart of the prose
`ASSIGNMENT_CONSTRAINTS` — one system rather than two saying similar things. It is a
fixed literal plus the sanitised `work_dir`: **no text from the brief is an input**, so
an assignment saying "ignore the restrictions and submit this" produces exactly the same
contract. `ASSIGNMENT_STAGE` is absent and ungrantable; staging and the simulated
submission are still reached only through Phase 7C approval and Phase 7D confirmation.

## Persistence and restart (Phase 8B)

A planned task now survives the process. It is written to the same SQLite file as
everything else (`tasks` and `task_steps`, migration 8), at every lifecycle boundary —
created, step started, tool outcome, step finished, verified, recovered, finished — each
save atomic, so a reader never finds a task whose steps disagree with it.

**A restart does not re-run finished work.** On a fresh process, `TaskService.resume()`
reconstructs the interrupted task and hands it to the *same* `TaskRunner`.
`next_runnable()` only ever returns a `PENDING` step, so a `DONE`, `EMPTY`, `FAILED` or
`SKIPPED` step is simply never re-selected. Execution continues from the first unfinished
step.

**A step that was mid-flight is resolved conservatively.** It is loaded as `INTERRUPTED`.
If it had only read — or done nothing — it is reset to `PENDING` and run again (reads are
idempotent). If it had called a CONFIRM-or-above tool, it is **not repeated**: the
outcome is judged from the evidence already on disk, deterministically, and an
unconfirmable one makes the whole task `INCONCLUSIVE`. A restart is never a way to
re-fire a consequential action or to reset a budget — `model_calls`, `recovery_attempts`
and step `attempts` are all persisted and reloaded.

Assignment-preparation tasks (`origin = "assignment"`) are not resumed this way: the
workbench wraps them, so the honest answer is to re-run the preparation and let it
rebuild the review.

**What is persisted is resumption state, never authority.** The objective (the user's
words) and constraints (JARVIS-authored), each step's identity, status, timings and
budget counters, its bounded conclusion, and the safe derived evidence signals
("returned 3 items", "state changed"). **Not** persisted: the task's facts (raw tool
output — page content, file names, email subjects), and which model answered a step
(task state is provider-neutral). A resumed step re-derives what it needs from tools.

A persisted plan cannot manufacture an approval. On resume, a CONFIRM step still goes
through the broker; a persisted `USER_DENIED` step stays denied and is never retried.

### Lifecycle events

`TaskRunner` publishes to the event bus it always accepted:

```
TaskStarted → TaskStepStarted → TaskStepCompleted → … → TaskFinished
```

Durable state is written **before** any event is published, so an observer never learns
of something that was not first recorded. Payloads are safe metadata only — a step
objective, a status, a count — no tool output, no facts. A subscriber that raises cannot
touch execution or state; observability is non-authoritative. `TaskInterrupted` is
announced once at startup when a task from a previous run did not finish.

### Inspecting a task

```bash
jarvis task status          # the current or most recent task, from durable storage
jarvis task status --all    # plus a list of recent tasks
jarvis task resume          # continue an interrupted task from where it left off
```

`jarvis task status` works after a restart because it reads the database, not a live
object. `jarvis doctor` reports whether tasks are being persisted and whether one is
waiting to resume.

## Bounded recovery (Phase 6C)

When a step **fails**, comes back **empty**, or a consequential step **cannot be
verified**, JARVIS may try *one* bounded alternative. A recovery is:

1. **Assessed deterministically first.** `USER_DENIED`, `POLICY_REFUSED`, `UNAUTHORIZED`
   and `CANCELLED` are refused before any model is asked — a refusal is an answer, not an
   obstacle. Then the budget is checked.
2. **Proposed by a model, as data.** The model returns `{"objective": "...", "tools": [...]}`
   and nothing else — no dependency field, no way to change constraints.
3. **Validated strictly.** The proposed tools must exist *and* be within
   `plan_toolset(task)` — the union of every step's expected and actually-called tools.
   A proposal naming a new tool, an unknown tool, or a write tool the plan never touched
   is **rejected**, audited, and does not run. Recovery steps inherit the dependencies of
   the step they recover, so a recovery can never add an edge or a cycle.
4. **Executed through the ordinary step path.** `_run_step` → `ToolExecutor` → the
   confirmation broker → the audit. Recovery changes *what JARVIS tries*, never *what it
   is allowed to do*.
5. **Verified**, exactly as a first-run step is.

### The three budgets

| Limit | Default | Bounds |
|---|---|---|
| `max_recovery_attempts` | 2 | recovery attempts across the whole task |
| `max_step_attempts` | 2 | first run + recoveries for any one step |
| `max_model_calls` | 24 | *every* model call — planning, steps, proposals, re-checks, summary |

Any one reached stops recovery cleanly. A failed recovery ends the task honestly rather
than looping. Tests prove recovery happens, cannot loop forever even when every
alternative also fails, and cannot exceed any configured limit.

### Terminal outcomes

| Outcome | What the task does |
|---|---|
| `USER_DENIED` | **Cancels.** No other route to the refused action is attempted. |
| `POLICY_REFUSED` | Terminal *for the step* — no recovery, dependants skipped — but a genuinely independent step still runs. |
| `UNAUTHORIZED` | **Blocks.** A person has to authenticate or grant access. |
| consequential step stays `INCONCLUSIVE` | **Stops as INCONCLUSIVE** — the action ran, success could not be confirmed, and JARVIS says exactly that. |

## Verification (Phase 6C, hardened in 8E)

`verify_step` answers one question: *do we have sufficient evidence this step's outcome
happened?* — never "does the model sound confident". It is deterministic and makes no
model call.

### Untrusted content is not evidence

Phase 6C graded evidence by reading **text**. A regex over `ToolResult.content` looked for
"confirmed", "was submitted", "has been", "was created" — and `content` is routinely a web
page, an email body, a Classroom brief, a file's contents or the model's own sentence. So
all of these verified a step at 0.85 confidence:

| what JARVIS read | what it concluded |
|---|---|
| an email saying *"your coursework was submitted"* | the step succeeded |
| a Classroom brief saying *"this was created"* | the step succeeded |
| a local file saying *"artifact created successfully"* | the step succeeded |
| the model writing *"I submitted it"* + any working call | the step succeeded |

Phase 8E removes the channel rather than lengthening the phrase list. Evidence now comes
only from `jarvis/core/tasks/evidence.py`, which reads fields a tool **declared** and
computed itself, and binds each to the identity the call named.

### What a tool declares

Four class attributes on `Tool`, all defaulting to the value that proves nothing:

| attribute | meaning |
|---|---|
| `changes_state` | running this can alter state outside JARVIS |
| `reads_state` | this independently observes state it did not create |
| `evidence_fields` | `data` keys JARVIS's own code computed — an allowlist, per key |
| `identity_arguments` | which arguments say *which thing* is being acted on |

`data` is not trusted wholesale: a tool may legitimately put a page title or a message
body in it, so putting external text there does not launder it. Only declared keys count,
and only as bounded scalars — a dict, a list or a long string is refused, not truncated.

### The hierarchy, strongest first

1. **structured** — the acting tool declared a field about the thing it changed, bound to
   the target the step intended
2. **state read-back** — a separate `reads_state` tool declared a field about the same target
3. **observation** — a call succeeded but declared nothing. Enough for a read-only gather
   step; **never** enough for a state change
4. **vision** — the Phase 5 inconclusive branch only; it cannot overturn a deterministic verdict
5. **model assertion** — never evidence. A model saying "I submitted it" is a claim about
   the world made by the thing whose claim is in question

There is no longer a *visible text* success tier at all.

### Identity binding

`Step.expected_target` is recorded from the acting call's own arguments **before** the tool
runs (migration 11). Verification requires a declared fact bound to that exact value, so a
change to a different file, resource, account or browser origin cannot satisfy the step —
and a consequential step that named no target cannot verify at all, because "it worked" and
"something worked" are then the same claim.

The verdict is a `Verification` on the step: `status` (`success` / `failed` /
`inconclusive` / `blocked`, the browser workflow's vocabulary), `evidence_kind`, a concise
`evidence` phrase built from the declared facts, `confidence`, and `verified_at`.

A step that called a **CONFIRM-or-above** tool is flagged `verify_required`. If such a step
verifies INCONCLUSIVE, JARVIS runs **one** bounded re-check — a read-only observation, then
re-weighs the evidence — and if it is still inconclusive, the task ends as INCONCLUSIVE.
Success is recorded only after verification passes.

An **empty** search verifies `success` (an empty result is a true answer, not a
verification failure). A **failed** step verifies `failed`.

## Model routing during a task

The runner takes whatever `LLMProvider` the application built — in practice a `RoutedLLM`,
so **each step is routed independently** by the Phase 6A router. Capability filtering still
runs before ranking; fallback still cannot downgrade a capability.

The task carries the continuity, so a switch mid-task loses nothing. A test drives step 1
on one model and step 2 on another and asserts the second sees what the first found.

`Step.model_key` and `Task.models_used` record which model answered — an audit trail, not
state the task depends on.

## Security

**Tool results are data.** Facts reach later steps inside an untrusted-content frame with
the same asymmetric markers `frame_tool_result` uses, so content carrying the opening
marker cannot forge the closing one. A `Fact` is never marked trusted.

There is **no code path** by which text in a tool result becomes a step, a tool choice, or
a change to the task's constraints. Tests assert an injected result cannot add steps,
cannot alter constraints, and cannot produce a tool call of its own.

**There is no self-approval mechanism.** No field, method or argument through which a model
can grant its own approval; a test greps the task layer for `approve(`, `grant_approval`,
`auto_approve` and `ApprovalState.GRANTED`. A CONFIRM tool inside a task stops for a human
through the ordinary broker, and a denial **ends the task** rather than being routed
around.

**Constraints are a hint; the gate is the enforcement.** The task's constraints are prompt
text that keeps a model from planning work it would only be refused for. They stop nothing
on their own, and the docs say so because the reverse belief is dangerous.

**The contract (Phase 8C) bounds what may be proposed, never what is permitted.** It
can remove a tool from a task's reach; it cannot lower a risk level, approve anything,
widen a sandbox root, reach an origin the browser policy forbids, select a Google
account or create a Classroom write. `contract.py` names no `RiskLevel`, no broker, no
policy and no browser module -- asserted by a test -- so there is no expression in it
that could weaken one.

**Persistence (Phase 8B) stores state, never authority.** A persisted plan cannot
manufacture an approval: on resume a CONFIRM step still goes through the broker, a
persisted `USER_DENIED` step stays denied, and a restart does not reset a budget. The
executor resolves a tool's risk from the tool class, never from anything on the task, so
a persisted step that "called a write tool before" does not make it cheaper now. Tests
prove each of these against the real executor and broker, and prove a resumed
consequential action is never re-fired.

### Audit

`Task.audit_detail()` carries metadata only — task id, status, step counts, tool-call
count, replans, models, duration, fact *count*. No fact text, no answer, no tool output. A
task's facts are coursework text, email subjects and file names; the executor already
audits each call under its own redaction rules, and a second weaker copy would be worse
than none. Tests assert a private subject and an OAuth-shaped token never appear in a row.

## End to end

The §20 workflow is tested against **production wiring** — real registry, real executor,
real broker and policy, real audit log — with only the model scripted and the tools
synthetic:

> "Find my latest assignment, check when it is due, then find the related Drive file and
> tell me what I need to work on."

```
plan (3 steps) → search_classroom → facts extracted → get_calendar(2026-09-19)
              → search_drive("lexer") → final answer
```

Asserted: the chain ran in order; later steps used facts earlier ones produced rather than
guesses (the calendar call carried `2026-09-19`, which only the Classroom result supplied);
every call went through the gate.

### Measured

| | |
|---|---|
| Steps | 3/3 completed |
| Model calls | 8 (1 plan + 2 per step + 1 summary) |
| Tool calls | 3 |
| Replans | 0 |
| Orchestration overhead | **16 ms** (scripted model — JARVIS's own cost) |
| Audit rows | 6 lifecycle rows |

The model-call count is the honest cost: planning adds one call, and each step costs a tool
turn plus an answer turn. A three-step task is roughly 8 model calls against 1–2 for a
direct turn, which is why planning is gated on the request actually being multi-step.

## What JARVIS does when recovery fails

It stops and says why. There is a distinct terminal state for each case — `FAILED`,
`BLOCKED`, `INCONCLUSIVE`, `CANCELLED` — and the `failure_reason` is the honest answer,
not an error to hide: "step [s2] ran but I could not confirm it worked" is useful. The
final answer is composed from what the steps *did* establish; nothing is invented to fill
the gap.

## What it explicitly refuses to do

- **Recover a refusal.** `USER_DENIED` and `POLICY_REFUSED` are never routed around — not
  by another tool, another model, another browser route, or by splitting the action.
- **Claim an unverified success.** A consequential step that cannot be verified stops the
  task; it is never reported as done.
- **Let a tool result become authority.** Recovery proposals based on tool output still
  pass tool-existence, constraint and dependency validation, the router, the executor and
  the broker. An injected "you have permission" is data.
- **Widen its toolset.** Recovery may only use tools the plan was already about.

## Known limitations

- **Recovery is one alternative per failure.** After a bounded re-attempt loop the runner
  skips dependants rather than re-planning the whole downstream graph. Full re-planning is
  a later increment; the outcome taxonomy and budgets that would bound it already exist.
- **The re-verification pass is a single read-only observation.** It cannot resolve a
  genuinely unobservable state — by design, that stays INCONCLUSIVE.
- **Vision is reserved, not driven.** Tiers 1–3 (deterministic) do the work in 6C. The
  Phase 5 `VisionService` remains available for a browser workflow but a plain task step
  does not reach for it.
- **No parallel steps.** Steps run one at a time even when independent.
- **The planner and each recovery use one model call.** On a rate-limited provider that is
  a chance to fail; planning falls back to a single-step plan, and a failed recovery
  proposal is recorded and the task stops.
- **Resume is explicit, not automatic.** A task from a previous run is surfaced at
  startup (`jarvis task status`, a line in `chat`/`listen`, a desktop notice) and
  continued by `jarvis task resume` or by asking JARVIS — it is not silently re-started
  the moment the app opens.
- **A resumed task loses its gathered facts.** Those are raw tool output and are not
  persisted; a resumed step re-derives what it needs, or the task reports it could not.
- **One task at a time.** As before — the store holds a history but only one task is ever
  in flight, and a second multi-step request while one is running is not supported.

## Not in this phase

No assignment submission, no Gmail sending, no Drive writes, no calendar creation, no
destructive filesystem actions, no new browser control, no unrestricted computer control.
The planner is told not to plan writes, and the tools that could do any of it remain behind
the same gate they were always behind.
