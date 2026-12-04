# Roadmap

The rule: **nothing for Phase N+1 exists until Phase N works.** No empty packages, no
classes that raise `NotImplementedError`, no interface methods nothing calls. An empty
directory is a lie about progress, and this is a multi-month build where believing your
own scaffolding is the main way to lose.

---

## Phase 1 — foundation and the voice loop ✅

Done. See the README.

Config, structured logging, event bus, error hierarchy. Provider protocols with real
and deterministic implementations for LLM, speech-to-text, speech and wake word. Tool
registry, the gating executor, the permission broker, the audit log. SQLite memory with
migrations. The reason/act agent loop. CLI with `doctor`, `chat`, `listen`, `tools`,
`memory`. 106 offline tests.

**Known limitations, stated plainly:**

- `memory/semantic.py` is keyword-and-recency, not semantic. Fixed in Phase 2.
- No streaming, so speech begins only after the model has finished thinking. Fixed in
  Phase 2.
- Energy-based endpointing will cut you off if you pause mid-sentence for longer than
  `vad.trailing_silence_s`. Fixed in Phase 2.
- Push-to-talk only works when the terminal has focus. Fixed in Phase 2.
- The wake word will fire at the television. Mitigated, not fixed.

---

## Phase 2 — memory that means it, and the first real tools

*Goal: it remembers things properly, it can read your files, and you have used the
approval prompt enough to trust it.*

- **Semantic recall.** `sqlite-vec` virtual table, local ONNX embeddings (`bge-small`
  via fastembed — ~130 MB, CPU, no torch). Replaces the body of `SemanticMemory.search`
  only; the `Memory` protocol does not move.
- **Memory consolidation.** Nightly-ish pass that merges duplicate facts and expires
  stale ones, because a fact store that only grows becomes noise.
- **Read-only filesystem tools** — `find_file`, `read_file`, `list_directory` — scoped
  to an allowlist of roots. This is where "find the PDF I downloaded yesterday" starts
  working.
- **Read-only terminal tool.** A command allowlist, not a shell. `git status` yes,
  arbitrary strings no.
- **Streaming**, LLM tokens through to sentence-chunked speech, so he starts speaking
  before he has finished thinking. This is the single biggest felt-latency win.
- **Silero VAD** behind the existing endpointer interface.
- **A global push-to-talk hotkey** that works when another window has focus.

Exit criterion: "Jarvis, find the PDF I downloaded yesterday and tell me what it is
about" works, and you have declined at least one approval prompt and been glad of it.

---

## Phase 3 — Google

*Goal: "what's due this week?" answers correctly.*

- OAuth device flow, tokens in the OS credential store rather than a file.
- **Google Classroom, read-only**: courses, coursework, submission states.
- **Calendar** read, **Gmail** read.
- Assignment awareness in memory: what is due, what is done, what is overdue.

**The risk to validate first.** Turning work in via the API needs the
`classroom.coursework.me` scope, and your institution's Workspace administrator can
block third-party apps outright — in which case no amount of code fixes it. So Phase 3
begins by confirming read access actually works with your account, before anything is
built that depends on write access. Assume manual submission is the fallback, and be
pleasantly surprised if not.

Exit criterion: "Jarvis, what assignments do I have pending?" is answered from live
data, correctly, including the overdue ones.

---

## Phase 4 — controlling the computer

*Goal: it can operate the laptop, narrowly and accountably.*

- **Explicit, narrow tools**: `launch_application`, `focus_window`, `type_text`,
  `click_at`, `read_clipboard`. Never a "run arbitrary input" tool. The LLM gets a
  vocabulary of verbs, not a keyboard.
- **Browser automation** via Playwright, in a dedicated profile — never your logged-in
  Chrome.
- **Dry-run mode**: every computer-control tool can report what it *would* do, which is
  how you build trust before granting it.
- **A kill switch**: one global hotkey that cancels the current turn and revokes
  in-flight approvals.
- Every action at CONFIRM or above by default.

This is the phase most likely to go wrong, so it comes after the gate has been exercised
for months on lower stakes.

---

## Phase 5 — seeing, planning, checking

*Goal: it can look at the screen, and it can tell when it is unsure.*

**Vision: done.** See [docs/vision.md](vision.md). One sentence carries the design —
*vision is an observer, not an actor* — and it is structural rather than instructed: the
observation type has no field naming an element, a coordinate or an action, the request
carries no tools, and there is no loop. A visual check runs **only** when the
deterministic verification from Phase 4B could not decide, is capped per action, and
settles the question only when the model is confident. It can move INCONCLUSIVE to
SUCCESS, FAILED or BLOCKED; it can never overturn a conclusion already reached, and it
authorises nothing — the permission broker never sees an observation.

Screenshots are handled in memory, are not written to disk, and never enter the audit
log. Two SAFE tools (`browser_visual_inspect`, `browser_visual_verify`) expose it.

Not built, and deliberately: no OCR, no screen capture outside the browser, no
mouse/keyboard control, and no "screenshot → model asks for a click → screenshot" loop.

**Still to come in this phase:**

- **An explicit planner**: decompose a multi-step request into steps, show the plan,
  and only then execute. Distinct from the reason/act loop, which is tactical.
- **A verification pass over produced work** (as opposed to over a browser action):
  inspect a draft against the original request and report uncertainty rather than
  asserting success. This is what design principle 4 — reliability over fake autonomy —
  cashes out to, and it needs the planner to have something to verify against.

---

## Phase 6A — multi-provider benchmark and model router

*Goal: the user never chooses a model.*

**Done.** See [docs/model-routing.md](model-routing.md). Five providers behind the one
`LLMProvider` seam (Groq, OpenRouter and Cloudflare share a single OpenAI-compatible
adapter); a capability registry populated by asking each provider what it currently
offers; an 11-family benchmark with deterministic graders and synthetic data only; and a
router that classifies deterministically, filters on capability, ranks by measurement, and
falls back **only within the same capability gate**.

Three properties are structural: a model cannot choose its own provider, fallback cannot
downgrade a capability, and JARVIS's memory, context and session identity never belonged
to a provider in the first place.

---

## Phase 6B — verified multi-step planning and execution

*Goal: reliable multi-step, cross-tool work — without becoming an autonomous agent.*

**Done.** See [docs/tasks.md](tasks.md). Structured task state (`Task`/`Step` with a
status and outcome taxonomy), planning triggered *deterministically* by JARVIS rather than
declared by a model, bounded plans (steps, tool calls, replans, wall clock — all
configuration), and step-by-step execution where every tool call goes through the existing
`ToolExecutor`.

Three properties are structural: the runner has exactly one way to run a tool and it is
the gate; a tool result is data and cannot become a step, a tool choice or a change to the
task's authority; and a refusal ends the task rather than being routed around.

Task state is provider-neutral, so the router may answer step 1 on one model and step 3 on
another with nothing lost. Read-only throughout: the planner is told not to plan writes,
and nothing consequential was added.

---

## Phase 6C — reliable recovery and verification

*Goal: the 6B planner recovers safely when things go wrong, and verifies what matters.*

**Done.** See [docs/tasks.md](tasks.md). Bounded recovery — one validated alternative for
a step that failed, emptied, or could not be verified — executed through the same
`ToolExecutor`. Three budgets (per task, per step, a hard model-call ceiling) make an
infinite loop impossible. `USER_DENIED` and `POLICY_REFUSED` are terminal: never routed
around. Explicit verification with a deterministic evidence hierarchy (tool-native →
read-back → visible-text → vision), willing to conclude INCONCLUSIVE, and a consequential
step that stays inconclusive stops the task rather than claiming success. A safe local
consequential-action E2E exercises confirmation → execution → verification → SUCCESS,
plus the INCONCLUSIVE and FAILED paths.

---

## Phase 7A — assignment intelligence (read / analyse / prepare)

*Goal: JARVIS understands a real assignment and prepares useful work — and stops there.*

**Done.** See [docs/assignments.md](assignments.md).

```
RETRIEVE → UNDERSTAND → PLAN → PREPARE → VERIFY → PRESENT → STOP
```

A provider-independent assignment domain (`jarvis/core/assignments/`) layered on the
Phase 3B Classroom service, the Phase 6A router and the Phase 6B/6C task machinery — no
new agent, no second planner. Deterministic reference resolution (a weak match is
surfaced, never chosen silently). One model call structures the brief, which is treated
as untrusted content: no tools offered, no loop, an output type with no field that can
name an action. Material discovery is honest about Drive being metadata-only. Drafts are
written with the existing `CONFIRM` `create_file` into the sandbox; a denied write ends
the task. Deterministic verification that never runs the code and never reports "draft
created" as "assignment done". Two read-only tools (`assignment_resolve`,
`assignment_inspect`) and `jarvis assignments pending | show | inspect`. Fifteen security
tests plus a synthetic-Fibonacci E2E through the real executor, broker and sandbox.

**Not in 7A:** any Classroom write, Gmail send, Drive upload, or "turn in". There is no
code that could.

---

## Phase 7B — the assignment workbench (prepare, still no submission)

*Goal: "work on my compiler assignment" produces real, verified, local work.*

**Done.** See [docs/assignments.md](assignments.md).

```
RESOLVE → UNDERSTAND → GATHER → PLAN → PREPARE → VERIFY → PRESENT → STOP
```

A `WorkSession` / `AssignmentWorkbench` (`jarvis/core/assignments/workbench.py`) wraps a
finished Phase 6B task: it names one work directory, discovers the files the task
actually created or edited (deterministically, from the write-tool results and a walk of
that directory), reads them back through the read-only sandbox, runs the Phase 7A
deterministic requirement checks against them, builds an explicit **requirement → work**
map, and produces one honest preparation report and state (PREPARED / PARTIAL / BLOCKED /
INCONCLUSIVE / CANCELLED). The workbench holds no executor and calls no tool.

Two general primitives were added on the existing gate: `edit_file` (CONFIRM, sandboxed,
exact-match replacement) so a coding assignment can change an existing project, and an
optional sandbox-resolved `cwd` on `run_task` so the prepared tests can be run where they
live. CLI: `jarvis assignments work | verify | status`.

Still **prepare-only**: no Classroom write, no Gmail send, no Drive mutation, no upload,
no "turn in". There is no code that could.

---

## Phase 7C — human review + approval boundary (still no submission)

*Goal: the user can explicitly approve prepared work — and the approval means exactly
one thing.*

**Done.** See [docs/assignments.md](assignments.md).

```
PRESENT → REVIEW → APPROVE / REJECT / REQUEST CHANGES → recorded decision → STOP
```

A `Review` (`jarvis/core/assignments/review.py`) is a frozen snapshot of the prepared
work — assignment and task identity, every work-product path with the SHA-256 of its
bytes, the requirement verdicts, the verification outcome — bound to one fingerprint.
`ReviewService` records the user's decision, and `approve` **fails closed**: an unknown
id, an already-decided review, an expired one (24h TTL), or *any* change to a reviewed
file since the snapshot → refused, and the review is marked `STALE`. The decision is
always user-originated: the CLI (`jarvis assignments approve <id>`), the desktop panel
("Approve Prepared Work"), or an unambiguous spoken reply to JARVIS's own approval
question — classified deterministically, never by a model, and never from assignment
text, tool output or browser content. Reviews persist (migration 6) so an approval made
in a later process is still bound to the exact work; a missing record fails closed.

**Approval is not submission.** `APPROVED` records that the user accepts the local
prepared files. There is no `jarvis assignments submit`, no Classroom write, no Gmail
send, no Drive mutation, no browser submission, and no code path from a review to any of
them.

---

## Phase 7D — submission architecture, proved against a simulator

*Goal: build the whole submission path, and prove it, without touching the real college
Classroom.*

**Done.** See [docs/assignments.md](assignments.md).

```
APPROVED → PREFLIGHT → CONFIRM → [STAGE to personal Drive] → SUBMIT (mock) → VERIFY
```

A `SubmissionIntent` freezes one exact submission — destination ids, artifact SHA-256s,
the approved review's fingerprint, the Classroom state observed at build time — under
one fingerprint containing no timestamps. Executing it passes six gates: the review must
still be `APPROVED` and undrifted; the intent must not be terminal; a fresh, unspent,
unexpired **human** confirmation must exist for that exact fingerprint; the provider must
re-assert as simulated; and Classroom's own read-back must still agree, short-circuiting
to `ALREADY_SUBMITTED` rather than sending twice. The confirmation is a *second* decision
— 7C's approval does not supply it — and the classifier demands the user name the act
("submit it"), because a bare "yes" is not consent to something irreversible.

Two real capabilities landed. **Personal Drive staging** writes for real, under three
independent locks: the `drive.file` scope (app-created files only), a five-method API
with no sharing or permissions surface, and a service that resolves the `personal`
account role and **never falls back** to the college account. **Mock Classroom
submission** exercises the whole path in process.

The exact claim, and no more: *submission workflow and safety boundary are implemented
and verified against a mock Classroom provider; real Classroom submission remains
intentionally disabled.* `turnIn`, `modifyAttachments` and `reclaim` appear nowhere in
the codebase, and the Classroom scopes are still read-only.

---

## Phase 7E — real Classroom submission

*Goal: the thing this project was started for.*

The architecture exists and is tested; what is missing is the live adapter, the
`classroom.coursework.me` write scope, and — the part that cannot be rushed — a safe way
to test a turn-in against a real course. **Not built**, deliberately: the live provider
name is reserved and refused by the registry, so nothing can drift into it by accident.

Exit criterion: it drafts something you would have written, you read it, you change two
things, and you tell it to submit — and you are not nervous while you do.

---

## Phase 8A — intent classification and the dispatch layer ✅

*Goal: make the conductor actually conduct.*

**Done.** See [architecture.md](architecture.md#the-conductor-one-route-decision-per-turn).

Phases 6A and 6B built a model router and a verified planner, both keyed off one
deterministic classifier. Against the real 66-tool registry that classifier had quietly
stopped discriminating — `AgentLoop` always passes every tool schema, the classifier
treated "tools were offered" as "this is tool work", and so "how's it going?", "what's
due this week?" and "find the project, run the tests, and fix the failures" all became
the same `tool_use`. The router ranked every turn on one family; the planner, gated on a
narrow keyword list, almost never fired.

`core/agent/route.py` now makes one explicit decision per utterance —
`CASUAL` / `DIRECT_TOOL` / `PLANNED_TASK` / `ASSIGNMENT` — from the user's words, never
from the tool list. `classify` reads intent off the utterance; tool availability feeds
only `Requirements`. Planner activation is structural (an explicit sequence, ≥3
operations, a produce-then-verify shape, cross-domain steps) rather than keyword-gated.
The decision rides on `AgentResult.route`, logs on every turn, and `jarvis route "…"`
prints it. The route is control flow only — it imports no executor and no broker, and
cannot approve or run anything.

No new planner, executor, permission system, or model-selection mechanism: the existing
Phase 6/7 machinery is what each route hands off to. 262 new tests, including a 47-case
route corpus checked with no tools, representative tools, and the full real registry.

---

## Phase 8B — persistent tasks and observability ✅

*Goal: make a planned task durable without making it more powerful.*

**Done.** See [tasks.md](tasks.md#persistence-and-restart-phase-8b).

8A made the planner reachable; a planned task can now run for minutes across several
CONFIRM prompts. Two gaps followed. It was **ephemeral** — a crash lost every trace of
what had already happened — and it was **invisible**, starting, going quiet, and
eventually producing an answer with nothing in between.

Migration 8 adds `tasks` and `task_steps`. `TaskStore` writes the task and its steps as
one atomic unit at every lifecycle boundary; `TaskService.resume()` reconstructs an
interrupted task in a fresh process and hands it to the *same* `TaskRunner`. Finished
steps are never re-selected, so completed work is not re-done. A step that was mid-flight
is resolved conservatively — a read is repeated, a consequential call is judged from the
evidence already on disk and **never repeated**, and an unconfirmable one makes the task
`INCONCLUSIVE`. Budgets (`model_calls`, `recovery_attempts`, step `attempts`) are
persisted, so a restart is not a free retry. `USER_DENIED` stays denied.

`TaskRunner` now publishes `TaskStarted / TaskStepStarted / TaskStepCompleted /
TaskFinished` to the bus it always accepted — persist before publish, so an observer
never sees an outcome that was not recorded, and a raising subscriber cannot touch
execution. `jarvis task status` reads the database and works after a restart; `jarvis
task resume` continues an interrupted task; the desktop shows step progress.

What is persisted is resumption state, never authority: no facts (raw tool output), no
model identity (task state stays provider-neutral), and a persisted plan cannot
manufacture an approval. No new runner, executor, permission system or approval
mechanism. 25 new tests, the restart ones using two real `MemoryStore` instances on one
file.

---

## Phase 8C — the task capability contract ✅

*Goal: let the planner propose useful actions while making its authority explicit.*

**Done.** See [tasks.md](tasks.md#the-task-capability-contract-phase-8c).

8A made the planner reachable and 8B made its tasks durable. The next limit was that the
planner was hard-coded never to plan a write — so "find the failing test and fix it" was
unplannable, and the assignment workbench was being told to plan writes and to plan no
writes in the same breath.

A `TaskContract` — a frozen set of capabilities, an optional workspace, nothing else —
now says what one task may **propose**. Each tool declares its capability as a class
attribute (all 66 annotated; the default grants nothing), the planner's instructions are
derived from the contract, and a plan naming a forbidden tool is marked BLOCKED.

The enforcement seam is deliberately *not* the plan. `expected_tools` was always
advisory — a step is handed every tool schema and may name any of them — so the check
runs on each call immediately before `ToolExecutor.execute`. Schema filtering sits on top
of it as ergonomics.

It only narrows, and it is not approval: a contract permitting `WRITE_FILES` leaves
`edit_file` at CONFIRM, the broker still asks, and a denial still ends the task. It fails
closed everywhere — no contract means read-only, an undeclared tool is refused, an
unreadable stored row narrows, a workspace that will not resolve in the sandbox blocks
the contract outright. It is frozen once execution begins: the planner, recovery, tool
output, an assignment brief and a reloaded row all cannot change it, asserted
structurally. Migration 9 persists it so a resume keeps exactly the remit it started
with.

No new permission system, approval system or executor. 56 new tests, including the ten
adversarial escalation cases and four end-to-end flows through the real gate.

---

## Things deliberately not planned

- **Running it as a background service.** Interesting later; right now a thing that can
  control your computer should not start without you noticing.
- **Multi-user or remote access.** Every assumption in this codebase is single-user,
  single-machine.
- **Fine-tuning a model.** No GPU, and the failure mode of an agent is rarely that the
  model is not good enough at your particular phrasing.
- **A GUI.** The CLI is honest about what is happening. A GUI would come after Phase 4,
  if at all.
