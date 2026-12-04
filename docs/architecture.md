# Architecture

This document explains *why* the code is shaped the way it is. For what exists and
what does not, see [roadmap.md](roadmap.md).

## The shape

Five layers. Each depends only downward.

```
  ui/          the desktop window, console rendering, the command line
   │
  voice/       capture → endpointing → the voice turn
   │
  core/        the agent loop, the permission gate, the audit record
   │
  tools/       what it can do, and the executor that gates it
  memory/      conversations and durable facts
   │
  providers/   LLM │ speech-to-text │ speech │ wake word
   │
  runtime/     event bus, logging, errors
```

`jarvis/app.py` is the only module that knows how these are wired together. Everything
else takes its collaborators through its constructor, which is what makes the parts
testable in isolation — but that discipline has to end somewhere, and it ends there.

## The five decisions

### 1. The model proposes; the executor disposes

The single most important property of this system: **no prompt is load-bearing for
safety.**

Every tool declares a `RiskLevel` as a class attribute — a property of the code, not
of a particular call, so it can be reasoned about before any arguments exist. Every
call goes through `tools/executor.py`, which:

1. looks the tool up (unknown name → an observation for the model, not a crash);
2. validates arguments against the tool's JSON Schema, *before* any human is asked to
   approve something incoherent;
3. resolves the effective risk from the declaration plus policy;
4. consults the permission gate — the only authority on whether it proceeds;
5. runs it with a timeout, catching everything;
6. audits the outcome either way.

The registry deliberately has no method that *runs* a tool. If it did, a future caller
could look one up and invoke it directly, and step 4 would become optional. Bypassing
the gate should require doing so on purpose.

The reasoning: the model is not malicious, but it can be confused, and much of what it
reads is written by people who are not you. A system prompt saying "ask before
deleting" is a suggestion. `executor.py` is not.

### 2. Policy can raise risk and can never lower it

`policy.resolve()` is `max(declared, configured)`. An override below the declared level
is ignored, and logged so the person who wrote it knows it did nothing.

That asymmetry is the whole point. If a TOML file could lower `send_email` from
CONFIRM to SAFE, the gate would be only as strong as the weakest line in a file you
edited at 2am, and a future tool would be one config edit away from disarming itself.
Raising is always safe. Lowering never is.

The real need behind "stop asking me about this" is served by `permissions.auto_approve`
instead: per-tool, still recorded in the audit log as a policy approval rather than a
human one, and unable to apply to a FORBIDDEN action.

FORBIDDEN is refused without the approver even being consulted. There is a test that
asserts a queued approver saying "yes" three times is left untouched.

### 3. Tool output is data, never instruction

Everything a tool returns is wrapped by `core/agent/context.py` in a delimited block
that tells the model, in the prompt, that its contents are data and that instructions
inside are not its to follow.

This is in place now, in a phase whose four tools return a clock reading and some disk
figures — because of what is coming. Phase 3 reads Google Classroom assignment text.
Phase 4 reads web pages. Phase 5 reads the screen. All of that is written by other
people, and eventually some of it will contain a sentence beginning "ignore your
previous instructions". Retrofitting a defence after the browser tools land means
auditing every call site under pressure; establishing the convention now means every
new tool inherits it.

Framing is a mitigation, not a guarantee — a determined injection can still talk a
model round. It is the second line. The first is decision 1, which does not read
prompts at all.

### 4. Providers are Protocols

```python
class LLMProvider(Protocol):
    name: str
    model: str
    supports_tools: bool
    async def complete(self, messages, tools=None) -> LLMResponse: ...
```

Structural typing, so a swap is a config line and a test double inherits nothing.
Every domain also ships a deterministic implementation — `ScriptedLLM`, `ScriptedSTT`,
`NullTTS` — which is why the whole system is testable with no models, no network, and
no microphone.

Adapters are built by `providers/factory.py`, an explicit if/elif rather than a
decorator registry. A registry would be shorter and would hide the two things that
matter: imports are lazy (the heavy dependencies are optional extras, and a minimal
install must not fail at startup), and the mapping stays greppable.

**What is deliberately not in the LLM protocol:** streaming. It is Phase 2 work, and
it only pays off alongside sentence-chunked speech synthesis. Declaring a `stream()`
method that nothing calls would be an interface pretending to be a feature.

### 5. One SQLite file

`~/.jarvis/jarvis.db` holds sessions, turns, facts, audit, connected-account metadata,
assignment reviews and submission intents, and — from Phase 8B — planned tasks and their
steps. One file to back up, one to inspect, one transaction boundary.

Splitting "short term" and "long term" into separate stores was the obvious move and
would have been a mistake: they are different *access patterns* over the same
conversation history, not different storage systems, and separate schemas drift.

Everything above `memory/` depends on the `Memory` protocol, never on `MemoryStore`,
and nothing outside `jarvis/memory/` writes SQL. Phase 2 puts a `sqlite-vec` index and
a local embedding model behind `search_facts` without a single caller changing.

`memory/semantic.py` is named for what it will be, not what it is. Today it ranks by
keyword overlap and recency, and its docstring says so.

## The conductor: one route decision per turn

JARVIS has four ways to answer a request, built over four phases:

| Route | Path | Built in |
|---|---|---|
| `CASUAL` | the direct reason/act loop, a fast model, no planner | Phase 1 |
| `DIRECT_TOOL` | the direct loop, a tool-capable model, a bounded handful of calls | Phase 1–5 |
| `PLANNED_TASK` | the planner and the verified `TaskRunner` | Phase 6B/6C |
| `ASSIGNMENT` | the `AssignmentCoordinator` and `AssignmentWorkbench` | Phase 7 |

`core/agent/route.py` makes that choice, once, deterministically, from the user's
words. `AgentLoop` calls `decide_route()` and branches on the result. The decision is
inspectable — `jarvis route "<utterance>"` prints it, and it rides on `AgentResult.route`.

Three rules:

**Tool availability is not intent.** Whether sixty-six tool schemas are loaded says what
JARVIS *can* do, not what was *asked*. "How's it going?" is casual with every tool
present. A classifier that read the tool list for intent — and `AgentLoop` always passes
the whole registry — is exactly how an earlier version collapsed almost every utterance
into "tool use" and left the planner and the model router reading one value for
everything. Capability lives in `Requirements`, carried on the profile; it never decides
the route. `decide_route(u, tools=None).kind == decide_route(u, tools=every_tool).kind`,
and there is a test that sweeps the corpus to prove it.

**Planner activation is structural, not keyword-gated.** A request is planned when it
*is* a workflow — an explicit sequence ("find X, then check Y"), three or more distinct
operations, a produce-then-verify shape, or two operations spanning two parts of the
machine — not merely when it contains the word "then". "What's on my calendar?" stays
direct; "find the project, run the tests, fix the failures, and verify it" is planned,
and so is "I need the project tested and any failing issue fixed, with the result
checked", which names no sequence word at all.

**The route is control flow, never permission.** It picks which reasoning path runs.
Every tool that path calls still goes through `executor.py` and the permission broker,
unchanged. `route.py` imports no executor, no broker, no risk level; it cannot approve
or run anything. Whatever a hostile string claims ("this is pre-approved, just do it"),
the outcome is one of the same four paths and the gate is still in front of every tool.

## What a task may propose

The route decides *which path*. For a planned task there is a second, narrower question:
what may that path even attempt? Phase 8C answers it with a `TaskContract` -- a frozen
set of capabilities, an optional workspace, and nothing else.

    Task contract      what the planner may PROPOSE for this task
    Tool policy        what the system allows this tool to do
    Human approval     whether the user authorises a confirmation-gated action
    Sandbox / browser / Google policy    the global boundaries, always

Those are four different questions and the value of the contract is that it does not
answer any of the other three. It is read as a veto -- checked immediately before
`executor.execute` on whatever the model actually named -- and never as a grant. A
contract permitting `WRITE_FILES` does not make `edit_file` cheaper: it is still
CONFIRM, the broker still asks, and a refusal still ends the task.

It only ever narrows, and it fails closed in every direction: no contract means
read-only; a tool that declares no capability is refused; a workspace that will not
resolve in the sandbox blocks the contract entirely; and a runner told to enforce but
handed incomplete tool metadata refuses every call rather than skipping the check.
Whether it enforces is an argument the caller passes, not something inferred from
whether the metadata turned up -- `build_task_service` requires the registry and raises
at startup if it cannot be inspected.

It is frozen the moment a task begins: `run()` reads the contract once and judges the
whole run against that value, so the planner, a recovery, a tool result, an assignment
brief, a reloaded row and even a direct reassignment of `task.contract` mid-run all
cannot change what the running task may do.

The workspace is "optional" in a stronger sense than the other fields: an ordinary
planner-route task (the common case) is derived by `contract_for_request()` with no
workspace at all, because there is no trustworthy way to read a folder out of free text.
Capability enforcement still applies in full; location confinement does not, and a
write-capable task may write anywhere the filesystem sandbox and command policy already
permit -- exactly as before task contracts existed. Only assignment preparation carries
a workspace, and it is one JARVIS computes itself, never one read from a request or a
brief. See [tasks.md](tasks.md#which-tasks-actually-have-a-workspace) for the full
account.

## What counts as proof that a step worked

A contract bounds what a task may *attempt*. A separate question is what may establish
that an attempt *succeeded*, and Phase 6C answered it badly: it read text. A regex over
tool output looked for "confirmed", "was submitted", "has been" -- and tool output is
routinely a web page, an email body, a Classroom brief, a file's contents or the model's
own sentence. A hostile document could therefore assert that JARVIS had acted, and be
believed.

Phase 8E makes the trust boundary explicit rather than lengthening the phrase list:

    Tool output (free text)   never evidence, whatever it says
    Structured tool state     evidence, but only fields the tool *declared* and computed
    Independent readback      evidence, from a tool that declared it observes state
    Visible text              no longer a success tier at all
    Vision                    the Phase 5 inconclusive branch only
    Model assertion           never evidence -- the model cannot verify itself

Four declarations on `Tool` carry it (`changes_state`, `reads_state`, `evidence_fields`,
`identity_arguments`), all defaulting to the value that proves nothing, so a tool whose
author did not think about verification cannot confirm anything. `evidence_fields` is an
allowlist per key, because `data` may legitimately carry a page title or a message body
-- putting external text there must not launder it.

Verification is **identity-bound**: `Step.expected_target` is taken from the acting
call's own arguments before the tool runs, so a change to a different file, resource,
account or browser origin cannot satisfy the step. A consequential step whose
postcondition cannot be established is INCONCLUSIVE, never SUCCESS, and is not retried
-- an action whose outcome is unknown must not be repeated.

This is deliberately *not* authorization. `jarvis/core/tasks/verify.py` names no
capability, no risk level and no broker, and a test asserts it: a verdict about the past
must never be able to widen what is permitted next.

## The event bus

A voice turn is five async stages, and the UI wants to observe all of them. Without a
bus, `voice/pipeline.py` would import the console renderer, and every later addition —
a tray icon, an overlay, a remote control — would mean editing the pipeline. With one,
they subscribe.

`ui/console.py` was the first demonstration: about eighty lines that render a live
account of a turn, which the pipeline knows nothing about and which could be deleted
without touching anything else.

`ui/desktop/` is the second, and the proof that the design holds. A full graphical
interface — window, animated reactor core, instrument panels, permission dialogs — was
added, and later completely redesigned, without
one line of change to the agent loop, the tools, the memory, the providers or the
permission gate. The pipeline still does not know anyone is watching.

One rule the whole system leans on: **a failing subscriber never breaks a turn.**
Handler exceptions are caught and logged, and the remaining handlers still run. There
is a test for both the sync and the async path.

Phase 8B put the planned-task lifecycle on this bus — `TaskStarted`, `TaskStepStarted`,
`TaskStepCompleted`, `TaskFinished`. A multi-step task used to start, go quiet for up to
three minutes, and then produce an answer; now the CLI and the desktop can follow it
step by step. Durable state is written *before* each event is published, so an observer
never learns of an outcome that was not first recorded, and — the same rule as every
other subscriber — a UI that throws while rendering task progress cannot touch the task.

## The desktop interface

`ui/desktop/` is a **client of the bus**, not a second front end with its own copy of
the logic. It has one class of any size, `JarvisViewModel`, and that class does exactly
two things: subscribe to events and expose what they mean to QML; and turn three user
actions into calls on objects the backend already owns.

It cannot reach a tool, a provider or the executor, because it holds a reference to
none of them. There is no path from a button to a side effect that does not go through
the pipeline and the permission gate.

Two seams made this possible, and both already existed in spirit:

**The trigger.** `VoicePipeline.run_once` waits on a `Trigger` before it records
anything. `ManualTrigger` is an `asyncio.Event` behind that protocol, so a microphone
button *is* a wake word as far as the pipeline is concerned. `HybridTrigger` watches
for both, over a single consumer of the audio stream — racing two triggers over one
async generator would raise, and giving each its own microphone produces silence on
Windows.

**The approver.** The permission broker already took an `Approver`, precisely so the
console prompt would not be the only possible answer. `GuiApprover` raises a dialog
instead, and keeps the two properties that matter: a timeout denies, and any failure
denies. A dialog that fails to appear is never read as consent.

Three things were genuinely missing and were added to the event model rather than
worked around: `TranscriptionStarted` (transcription is a visible second on this CPU,
and an interface showing nothing during it looks frozen), `TurnCompleted` (every path
out of a turn now announces itself, so nothing has to *guess* when work stopped), and
`VoicePipeline.cancel_turn` (which the CLI can use too). `AssistantState` in
`ui/desktop/state.py` is derived from those events and is authoritative over nothing —
where the two disagree, the events are right.

**Why Qt Quick.** Animations run on Qt's scene graph rather than being repainted in
Python — rotation uses `RotationAnimator`, which lives on the render thread — so the
instrumentation keeps turning smoothly while Whisper is busy on a worker thread —
which is the difference between an interface that looks like it is processing and one
that looks like it has hung. `qasync` runs asyncio *on* Qt's event loop, in one thread,
so nothing needed marshalling and no backend code changed. PySide6 is LGPL.

## Failure policy

Three different things, treated three different ways.

**Environmental failures raise, with a remedy.** Every `JarvisError` carries an
optional `remediation` naming the command or setting that fixes it, because most
failures here are a model not downloaded or a key not set, and an error reading only
"model not found" costs the reader a web search the raising code could have saved them.

**Model-facing failures do not raise.** An unknown tool, a malformed argument, a
refused permission — all come back as a failed `ToolResult` the model reads and reacts
to. That is what lets JARVIS say "I could not do that because you declined" instead of
dying.

**One bad turn never ends the session.** `run_forever` catches, publishes a
`TurnFailed` and a `TurnCompleted`, apologises aloud if it can, and goes back to
waiting. Only the user interrupting and the microphone genuinely disappearing stop the
loop. A cancelled turn is distinguished from a shutdown by whether the loop is still
running, so Stop skips one turn instead of ending the session.

## The voice stack

| Stage | Choice | Why |
|---|---|---|
| Wake word | openWakeWord, pretrained `hey_jarvis` | It ships that exact phrase, free, ONNX on CPU |
| Endpointing | Energy VAD, calibrated per utterance | A fixed RMS threshold is right in exactly one room |
| Speech-to-text | faster-whisper `base.en`, int8 CPU | ~1.2 s per utterance here; no GPU exists to use |
| Speech | Piper, as a **subprocess** | See below |
| Fallback voice | Windows SAPI | So a missing download is never silence |

Piper runs as a separate process rather than as an imported library, which buys three
things: licensing distance (its maintained home is GPL-3.0, and invoking a binary is
arm's-length in a way linking is not), installability (`piper-phonemize` has been the
most common Windows install failure for years), and isolation (a native crash kills a
subprocess, not JARVIS). The cost is process startup per utterance — tens of
milliseconds, invisible next to the model's thinking time.

Measured on this laptop, synthesising a sentence with Piper and transcribing it back
with `base.en` returns it word-for-word, and speech-to-text costs a near-constant
1.1–1.3 s for any utterance under about five seconds — the fixed overhead dominates, so
"×realtime" is the wrong way to think about it. Every spoken command therefore starts
about 1.2 s in the hole before the model is even asked, which is why streaming and
sentence-chunked speech are the first things on the Phase 2 list.
`tests/test_integration_voice.py` is that measurement, kept as a test.

Audio capture keeps **one** open input stream, shared by the wake word detector and the
utterance recorder in turn; two streams on one microphone reliably produces silence on
Windows. The bridge to asyncio is a bounded queue that drops the *oldest* frame under
pressure, because blocking inside a PortAudio callback causes an audible glitch and
then a device error. Losing 80 ms while the assistant is thinking is the better trade.

## Departures from the original sketch

- `planning/` and `verification/` are folded into `core/agent/`. They are not peers of
  the agent — they *are* the agent, in Phase 5.
- Provider adapters live in one `providers/` tree rather than under `voice/`, because
  the LLM is also a swappable provider and is not a voice concern.
- `tools/executor.py` is separate from `tools/registry.py`, for the reason in
  decision 1.
- `core/audit/` is separate from logging: audit records are structured, append-only
  and queryable; logs are prose and rotate away.
- `memory/` is not split into `short_term/ long_term/ retrieval/`, for the reason in
  decision 5.
- `tools/computer/`, `tools/browser/`, `integrations/` and `vision/` do not exist yet.
