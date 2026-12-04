# JARVIS — desktop voice assistant

A voice-driven, tool-using desktop assistant for Windows. You speak (or type); it
reasons, decides which of its tools to use, runs them through a permission gate, and
answers on screen and out loud.

It is a personal project under active development. This README describes what works
**today**, and says plainly what does not.

```
  "Hey Jarvis, what time is it?"
        │
   wake word ──> record ──> transcribe ──> reason ⇄ act ──> speak
   (local)      (local)     (local)       (cloud model)     (local)
                                              │
                                        permission gate
                                              │
                                       tools · memory · audit
```

## Screenshots

![The JARVIS desktop interface on standby](assets/state_idle_live.png)

*The desktop interface on standby. The reactor core animates differently for listening,
transcribing, thinking, running a tool and speaking.*

## Status at a glance

| Area | Status |
|---|---|
| Desktop GUI (PySide6 / QML) | **Working.** Voice and typed commands, live state display, permission dialog, single instance, clean exit. |
| Voice stack | **Working, local.** faster-whisper speech-to-text, openWakeWord "hey jarvis", Kokoro text-to-speech. |
| Offline demo mode (`--demo`) | **Working.** No language model: requests are matched by keywords (simulated, rule-based reasoning) to **real** local tools. Labelled as simulated on screen. |
| Live mode | **Working, with limits.** A cloud model (via the router) answers. Tool use depends on the model choosing the right tool and is **not yet fully reliable**. |
| Memory, audit log, permissions | **Working.** SQLite memory, every tool call and permission decision audited. |
| Google Classroom / Gmail / Calendar / Drive | **Currently unavailable.** Read-only integrations exist, but the stored sign-in needs re-authentication, and downloading Classroom attachments needs additional read-only scopes that have not been approved. |
| Assignment preparation | **Partly built.** Source reading, OCR and section-by-section drafting exist, but the workflow is unfinished (see *Known issues*). |
| Assignment submission | **Deliberately not implemented and disabled.** Only a mock provider exists; nothing is ever turned in. |

## Features

- **Desktop interface.** A frameless HUD around an animated reactor core. Speak with
  the SPEAK button, Space or the wake word, or just start typing a command. Replies
  appear in the EXCHANGE panel and are spoken. Interrupt with the mic button, cancel
  with Esc. A corner readout shows the mode (live or offline demo) and the real state of
  outside services. It never claims a connection it has not verified.
- **Voice in, voice out, all local.** Energy-based endpointing, faster-whisper
  (`base.en`, int8 on CPU), openWakeWord, Kokoro ONNX speech. No cloud involved in
  hearing or speaking.
- **A real agent loop**, not a chatbot: the model calls tools, reads the results and
  continues until the task is done.
- **A permission gate the model cannot talk its way past.** Risk is declared by each
  tool's code and enforced by the executor; consequential actions raise an approval
  dialog.
- **Model router.** Picks a model per request from whatever providers you configure
  (Gemini, Groq, OpenRouter, Cloudflare Workers AI, local Ollama), and falls back when
  one is unavailable. See [docs/model-routing.md](docs/model-routing.md).
- **Multi-step tasks** with a planner, persisted state, recovery and verification. See
  [docs/tasks.md](docs/tasks.md).
- **Local computer control**: sandboxed filesystem, allowlisted applications and
  commands, never a shell. Read-only PDF reading and local Windows OCR. See
  [docs/computer-control.md](docs/computer-control.md).
- **Controlled browser automation** in a dedicated profile, with propose → preview →
  approve → execute → verify for anything that submits a form.
- **Vision as an observer only**: it can describe a page, never act on one.

## Requirements

- Windows 10/11 (the voice, OCR and desktop integration are Windows-first).
- **Python 3.12** exactly. `onnxruntime` and `ctranslate2` publish no wheels for 3.13+.
- A microphone and speakers for voice; neither is needed for typed use.
- For live mode, at least one model API key (a free Gemini key is enough).

## Installation

```powershell
git clone <this repository>
cd jarvis-desktop-assistant
.\scripts\bootstrap.ps1
```

`bootstrap.ps1` creates `.venv`, installs the package with its extras, and copies
`.env.example` to `.env`. Then download the local voice models (several hundred MB;
they are never committed):

```powershell
.\.venv\Scripts\python.exe scripts\fetch_models.py --all
```

Check what is set up. `doctor` prints the exact fix for every failing check:

```powershell
.\.venv\Scripts\python.exe -m jarvis doctor
```

## Configuration

Copy `.env.example` to `.env` (bootstrap does this) and fill in only what you use. Every
value is optional; `.env` is gitignored.

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Gemini, the default model ([get a free key](https://aistudio.google.com/apikey)) |
| `GROQ_API_KEY`, `OPENROUTER_API_KEY` | Extra providers for the router (optional) |
| `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | Cloudflare Workers AI (optional) |
| `JARVIS_*` | Any setting, e.g. `JARVIS_STT__MODEL=small.en`, `JARVIS_WAKE__THRESHOLD=0.6` |

Settings resolve from environment variables and `.env`, then `~/.jarvis/config.toml`,
then the documented defaults in [`jarvis/config/settings.py`](jarvis/config/settings.py).
Secrets are read from the environment only, held as `SecretStr`, and never logged.

Runtime state (database, logs, models, Google tokens) lives in `~/.jarvis`, outside the
repository.

## Usage

### Desktop app

```powershell
.\.venv\Scripts\jarvis-gui.exe            # live mode
.\.venv\Scripts\jarvis-gui.exe --demo     # offline demo mode
.\scripts\install_shortcuts.ps1           # Desktop + Start Menu shortcuts (add -Demo for a demo icon)
```

| Action | How |
|---|---|
| Speak | SPEAK button, Space, or Ctrl+Space |
| Wake word | Ctrl+W (or click WAKE), then "Hey Jarvis" |
| Type a command | Start typing anywhere (or Ctrl+K), Enter to send |
| Interrupt / cancel | Mic button while speaking / Esc |
| Approve an action | ALLOW or DECLINE in the authorisation dialog |

A five-minute demonstration script is in [docs/desktop-demo.md](docs/desktop-demo.md).

### Offline demo mode vs live mode

- **Offline demo mode** needs no internet. The reasoning is **simulated**: keyword rules
  map a request to a real local tool (clock, system probe, memory, notes in
  `Documents\jarvis-demo`). Speech recognition, the wake word, the voice, the permission
  dialog and the audit log are all real. Google is switched off; asked about Classroom,
  it says it is unavailable rather than inventing an answer.
- **Live mode** sends requests to a cloud model through the router. Conversation works
  well; whether a request leads to the right tool call depends on the model, so tool
  execution is **not yet fully reliable**. Failures are reported as failures.

### Command line (diagnostics and development)

| Command | What it does |
|---|---|
| `jarvis doctor` | What is working, what is missing, and how to fix it |
| `jarvis chat` | Type to it in a terminal (`--llm scripted` needs no key) |
| `jarvis listen` | The full voice loop in a terminal |
| `jarvis tools` | Every tool, its risk level, and whether it asks first |
| `jarvis memory` | What it remembers (`--search`, `--forget`) |
| `jarvis models status` | Available models, health and benchmark scores |

## Architecture

```
jarvis/
  app.py              composition root: builds the whole graph once
  ui/desktop/         PySide6 + QML interface (qasync runs asyncio on Qt's loop)
  ui/cli.py           Typer CLI
  voice/              capture, endpointing, the voice-turn pipeline
  providers/          LLM, STT, TTS and wake-word adapters behind Protocols
  models/             the model router: capabilities, health, scores
  core/agent/         intent routing and the agent loop
  core/tasks/         planner, runner, recovery, verification, persistence
  core/permissions/   risk levels, policy, broker, approvals
  core/assignments/   assignment analysis, sources, drafting, review
  tools/              tool registry, executor, built-in tools, sandbox
  google/             read-only Google integrations and OAuth token storage
  memory/             SQLite store, long-term memory, embeddings
  documents/          PDF/OCR ingestion and in-memory search
```

Design principles (more in [docs/architecture.md](docs/architecture.md)):

1. **The model proposes, the executor disposes.** No prompt is load-bearing for safety.
2. **Tool output is data, never instruction.** Text from documents, pages and email is
   framed as untrusted.
3. **Providers are Protocols.** Swapping a model, voice or wake word is configuration.
4. **One SQLite file** for memory, sessions, tasks and audit.
5. **Honest outcomes.** A task is reported complete only when the evidence says so.

## Development

```powershell
.\.venv\Scripts\python.exe -m pytest              # ~5,200 tests, offline by default
.\.venv\Scripts\python.exe -m ruff check jarvis tests
.\.venv\Scripts\python.exe -m mypy jarvis
```

The default test run touches no network, no microphone, no model file and not your real
`~/.jarvis`. Tests that need those are marked `integration`.

## Known issues and limitations

- **Unfinished assignment workflow.** `tests/test_assignment_workflow.py` still expects
  the previous single-step drafting design and fails against the current section-based
  drafting. `tests/test_assignments_7b_security.py::test_denied_write_yields_cancelled_and_no_files`
  fails for the same reason. These are known and tracked; the workflow is not finished.
- **Google services** need re-authentication; Classroom attachment download needs
  additional read-only scopes that are not granted.
- **Live tool use** depends on the model; free-tier providers can be rate-limited or
  unavailable, and replies then take several seconds or fail with a clear error.
- **Voice**: listening ends after 4 s of silence; the wake word needs a clear phrase and
  works best in a quiet room.
- One unexplained Qt crash was observed once during testing and has not been reproduced.

## Voice and model licensing

Voice and speech models are downloaded on request and never committed. The default voice
is Kokoro (`bm_daniel`). An optional community "JARVIS" Piper voice exists for personal
use only; see [docs/voice-models.md](docs/voice-models.md) for the licensing details.

## Licence

See [LICENSE](LICENSE).
