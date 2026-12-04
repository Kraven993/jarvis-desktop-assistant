"""All configuration, in one typed tree.

Three layers, highest priority first:

  1. environment variables (and ``.env``) -- ``JARVIS_LLM__PROVIDER=ollama``
  2. ``~/.jarvis/config.toml`` -- your durable preferences, if you make one
  3. the defaults declared below

Defaults live in the models rather than a shipped TOML file, so a default and its type
and the comment justifying it are the same three lines. There is no second file to
drift out of sync.

Secrets are read from the environment only and are never written to the TOML. They are
``SecretStr``, so an accidental ``print(settings)`` or a log line cannot leak a key.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field, SecretStr
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

from jarvis.core.permissions.risk import RiskLevel


def default_home() -> Path:
    """Where runtime state lives: database, logs, models, config.

    Honours ``JARVIS_HOME`` so tests (and a portable install on a USB stick) can put
    it somewhere else without touching the user's real state.
    """
    override = os.environ.get("JARVIS_HOME")
    return Path(override).expanduser() if override else Path.home() / ".jarvis"


# --- sections --------------------------------------------------------------
# These are plain ``BaseModel``, not ``BaseSettings``. That distinction matters: a
# nested BaseSettings reads the environment on its own account, so ``PathSettings.home``
# would be populated from a bare ``HOME`` variable -- which exists in Git Bash, WSL and
# most CI runners -- and would silently redirect the database, the logs and the models
# to somewhere nobody chose. Only the root Settings talks to the environment, through
# the JARVIS_ prefix.


class PathSettings(BaseModel):
    home: Path = Field(default_factory=default_home)

    @property
    def db_path(self) -> Path:
        return self.home / "jarvis.db"

    @property
    def log_dir(self) -> Path:
        return self.home / "logs"

    @property
    def models_dir(self) -> Path:
        return self.home / "models"

    @property
    def audit_path(self) -> Path:
        """JSONL mirror of the audit table -- greppable, and survives a corrupt DB."""
        return self.home / "audit.jsonl"

    @property
    def browser_dir(self) -> Path:
        """Everything the controlled browser owns. Denied to the filesystem tools.

        The profile beneath it holds cookies and session storage for any site the user
        signs into by hand -- which is exactly the material a `read_file` call must
        never be able to reach.
        """
        return self.home / "browser"

    @property
    def browser_profile_dir(self) -> Path:
        """JARVIS's own Chromium profile. Never the user's real Chrome profile."""
        return self.browser_dir / "profile"

    @property
    def browser_downloads_dir(self) -> Path:
        return self.browser_dir / "downloads"

    @property
    def browser_screenshots_dir(self) -> Path:
        return self.browser_dir / "screenshots"

    @property
    def google_dir(self) -> Path:
        """Where Google OAuth tokens live. Outside the repository, per account.

        Encrypted at rest on Windows (DPAPI, bound to the signed-in user); see
        ``jarvis.google.tokenstore``.
        """
        return self.home / "google"


class LoggingSettings(BaseModel):
    level: str = "INFO"


class LLMSettings(BaseModel):
    provider: Literal["gemini", "ollama", "scripted"] = "gemini"
    model: str = "gemini-flash-latest"
    temperature: float = 0.4  # Low: this is an assistant taking actions, not a poet.
    max_output_tokens: int = 1536
    ollama_host: str = "http://127.0.0.1:11434"
    # Generous, because a 7B model on this CPU genuinely takes this long to answer.
    request_timeout_s: float = 120.0


class ProviderSettings(BaseModel):
    """One remote LLM provider's non-secret configuration.

    Keys are not here. They live on the root ``Settings`` under conventional names
    (``GROQ_API_KEY`` and friends), the same arrangement ``GEMINI_API_KEY`` has always
    used -- credentials come from the environment and are never written to config.toml.
    """

    enabled: bool = True
    #: Override the API base. Present for self-hosted gateways and for pinning a
    #: provider to a specific region; empty means the adapter's own default.
    base_url: str = ""
    #: Models this provider may be used for, as bare model ids. Empty means "whatever
    #: discovery finds", which is the intended mode -- a pinned list goes stale.
    models: list[str] = Field(default_factory=list)
    #: Per-provider request timeout. Zero falls back to `llm.request_timeout_s`.
    timeout_s: float = 0.0


class PlannerSettings(BaseModel):
    """Multi-step task planning. Bounded everywhere, and off the path for simple talk.

    Every limit here exists because an unbounded planner is the thing this phase was
    explicitly asked not to build. They are configuration rather than constants so a
    slow provider or a tighter quota can be accommodated without editing code.
    """

    enabled: bool = True
    #: Ceiling on plan length. Four covers Classroom -> Calendar -> Drive -> answer,
    #: which is the longest workflow Phase 6B is meant to handle.
    max_steps: int = 4
    #: Total tool calls across a whole task, not per step. The agent loop's own
    #: `agent.max_iterations` still bounds each step on top of this.
    max_tool_calls: int = 12
    #: How many times a plan may be revised when reality differs from it. Two is enough
    #: for "that search found nothing, try the other phrasing" without becoming a loop.
    max_replans: int = 2
    #: Wall-clock ceiling for one task. A task that has run this long has stopped being
    #: a conversation.
    max_seconds: float = 180.0
    #: Model calls allowed within a single step before it must produce an answer.
    step_iterations: int = 4
    #: Seconds allowed for the planning call itself.
    plan_timeout_s: float = 60.0
    #: Tell the user a plan is running. Off: JARVIS answering a question should not
    #: narrate its own machinery unless asked.
    announce: bool = False

    # --- Phase 6C: bounded recovery + verification ---
    #: Recovery attempts across a whole task. A recovery is one bounded alternative to a
    #: step that failed, emptied, or could not be verified. Two is enough to try a
    #: broader query and then give up; more is a loop wearing a different hat.
    max_recovery_attempts: int = 2
    #: Attempts for any single step, counting the first run plus its recoveries.
    max_step_attempts: int = 2
    #: Total model calls across a task -- planning, every step iteration, every recovery
    #: proposal, verification re-checks and the final summary. The hard ceiling that
    #: makes an unbounded recovery loop impossible even if every other limit is raised.
    max_model_calls: int = 24
    #: Run deterministic verification after each step and record the evidence. Cheap
    #: (no model call for the deterministic pass); off only for debugging.
    verify_steps: bool = True


class RouterSettings(BaseModel):
    """How JARVIS picks a model.

    The user is not expected to set any of this. The defaults are the product: talk to
    JARVIS, and JARVIS decides. What is here is for a developer pinning something down
    while debugging, and for adapting when a provider's free tier changes.
    """

    enabled: bool = True
    #: Providers the router may use, in no particular order -- ranking is by
    #: measurement, not by position. A provider missing its credential is skipped with
    #: a reason rather than failing a turn.
    providers: list[str] = Field(
        default_factory=lambda: ["groq", "gemini", "openrouter", "cloudflare", "ollama"]
    )
    #: Order to try when the chosen model fails. Capability requirements still apply at
    #: every step: this decides *preference* among eligible models, never eligibility.
    #: Ollama is last because it is slow here, and last is exactly where a local model
    #: that always works belongs.
    fallback_order: list[str] = Field(
        default_factory=lambda: ["groq", "gemini", "openrouter", "cloudflare", "ollama"]
    )
    #: Only consider models that are genuinely free on a recurring basis. On by
    #: default: this account has no billing set up, and a router that could silently
    #: pick a paid model is a router that can generate an invoice.
    free_only: bool = True
    #: Below this benchmark score a model is not selected for a task family it scored
    #: badly on, even if it is the only free option -- a wrong answer delivered quickly
    #: is worse than an honest "no model available".
    min_benchmark_score: float = 0.35
    #: How many models to try before giving up on a turn. Bounds the fallback chain so
    #: a provider outage cannot become an unbounded retry loop.
    max_attempts: int = 3
    #: Consecutive failures before a model is considered unhealthy and skipped.
    unhealthy_after: int = 3
    #: How long an unhealthy or rate-limited model is left alone.
    cooldown_s: float = 120.0
    #: Force one model for every task, as `provider:model`. A developer override; empty
    #: is the normal state. Capability filtering still applies, so this cannot be used
    #: to send a screenshot to a text-only model.
    force_model: str = ""
    #: Say which model answered, in the reply. Off: the user asked a question, not for
    #: a status report. `jarvis models status` is where this belongs.
    announce_model: bool = False

    groq: ProviderSettings = Field(default_factory=ProviderSettings)
    openrouter: ProviderSettings = Field(default_factory=ProviderSettings)
    cloudflare: ProviderSettings = Field(default_factory=ProviderSettings)


class BenchmarkSettings(BaseModel):
    """Running the model benchmark. Developer-facing; nothing here affects a normal turn."""

    #: Where results are written. Relative paths resolve under the JARVIS home.
    results_file: Path | None = None
    #: Ceiling on live calls in one benchmark run, across all providers. A benchmark
    #: that can spend an entire daily free quota by accident is a benchmark nobody runs
    #: twice.
    max_calls: int = 120
    #: Seconds to wait between calls to the *same* provider. Groq allows 30/min and
    #: OpenRouter 20/min on free tiers, so a small deliberate gap keeps a run inside
    #: them without needing to model each provider's bucket.
    pace_s: float = 3.0
    timeout_s: float = 90.0
    #: Stop calling a provider after this many consecutive rate-limit responses.
    give_up_after_429: int = 2


class STTSettings(BaseModel):
    provider: Literal["faster_whisper", "scripted"] = "faster_whisper"
    # Measured on this machine (Ryzen 5 5500U, int8 CPU): base.en costs a near-constant
    # 1.1-1.3s per utterance for anything under about five seconds -- the overhead
    # dominates, not the audio length. So the realtime multiplier is a misleading way to
    # think about it; what matters is that every spoken command costs roughly 1.2s
    # before the model has even been asked. Move to small.en if it mishears names, and
    # expect that figure to roughly double.
    model: str = "base.en"
    compute_type: str = "int8"  # No usable GPU here, so int8 CPU is the only sane pick.
    device: str = "cpu"
    beam_size: int = 1  # Greedy. Beam search buys little on short commands and costs time.


class TTSSettings(BaseModel):
    # kokoro is the production voice (a calm British male, bm_daniel). piper remains a
    # fully supported alternative -- one config line switches back.
    provider: Literal["kokoro", "piper", "sapi", "null"] = "kokoro"

    # --- kokoro ---
    kokoro_voice: str = "bm_daniel"
    kokoro_speed: float = 1.0  # 0.5-2.0. Below 1.0 is slower/more deliberate.
    kokoro_model_path: Path | None = None  # Otherwise models_dir/kokoro/kokoro-v1.0.onnx.
    kokoro_voices_path: Path | None = None  # Otherwise models_dir/kokoro/voices-v1.0.bin.

    # --- piper ---
    # The community JARVIS voice. See docs/voice-models.md -- it is a fan-trained
    # model, personal use only, and is never committed to this repo.
    voice: str = "jarvis-high"
    voice_path: Path | None = None  # Explicit override; otherwise resolved under models_dir.
    piper_binary: Path | None = None  # Otherwise resolved under models_dir/piper/.
    length_scale: float = 1.0  # >1 slows delivery. JARVIS is unhurried; 1.05 suits him.


class WakeSettings(BaseModel):
    provider: Literal["wake", "console"] = "wake"
    model: str = "hey_jarvis"  # openWakeWord ships this one pretrained.
    # 0.5 is openWakeWord's own suggested starting point. Raise it if the television
    # sets him off; lower it if you find yourself repeating "hey Jarvis".
    threshold: float = 0.5
    # After a match, ignore further matches for this long so one utterance cannot
    # trigger two turns.
    refractory_s: float = 2.0


class AudioSettings(BaseModel):
    # 16 kHz mono is what both openWakeWord and Whisper want; resampling would only
    # add latency and error.
    sample_rate: int = 16000
    # 1280 samples = 80 ms, openWakeWord's native frame size. Do not change casually.
    frame_size: int = 1280
    input_device: int | str | None = None  # None = system default. `jarvis doctor` lists them.
    output_device: int | str | None = None


class VadSettings(BaseModel):
    """Endpointing: deciding when you have stopped speaking.

    Phase 1 uses frame energy against a noise floor measured at the start of each
    utterance, rather than a fixed threshold, because a fixed threshold is wrong in
    every room but one.
    """

    calibration_frames: int = 8  # 640 ms of ambient noise before we start judging.
    # Speech is taken to be this many times louder than the measured floor.
    speech_multiplier: float = 3.0
    absolute_floor_rms: float = 120.0  # Guards against a silent mic making everything "speech".
    trailing_silence_s: float = 0.8  # Long enough to survive a thinking pause mid-sentence.
    min_speech_s: float = 0.3  # Shorter than this is a cough, not a command.
    max_utterance_s: float = 20.0  # Hard stop, so a stuck-open mic cannot run forever.
    # Give up if nobody speaks after the trigger. Shorter than the utterance cap,
    # because silence following "hey Jarvis" usually means a false wake.
    initial_silence_timeout_s: float = 4.0


class AgentSettings(BaseModel):
    # Each iteration is one LLM round trip. Phase 1 tools need at most two; the cap
    # exists to bound cost and latency when the model gets stuck in a loop.
    max_iterations: int = 6
    tool_timeout_s: float = 30.0
    # How much conversation history to resend. ~4 chars/token, so 3000 tokens of
    # history plus the system prompt sits comfortably inside any model's window.
    history_token_budget: int = 3000
    max_facts_in_context: int = 12


class ProgressSettings(BaseModel):
    """Spoken and on-screen narration of what JARVIS is doing during a longer
    operation (Phase 8F).

    Presentation only -- see :mod:`jarvis.core.agent.progress` for the fixed phrase
    vocabulary and :mod:`jarvis.voice.progress_narrator` for how it reaches the
    speaker. Turning this off changes nothing about what JARVIS does or how it is
    verified, only whether it says so while doing it.
    """

    enabled: bool = True
    # Routine tool-progress lines ("Checking your calendar...") are throttled to at
    # most one every this many seconds, so a fast run of several tool calls narrates
    # once rather than reading out each one. Acknowledgement and the rarer
    # recovery/recheck lines share the same throttle -- simple, one knob, and short
    # phrases mean the worst case is a barely-noticeable wait.
    min_interval_s: float = 1.5


class MemorySettings(BaseModel):
    """Conversation history and long-term (semantic) memory.

    Long-term memory is what lets JARVIS remember a preference across sessions. When
    ``enabled`` is false the whole subsystem is inert: the tools report it is off, the
    agent runs normally, and nothing is retrieved, extracted or stored.
    """

    enabled: bool = True
    # Turns older than this are kept in the database but not resent to the model.
    session_idle_timeout_s: float = 1800.0

    # --- long-term memory ---
    # Watch ordinary conversation for durable facts worth keeping. Rule-based and
    # conservative; explicit "remember this" is unaffected by this switch.
    auto_extract: bool = True
    # Injected into a turn's context, at most: this many memories and this many
    # characters. A typical turn carries 0-5 short lines.
    max_retrieved: int = 5
    max_context_chars: int = 700
    # A memory below this blended relevance is not injected at all. Raise it for less
    # memory in context, lower it for more.
    min_relevance: float = 0.28
    # Cosine at/above which a new memory is treated as a duplicate of an existing one
    # (reinforced, not re-added); and, in a band below it, as a conflicting update.
    dedupe_threshold: float = 0.86
    conflict_threshold: float = 0.72
    # Embedding backend: "auto" (ONNX model if downloaded, else hashing), "hashing"
    # (zero-dependency default), "onnx" (force the model), or "none" (keyword only).
    embedding_provider: Literal["auto", "hashing", "onnx", "none"] = "auto"
    hashing_dim: int = 256


class PermissionSettings(BaseModel):
    """Per-tool risk policy.

    ``overrides`` can only *raise* a tool's declared risk (see
    ``jarvis.core.permissions.policy``). Lowering risk by configuration would let a
    typo in a TOML file disarm the gate, which defeats the point of having one.

    ``auto_approve`` is the honest escape hatch: tools you are tired of confirming.
    It is recorded in the audit log as a policy approval, and it can never apply to a
    FORBIDDEN tool.
    """

    overrides: dict[str, RiskLevel] = Field(default_factory=dict)
    auto_approve: list[str] = Field(default_factory=list)
    # If nobody answers, the answer is no.
    approval_timeout_s: float = 120.0
    # Non-interactive runs (a scheduled task, a test) must not hang on a prompt.
    interactive: bool = True


def _default_fs_roots() -> dict[str, Path]:
    """The folders JARVIS may touch, out of the box.

    Resolved from ``Path.home()`` so nothing here is machine-specific. The project
    directory is added at load time (it depends on where the package is installed),
    not here. A user narrows or widens this list in config.toml or the environment.
    """
    home = Path.home()
    candidates = {
        "documents": home / "Documents",
        "downloads": home / "Downloads",
        "desktop": home / "Desktop",
    }
    # Only offer a root that actually exists, so a stock config does not advertise
    # folders the model will only ever get "not found" from.
    return {label: path for label, path in candidates.items() if path.is_dir()}


class FilesystemSettings(BaseModel):
    """Which folders the filesystem tools may operate inside, and read limits.

    ``roots`` is a label -> absolute-path map. Every filesystem tool resolves its
    path argument (following ``..`` and symlinks) and refuses anything that does not
    sit inside one of these roots. An empty map disables filesystem access entirely.

    This is a *containment* boundary, not the permission gate: writes are still
    CONFIRM-gated on top of this. The sandbox stops JARVIS reaching your SSH keys;
    the gate stops it writing to Documents without you saying so.
    """

    roots: dict[str, Path] = Field(default_factory=_default_fs_roots)
    # Include the JARVIS project directory as a root (resolved at load time).
    include_project_root: bool = True
    # A read_file call returns at most this many bytes of content to the model, so a
    # large log or binary cannot be dumped into context. The tool says it truncated.
    max_read_bytes: int = 256_000
    # And at most this many lines, whichever limit is hit first.
    max_read_lines: int = 2_000
    # find_files stops after this many hits, so a broad search stays bounded.
    max_find_results: int = 200
    # --- read_pdf ----------------------------------------------------------------
    # A PDF is untrusted input to a real parser, so every dimension of it is capped and the
    # parsing runs in a child process the tool can kill. 50 MB clears a large slide deck
    # (the course PDF that motivated the tool is ~21 MB) and stops a pathological one.
    max_pdf_bytes: int = Field(default=50_000_000, gt=0)
    # A document with more pages than this is refused outright rather than read in part:
    # a page count that large is a lecture-notes archive or a hostile file, not homework.
    max_pdf_pages: int = Field(default=1_000, gt=0)
    # Pages returned per call. The model pages through a long document with `first_page`,
    # so one call's text stays a size a model can read.
    pdf_pages_per_call: int = Field(default=25, gt=0)
    # And at most this many characters per call, whichever limit is hit first (~7k tokens).
    max_pdf_chars: int = Field(default=30_000, gt=0)
    # Wall-clock ceiling for the parser process. Below the executor's own 30 s so the tool
    # reports its own reason, not a generic "did not finish".
    pdf_timeout_s: float = Field(default=20.0, gt=0)
    # Resident-memory ceiling for the parser process, enforced by the parent. 5 GB free is
    # the binding constraint on this machine, and a hostile file can make a parser allocate
    # without limit long before a timeout fires.
    pdf_max_memory_mb: int = Field(default=1_024, gt=0)
    # --- ocr_pdf -----------------------------------------------------------------
    # Reading a PDF that has no text layer means rendering its pages and recognising the
    # pictures, which is heavier than parsing and so has its own, tighter bounds. The file
    # size and page-count ceilings above (`max_pdf_bytes`, `max_pdf_pages`) apply here too.
    # Off switch: with this False the tool is still registered but refuses every call.
    ocr_enabled: bool = True
    # The recogniser's language, a BCP-47 tag Windows has an OCR pack for. Windows ships
    # en-US and en-GB; another language needs its pack installed first.
    ocr_language: str = Field(default="en-US", pattern=r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8}){0,2}$")
    # Render resolution. 200 was measured: 7 pt text reads perfectly from 150 upward and 300
    # buys nothing for text 6 pt or larger while costing 2x the time.
    ocr_dpi: int = Field(default=200, ge=100, le=400)
    # Pages recognised per call. A page of dense notes is ~3,000 characters, and a task may
    # make only a dozen tool calls in all, so the model reads a document a slice at a time and
    # chooses the slices; this is what stops one call handing it fifty pages.
    ocr_pages_per_call: int = Field(default=6, gt=0)
    # Characters returned per call, whichever limit is hit first. Deliberately not raised to
    # fit a whole document: a task keeps only the head of each result across steps.
    max_ocr_chars: int = Field(default=10_000, gt=0)
    # Ceiling on one rendered page, in pixels. A4 at 200 dpi is 3.9 MP and at 300 dpi 8.7 MP;
    # a page that would need more (a poster, or a file built to make a renderer allocate) is
    # drawn at a lower resolution, and refused if that would be too low to read.
    max_ocr_pixels: int = Field(default=12_000_000, gt=0)
    # And a ceiling on the pixels rendered across one call.
    max_ocr_total_pixels: int = Field(default=48_000_000, gt=0)
    # Wall-clock ceiling for the OCR process. A 6-page call takes ~4 s; this is generous
    # enough for a slow machine and still below the executor's own timeout.
    ocr_timeout_s: float = Field(default=60.0, gt=0)
    # Memory ceiling for the OCR process (a Windows job limit, so the kernel enforces it).
    ocr_max_memory_mb: int = Field(default=1_024, gt=0)
    # Directories never worth walking into during a search.
    find_exclude_dirs: list[str] = Field(
        default_factory=lambda: [
            ".git", "node_modules", "__pycache__", ".venv", "venv",
            "$RECYCLE.BIN", "System Volume Information", ".Trash",
        ]
    )


class AssignmentSettings(BaseModel):
    """How "prepare my assignment" / "execute the plan" runs.

    ``workflow = "fixed"`` (the default) is one continuous pipeline for both commands: resolve,
    read and inspect the sources while the brief is analysed, write each requirement as its own
    bounded, checked section, assemble them into one file, verify, report. ``"model"`` keeps
    the older behaviour where a model proposes the steps; it exists for runner tests that need
    multi-step plans, not for everyday use.
    """

    workflow: Literal["fixed", "model"] = "fixed"
    #: Creating a NEW file inside the assignment's own folder, while a preparation the user
    #: asked for is running, needs no separate yes. Edits, overwrites, anything outside that
    #: folder, commands and submission still ask exactly as before.
    preapprove_new_files: bool = True
    #: How many times one section is asked for again -- the model was unreachable, or its answer
    #: was empty, cut off or malformed -- before the run stops there (the next run resumes at
    #: that section; finished sections are kept).
    draft_retries: int = Field(default=1, ge=0, le=3)
    #: Seconds to wait before retrying after a provider failure.
    retry_backoff_s: float = Field(default=3.0, ge=0.0, le=60.0)
    #: Sections drafted at the same time. Independent requests; kept small for free-tier limits.
    section_concurrency: int = Field(default=2, ge=1, le=4)
    #: Seconds one run spends reading its sources (OCR included) before it stops and reports the
    #: rest as unread; the next run resumes at the first unread page.
    read_budget_s: float = Field(default=300.0, ge=10.0, le=3600.0)


class DocumentSettings(BaseModel):
    """Retrieval over long local documents (``ingest_document`` / ``search_document`` /
    ``read_document``).

    A long PDF is read once into a task-scoped, in-memory store and *searched*, instead of being
    paged through a few pages per call. Nothing here raises a global limit: a tool result is still
    bounded (``result_chars`` is below the per-call OCR cap), the task's tool-call and time budgets
    are untouched, and the extracted text is never persisted -- it lives only for the task.
    """

    enabled: bool = True
    # Ingestion refuses a document with more pages than this. OCR runs at ~1-2 s a page, so this
    # is also a bound on how long a single ingest can take across its resumable calls.
    max_pages: int = Field(default=400, gt=0)
    # Characters held for one document, and for everything one task holds. Past either, ingestion
    # stops and says so; the text already held stays searchable.
    max_chars: int = Field(default=2_000_000, gt=0)
    max_chars_per_scope: int = Field(default=4_000_000, gt=0)
    max_documents_per_scope: int = Field(default=4, gt=0)
    # Scopes (tasks, sessions) held at once, and how long an untouched one is kept. A task's scope
    # is released the moment its run returns; the TTL only catches a direct tool call outside one.
    max_scopes: int = Field(default=8, gt=0)
    ttl_s: float = Field(default=1800.0, gt=0)
    # Wall-clock budget for the reading done inside one ingest/search call. It sits below the
    # executor's own timeout (150 s in the application), and a longer document is simply continued
    # by the next call. 58 OCR pages take about 45 s.
    ingest_budget_s: float = Field(default=90.0, gt=0)
    # Pages and characters per internal slice: read in the worker, held in the store, never
    # returned to the model, so these are not bounded by the per-call result limits.
    ingest_pages_per_slice: int = Field(default=12, gt=0)
    ingest_slice_chars: int = Field(default=60_000, gt=0)
    # What a search or a read may return to the model: the whole result, one excerpt, the number of
    # excerpts per query, queries per call, and pages per read. All below the OCR cap of 10,000.
    result_chars: int = Field(default=8_000, gt=0)
    excerpt_chars: int = Field(default=700, gt=0)
    default_results: int = Field(default=5, gt=0)
    max_results: int = Field(default=10, gt=0)
    max_queries: int = Field(default=6, gt=0)
    max_read_pages: int = Field(default=6, gt=0)


class ApplicationSettings(BaseModel):
    """The allowlist of applications JARVIS may launch.

    ``allowed`` maps a spoken name to a launch spec. Nothing is launchable unless it
    is in this map: the model cannot turn free text into an executable path. Each spec
    is either a bare command found on PATH, an absolute path to an executable, or a
    list whose first element is one of those and the rest are fixed arguments.

    Empty by default. A user adds the applications they actually want JARVIS to open.
    """

    allowed: dict[str, str | list[str]] = Field(default_factory=dict)


class ProgramRule(BaseModel):
    """One entry in the ``run_command`` allowlist.

    ``executable`` is a bare name looked up on PATH, or an absolute path to a real
    file. ``arg_patterns`` are regexes; every argument the model supplies must
    fully match one of them, unless ``allow_any_args`` is set (which still forbids
    control characters). ``fixed_args`` are always prepended and the model cannot
    change them. ``risk`` is what a call to this program costs at the gate.
    """

    executable: str
    risk: RiskLevel = RiskLevel.LOW
    arg_patterns: list[str] = Field(default_factory=list)
    allow_any_args: bool = False
    fixed_args: list[str] = Field(default_factory=list)
    # None -> use CommandSettings.max_timeout_s. A rule may lower the ceiling for a
    # program, never raise it above the global maximum.
    max_timeout_s: float | None = None


class TaskRule(BaseModel):
    """A named project command with a fixed argument vector.

    ``command[0]`` is resolved exactly like ``ProgramRule.executable``; the rest are
    literal arguments the model cannot influence. This is the safe path for
    "run the tests" and similar: there is nothing for the model to inject into.
    """

    command: list[str]
    risk: RiskLevel = RiskLevel.LOW
    description: str = ""
    # Relative to a permitted filesystem root ("project"), or None for the project root.
    cwd: str | None = None
    timeout_s: float = 60.0
    #: Whether this command exists to *report* -- tests, lint, a type check -- so that it
    #: exiting non-zero is a finding the user asked for ("the tests fail"), not a failure of
    #: the step that ran it. Declared here, by configuration, because nothing else can say
    #: it reliably: the plan does not record which commands were diagnostic, and guessing
    #: from a command's name or the step's wording would be inventing intent. Defaults to
    #: False on purpose -- an install or a build that exits non-zero did not do its job, and
    #: a task built on it must not be called complete (Phase 15 final gate).
    check: bool = False


class ProcessRule(BaseModel):
    """One entry in the ``manage_process`` allowlist.

    ``match`` is the set of process image names that count as "this process"
    (case-insensitive). ``start`` is an optional detached-launch spec, resolved and
    spawned exactly as ``open_application`` does. ``may_stop`` must be explicitly
    true before ``manage_process`` will terminate anything.
    """

    match: list[str]
    start: str | list[str] | None = None
    may_stop: bool = False


def _default_command_programs() -> dict[str, ProgramRule]:
    """A conservative, read-only starting allowlist.

    Everything here either cannot change state (``where``, ``whoami``) or is
    restricted by pattern to read-only subcommands (``git``, ``python``). Anything
    that writes -- pip, git commit, package managers, shells -- is opt-in.
    """
    return {
        "git": ProgramRule(
            executable="git",
            risk=RiskLevel.LOW,
            # Read-only subcommands and their read-only flags only. There is
            # deliberately no bare-identifier pattern: that would also match mutating
            # subcommands like `checkout` or `reset`. A ref must be HEAD-ish, and a
            # pathspec must carry a file extension (which a subcommand never does) and
            # contain no "..".
            arg_patterns=[
                r"(status|log|diff|show|branch|remote|rev-parse|describe|tag"
                r"|shortlog|ls-files|blame|version)",
                r"--(oneline|stat|short|porcelain|name-only|name-status|staged|cached"
                r"|no-color|no-pager|abbrev-ref|tags|all|graph|decorate|version)",
                r"-(s|n|v|vv|a|l)",
                r"\d{1,4}",
                r"HEAD(~\d{1,3}|\^\d?)?",
                r"(?!.*\.\.)[\w][\w./\-]{0,80}\.\w{1,6}",
            ],
        ),
        "python": ProgramRule(
            executable="python",
            risk=RiskLevel.SAFE,
            arg_patterns=[r"--version", r"-V", r"-VV"],
        ),
        "where": ProgramRule(
            executable="where",
            risk=RiskLevel.SAFE,
            arg_patterns=[r"[\w.\-]{1,60}"],
        ),
        "whoami": ProgramRule(
            executable="whoami",
            risk=RiskLevel.SAFE,
            arg_patterns=[r"/[a-z]{3,6}"],
        ),
    }


def _default_command_tasks() -> dict[str, TaskRule]:
    """The project's own commands, so "run the tests" has something to resolve to."""
    return {
        "tests": TaskRule(
            command=["python", "-m", "pytest", "-q"],
            risk=RiskLevel.LOW,
            description="the JARVIS test suite",
            check=True,
            timeout_s=120.0,
        ),
        "lint": TaskRule(
            command=["python", "-m", "ruff", "check", "."],
            risk=RiskLevel.LOW,
            description="ruff lint checks",
            check=True,
            timeout_s=60.0,
        ),
        "typecheck": TaskRule(
            command=["python", "-m", "mypy", "jarvis"],
            risk=RiskLevel.LOW,
            description="mypy type checking",
            check=True,
            timeout_s=120.0,
        ),
        "doctor": TaskRule(
            command=["python", "-m", "jarvis", "doctor"],
            risk=RiskLevel.LOW,
            description="the JARVIS self-diagnostic",
            check=True,
            timeout_s=60.0,
        ),
    }


def _default_command_processes() -> dict[str, ProcessRule]:
    return {
        "ollama": ProcessRule(
            match=["ollama.exe", "ollama app.exe", "ollama"],
            start=["ollama", "serve"],
            may_stop=True,
        ),
    }


class CommandSettings(BaseModel):
    """Controlled terminal and process control.

    Three allowlists, one coherent model:

      * ``programs`` -- ad-hoc ``run_command`` invocations, structured as program +
        vetted arguments;
      * ``tasks`` -- fixed named commands for ``run_task`` ("run the tests");
      * ``processes`` -- ``manage_process`` targets for check / start / stop.

    The model can never invent an executable or an argument and have it run: the
    program must be a key here, and every argument must match this rule's patterns.
    """

    programs: dict[str, ProgramRule] = Field(default_factory=_default_command_programs)
    tasks: dict[str, TaskRule] = Field(default_factory=_default_command_tasks)
    processes: dict[str, ProcessRule] = Field(default_factory=_default_command_processes)
    # Timeout applied when a call does not ask for one.
    default_timeout_s: float = 15.0
    # Hard ceiling. A call asking for more is clamped to this; the model cannot get a
    # longer-running command by requesting a huge timeout.
    max_timeout_s: float = 120.0
    # Output past these limits is dropped before it reaches the model, and the result
    # says it was truncated.
    max_output_bytes: int = 200_000
    max_output_lines: int = 400


class ClassroomSettings(BaseModel):
    """Reading Google Classroom. Read-only; there is nothing here that can write.

    Scopes are not configurable on purpose -- they are fixed, read-only, and asserted
    in ``jarvis.google.classroom.scopes``. A setting that could widen them would defeat
    the point of having narrowed them.
    """

    enabled: bool = True
    # IANA name ("Asia/Kolkata"). Empty means "use the machine's timezone", which is
    # the same source the agent's current-context prompt already uses. Classroom hands
    # deadlines over in UTC, so this decides what "due tomorrow" means.
    timezone: str = ""
    # Classroom data changes on the scale of days. A short cache stops three follow-up
    # questions costing three round trips. 0 disables it.
    cache_ttl_s: float = 120.0
    # Upper bound on courses examined for an assignment board, so an account with a
    # pathological enrolment list cannot turn one question into a hundred requests.
    max_courses: int = 40


class CalendarSettings(BaseModel):
    """Reading Google Calendar. Read-only; there is nothing here that can write.

    Scopes are fixed and asserted in ``jarvis.google.calendar.scopes``, for the same
    reason Classroom's are: a setting that could widen them would undo the narrowing.
    """

    enabled: bool = True
    # Empty defers to ``google.timezone``, then to the machine. Calendar returns
    # instants with offsets, so this decides which local day an event falls on -- and
    # an event at 23:30 belongs to a different day depending on the answer.
    timezone: str = ""
    # Calendar changes far faster than Classroom does, and "what's next?" asked twice
    # in a minute should reflect a meeting that just moved. Short on purpose; 0 off.
    cache_ttl_s: float = 30.0
    # How far ahead the open-ended "what's coming up" question looks, when the caller
    # names no window of its own.
    default_lookahead_days: int = 7
    # Ceiling on any single range request, so "what's on this year" cannot turn into a
    # walk through the whole calendar.
    max_range_days: int = 90
    # Upper bound on events returned from one query, before truncation is reported.
    max_events: int = 250


class GmailSettings(BaseModel):
    """Reading Gmail. Read-only; there is nothing here that can send or change anything.

    Scopes are fixed and asserted in ``jarvis.google.gmail.scopes``. Note that Gmail's
    read-only scope is one Google classifies as *restricted* -- see that module for what
    that means for verification and for Workspace administrators.
    """

    enabled: bool = True
    # Empty defers to ``google.timezone``, then to the machine.
    timezone: str = ""
    # Short: mail arrives while you are asking about it.
    cache_ttl_s: float = 20.0
    # Hard ceiling on messages returned by one search. A mailbox is the largest thing
    # JARVIS can reach and "search my email" is the easiest way to fetch all of it.
    max_results: int = 25
    # A long thread is mostly the same text quoted repeatedly.
    max_thread_messages: int = 20


class DriveSettings(BaseModel):
    """Reading Google Drive metadata. Read-only, and content is never fetched."""

    enabled: bool = True
    timezone: str = ""
    cache_ttl_s: float = 30.0
    # Ceiling on files returned by one search.
    max_results: int = 50


class BrowserSettings(BaseModel):
    """Controlled browser automation. Read-and-interact; no arbitrary code, ever.

    The navigation knobs are the security-relevant ones. ``allowed_origins`` empty means
    the open web, which is the normal mode -- the user has to be able to say "go to this
    site" about somewhere nobody predicted. Setting it switches to allow-list mode.
    """

    enabled: bool = True
    # Headed by default during development so you can watch what JARVIS is doing; a
    # browser driving itself invisibly is much harder to trust or debug.
    headless: bool = False

    # --- navigation policy ---
    #: Empty = the open web. Non-empty = only these origins and their subdomains.
    allowed_origins: list[str] = Field(default_factory=list)
    #: Always refused, whatever else is configured.
    blocked_hosts: list[str] = Field(default_factory=list)
    allow_insecure_http: bool = True
    #: Off by default. A page talking the browser into fetching 169.254.169.254 or a
    #: router's admin page is the server-side request forgery shape.
    allow_private_network: bool = False
    #: On: loopback is where a developer's own server lives.
    allow_loopback: bool = True

    # --- bounds ---
    #: One page cannot spend a whole turn's context.
    max_page_chars: int = 4000
    max_elements: int = 60
    #: Downloads and screenshots are capped by size and by count per session.
    max_download_bytes: int = 25 * 1024 * 1024
    max_downloads: int = 20
    max_screenshot_bytes: int = 8 * 1024 * 1024
    #: Ceiling on a file attached to a web form. Uploads also have to pass the Phase 2A
    #: filesystem sandbox, so this bounds size rather than reach.
    max_upload_bytes: int = 20 * 1024 * 1024

    # --- timeouts ---
    #: A page load gets longer than an ordinary click, because it involves a network.
    navigation_timeout_s: float = 20.0
    operation_timeout_s: float = 10.0


class VisionSettings(BaseModel):
    """Visual verification. Read-only: vision observes, it never acts.

    Off-by-default would be the cautious choice and is the wrong one here -- vision is
    only ever consulted when deterministic verification has already failed to decide,
    so leaving it off means living with INCONCLUSIVE for no safety gain. What is
    bounded instead is *when* it runs and *how much* it may look at.
    """

    enabled: bool = True
    #: Whether an inconclusive deterministic verification may consult vision. Separate
    #: from `enabled` so the tools can stay available while the automatic escalation is
    #: switched off -- the difference between "no vision" and "no surprise latency".
    verify_when_inconclusive: bool = True
    #: A vision call is a network round trip with an image attached; this is the ceiling
    #: on one, and it is generous because the alternative to waiting is not knowing.
    timeout_s: float = 45.0
    #: Hard cap on visual checks per browser workflow, so a page that keeps producing
    #: ambiguous states cannot turn one question into an unbounded spend.
    max_checks_per_workflow: int = 3
    #: Whether the screenshots sent for visual checking are also written to disk. Off:
    #: a verification image is used once and is a picture of whatever was on screen.
    keep_screenshots: bool = False


class GoogleSettings(BaseModel):
    """Signing in to a Google account. Non-secret knobs only.

    The client id and secret are *not* here: they live on the root ``Settings`` as
    ``GOOGLE_OAUTH_CLIENT_ID`` / ``GOOGLE_OAUTH_CLIENT_SECRET``, alongside
    ``GEMINI_API_KEY``, because credentials are read from the environment and never
    written to ``config.toml``. The alternative is ``client_secrets_file``, pointing at
    the JSON the Google Cloud console hands you.

    Phase 3A establishes authentication only. Which scopes are requested is decided by
    the *caller* of :meth:`jarvis.google.service.GoogleAuthService.authenticate`, so
    nothing here grants access to Gmail, Calendar, Classroom or Drive.
    """

    enabled: bool = True
    # The OAuth client JSON downloaded from the Google Cloud console ("Desktop app"
    # client type). Relative paths resolve against the JARVIS home directory.
    client_secrets_file: Path | None = None
    # Loopback redirect. 127.0.0.1 rather than "localhost" -- Google's guidance notes
    # localhost can trip client firewalls -- and port 0 lets the OS pick a free one,
    # so there is nothing to configure and nothing to collide with.
    redirect_host: str = "127.0.0.1"
    redirect_port: int = 0
    # How long to wait at the browser consent screen before giving up.
    login_timeout_s: float = 180.0
    # Refresh an access token this long before it actually expires, so a request never
    # races the expiry.
    refresh_margin_s: float = 300.0
    # Whether a refreshed access token is written back to the stored credential file (and
    # the account's refresh time to the database). True is the normal behaviour. False
    # keeps refreshed tokens in this process's memory only -- `RunScopedTokenStore` -- and
    # leaves every stored credential file and account row untouched; for a run that has
    # been authorised to *use* Google but not to rewrite credentials. Set per process
    # (JARVIS_GOOGLE__PERSIST_REFRESHED_TOKENS=false), never as a silent default.
    persist_refreshed_tokens: bool = True
    # Which stored account to use when a caller does not name one.
    default_account: str | None = None
    # Explicit role -> account bindings, overriding what is recorded on the account row.
    # Values may be an account id (the OpenID subject) or an email address. Only needed
    # when the automatic binding chose wrongly; normally the role is set at sign-in.
    #   [google.roles]
    #   college = "you@college.edu"
    #   personal = "you@gmail.com"
    roles: dict[str, str] = Field(default_factory=dict)
    # Pre-selects an account on Google's chooser at sign-in time. Useful when the Cloud
    # project belongs to one Google account and the data you want belongs to another --
    # a personal Gmail owning the project, a school account owning the Classroom. It is
    # a hint only: the chooser still appears, so a stale value costs nothing.
    login_hint: str = ""
    # The account-level timezone, used by every Google service that has to decide which
    # local day an instant belongs to. A service section may override it; both default
    # to empty, which means "ask the machine". One place to set it, per account, rather
    # than once per service.
    timezone: str = ""
    classroom: ClassroomSettings = Field(default_factory=ClassroomSettings)
    calendar: CalendarSettings = Field(default_factory=CalendarSettings)
    gmail: GmailSettings = Field(default_factory=GmailSettings)
    drive: DriveSettings = Field(default_factory=DriveSettings)


# --- root ------------------------------------------------------------------


class Settings(BaseSettings):
    """The whole configuration tree. Build it with :func:`load_settings`."""

    model_config = SettingsConfigDict(
        env_prefix="JARVIS_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    paths: PathSettings = Field(default_factory=PathSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    router: RouterSettings = Field(default_factory=RouterSettings)
    planner: PlannerSettings = Field(default_factory=PlannerSettings)
    benchmark: BenchmarkSettings = Field(default_factory=BenchmarkSettings)
    stt: STTSettings = Field(default_factory=STTSettings)
    tts: TTSSettings = Field(default_factory=TTSSettings)
    wake: WakeSettings = Field(default_factory=WakeSettings)
    audio: AudioSettings = Field(default_factory=AudioSettings)
    vad: VadSettings = Field(default_factory=VadSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    progress: ProgressSettings = Field(default_factory=ProgressSettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    permissions: PermissionSettings = Field(default_factory=PermissionSettings)
    filesystem: FilesystemSettings = Field(default_factory=FilesystemSettings)
    documents: DocumentSettings = Field(default_factory=DocumentSettings)
    assignments: AssignmentSettings = Field(default_factory=AssignmentSettings)
    applications: ApplicationSettings = Field(default_factory=ApplicationSettings)
    commands: CommandSettings = Field(default_factory=CommandSettings)
    browser: BrowserSettings = Field(default_factory=BrowserSettings)
    vision: VisionSettings = Field(default_factory=VisionSettings)
    google: GoogleSettings = Field(default_factory=GoogleSettings)

    # Secrets: conventional names, no JARVIS_ prefix, never persisted to TOML.
    gemini_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    )
    # The OAuth client pair from the Google Cloud console. A desktop client's "secret"
    # is not truly secret -- it ships inside the app, and Google says as much -- but it
    # is held as a SecretStr anyway so it cannot fall out of a repr or a log line.
    google_client_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("GOOGLE_OAUTH_CLIENT_ID"),
    )
    google_client_secret: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GOOGLE_OAUTH_CLIENT_SECRET"),
    )
    # The Phase 6A providers. Same rules: conventional names, no JARVIS_ prefix, held
    # as SecretStr so a repr or a log line cannot leak one, never written to TOML.
    groq_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GROQ_API_KEY"),
    )
    openrouter_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("OPENROUTER_API_KEY"),
    )
    # An account id is an identifier, not a credential -- it appears in the request URL
    # and Cloudflare treats it as public -- so it is a plain string, like the Google
    # OAuth client id above. The token beside it is the secret.
    cloudflare_account_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("CLOUDFLARE_ACCOUNT_ID"),
    )
    cloudflare_api_token: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("CLOUDFLARE_API_TOKEN"),
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Insert ``~/.jarvis/config.toml`` below the environment but above defaults."""
        toml_path = default_home() / "config.toml"
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            BomTolerantTomlSource(settings_cls, toml_file=toml_path),
            file_secret_settings,
        )

    def ensure_dirs(self) -> None:
        """Create the runtime directories. Idempotent, safe to call on every start."""
        for directory in (
            self.paths.home,
            self.paths.log_dir,
            self.paths.models_dir,
            # Created eagerly even when unused: these are the directories the
            # filesystem sandbox denies by path, and a denial against a directory that
            # does not exist yet is a rule waiting to be raced by whatever creates it.
            self.paths.google_dir,
            self.paths.browser_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def require_gemini_key(self) -> str:
        """Return the Gemini key, or explain precisely how to set one."""
        if self.gemini_api_key is None or not self.gemini_api_key.get_secret_value().strip():
            raise_config_error(
                "GEMINI_API_KEY is not set.",
                "Get a key at https://aistudio.google.com/apikey, then copy .env.example "
                "to .env and set GEMINI_API_KEY. Or run with --llm ollama / --llm scripted.",
            )
        assert self.gemini_api_key is not None  # narrowed by the raise above
        return self.gemini_api_key.get_secret_value()

    def provider_credentials(self, provider: str) -> dict[str, str]:
        """The credentials for one provider, or ``{}`` if it is not configured.

        Returns empty rather than raising: a provider without a key is not an error, it
        is a provider the router skips. Only the *presence* of a credential is ever
        reported upward -- callers get the values to send, and everything user-facing
        asks :meth:`provider_configured` instead.
        """

        def secret(value: SecretStr | None) -> str:
            return value.get_secret_value().strip() if value is not None else ""

        if provider == "gemini":
            key = secret(self.gemini_api_key)
            return {"api_key": key} if key else {}
        if provider == "groq":
            key = secret(self.groq_api_key)
            return {"api_key": key} if key else {}
        if provider == "openrouter":
            key = secret(self.openrouter_api_key)
            return {"api_key": key} if key else {}
        if provider == "cloudflare":
            token = secret(self.cloudflare_api_token)
            account = (self.cloudflare_account_id or "").strip()
            # Both or neither: an account id without a token cannot authenticate, and a
            # token without an account id has no URL to go to.
            return {"api_token": token, "account_id": account} if token and account else {}
        if provider == "ollama":
            return {"host": self.llm.ollama_host}  # local, no credential
        return {}

    def provider_configured(self, provider: str) -> bool:
        """Whether a provider has what it needs. Never reveals a value."""
        return bool(self.provider_credentials(provider))


def _read_toml_ignoring_bom(path: Path) -> dict[str, Any]:
    """Parse a TOML file, tolerating a byte-order mark at the front.

    Windows puts BOMs on text files almost by accident -- Notepad's "UTF-8 with BOM"
    option, PowerShell 5.1's ``Set-Content -Encoding utf8``, and several editors all do
    it silently. ``tomllib`` reads bytes and treats the BOM as content, so the file
    fails on its very first character with::

        Invalid statement (at line 1, column 1)

    which says nothing about the real cause and sends you hunting through a config that
    looks perfectly correct on screen. Decoding as ``utf-8-sig`` strips the mark if it
    is there and behaves exactly like ``utf-8`` if it is not.
    """
    return tomllib.loads(path.read_text(encoding="utf-8-sig"))


class BomTolerantTomlSource(TomlConfigSettingsSource):
    """``TomlConfigSettingsSource`` that does not choke on a Windows byte-order mark."""

    def _read_file(self, file_path: Any) -> dict[str, Any]:
        return _read_toml_ignoring_bom(Path(str(file_path)))


def raise_config_error(message: str, remediation: str) -> None:
    """Small helper so the import of ConfigError does not create a cycle at module load."""
    from jarvis.runtime.errors import ConfigError

    raise ConfigError(message, remediation=remediation)


def load_settings(**overrides: object) -> Settings:
    """Build settings, applying any keyword overrides at the highest priority.

    Overrides are how the CLI applies flags like ``--llm ollama`` without mutating
    the environment.
    """
    return Settings(**overrides)  # type: ignore[arg-type]
