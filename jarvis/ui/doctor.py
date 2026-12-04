"""``jarvis doctor`` -- what is working, what is not, and how to fix it.

Written on the principle that a setup problem should cost one command, not a search.
Every check that fails carries the exact thing to run or set. Nothing here raises: the
whole point is to report on a broken environment, so it has to survive one.

This is also the verification surface for the whole install. If ``doctor`` is happy,
``jarvis listen`` will work.
"""

from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx

from jarvis.config.settings import Settings
from jarvis.providers import factory

OK = "ok"
WARN = "warn"
FAIL = "fail"


@dataclass
class Check:
    """One diagnostic line."""

    name: str
    status: str
    detail: str
    fix: str = ""


def run_checks(settings: Settings) -> list[Check]:
    """Run every check. Order is roughly "most fundamental first"."""
    checks: list[Check] = [
        _check_python(),
        _check_paths(settings),
    ]
    checks.extend(_check_memory(settings))
    checks.extend(_check_llm(settings))
    checks.append(_check_stt(settings))
    checks.extend(_check_tts(settings))
    checks.append(_check_wake(settings))
    checks.append(_check_desktop())
    checks.extend(_check_audio(settings))
    checks.append(_check_filesystem(settings))
    checks.append(_check_pdf(settings))
    checks.append(_check_ocr(settings))
    checks.append(_check_documents(settings))
    checks.append(_check_applications(settings))
    checks.append(_check_commands(settings))
    checks.append(_check_google(settings))
    checks.append(_check_classroom(settings))
    checks.append(_check_calendar(settings))
    checks.append(_check_gmail(settings))
    checks.append(_check_drive(settings))
    checks.append(_check_drive_staging(settings))
    checks.append(_check_submission(settings))
    checks.append(_check_browser(settings))
    checks.append(_check_vision(settings))
    checks.append(_check_router(settings))
    checks.append(_check_dispatch(settings))
    checks.append(_check_tasks(settings))
    checks.append(_check_resources())
    return checks


def _check_python() -> Check:
    version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    if sys.version_info[:2] == (3, 12):
        return Check("python", OK, version)
    return Check(
        "python",
        FAIL,
        f"{version} (3.12 required)",
        "onnxruntime and ctranslate2 have no wheels outside 3.12. Rebuild the venv "
        "with: py -3.12 -m venv .venv",
    )


def _check_paths(settings: Settings) -> Check:
    home = settings.paths.home
    try:
        home.mkdir(parents=True, exist_ok=True)
        probe = home / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        return Check(
            "state directory",
            FAIL,
            f"{home} is not writable: {exc}",
            "Set JARVIS_HOME to a directory you own.",
        )
    return Check("state directory", OK, str(home))


def _check_memory(settings: Settings) -> list[Check]:
    if not settings.memory.enabled:
        return [Check("memory", WARN, "disabled in settings", "Set JARVIS_MEMORY__ENABLED=true")]
    try:
        from jarvis.memory.service import MemoryService
        from jarvis.memory.store import SCHEMA_VERSION

        service = MemoryService.open(settings.paths.db_path, settings=settings)
        version = service.store.schema_version()
        turns = service.store.query("SELECT COUNT(*) AS n FROM turns")[0]["n"]
        active = service.longterm.count(active=True)
        embedded, total = service.longterm.embedding_coverage()
        embedder_name = service.embedder.name
        service.close()
    except Exception as exc:
        return [
            Check(
                "memory",
                FAIL,
                str(exc),
                f"If it is disposable, delete {settings.paths.db_path} and retry.",
            )
        ]

    checks = [
        Check(
            "memory",
            OK if version == SCHEMA_VERSION else WARN,
            f"schema v{version}, {active} long-term memories, {turns} turns",
            "" if version == SCHEMA_VERSION else "an unexpected schema version -- back up the db",
        )
    ]

    if settings.memory.embedding_provider == "none":
        checks.append(Check("memory: embeddings", OK, "disabled (keyword retrieval only)"))
    elif embedder_name == "onnx":
        checks.append(Check("memory: embeddings", OK, "ONNX semantic model loaded"))
    elif settings.memory.embedding_provider == "onnx":
        # Explicitly asked for ONNX but did not get it.
        checks.append(
            Check(
                "memory: embeddings",
                WARN,
                "ONNX requested but not available; using hashing",
                "python scripts/fetch_models.py --embeddings",
            )
        )
    else:
        checks.append(
            Check(
                "memory: embeddings",
                OK,
                f"{embedder_name} embedder (works; 'fetch_models.py --embeddings' adds "
                "cross-vocabulary recall)",
            )
        )

    if total:
        pct = round(100 * embedded / total)
        status = OK if pct >= 90 or embedder_name == "none" else WARN
        checks.append(
            Check(
                "memory: vectors",
                status,
                f"{embedded}/{total} memories embedded ({pct}%)",
                "" if status == OK else "re-save affected memories, or run a re-embed",
            )
        )
    return checks


def _check_llm(settings: Settings) -> list[Check]:
    provider = settings.llm.provider
    checks: list[Check] = []

    if provider == "gemini":
        has_key = settings.gemini_api_key is not None and bool(
            settings.gemini_api_key.get_secret_value().strip()
        )
        checks.append(
            Check(
                "llm: gemini key",
                OK if has_key else FAIL,
                "set" if has_key else "not set",
                ""
                if has_key
                else "Get one at https://aistudio.google.com/apikey, then put "
                "GEMINI_API_KEY in .env",
            )
        )
        try:
            import google.genai  # noqa: F401

            checks.append(Check("llm: google-genai", OK, "installed"))
        except ImportError:
            checks.append(
                Check("llm: google-genai", FAIL, "not installed", 'pip install -e ".[gemini]"')
            )

    elif provider == "ollama":
        try:
            response = httpx.get(f"{settings.llm.ollama_host.rstrip('/')}/api/tags", timeout=3.0)
            response.raise_for_status()
            models = [entry["name"] for entry in response.json().get("models", [])]
            if settings.llm.model in models:
                checks.append(Check("llm: ollama", OK, f"{settings.llm.model} available"))
            else:
                checks.append(
                    Check(
                        "llm: ollama",
                        WARN,
                        f"reachable, but {settings.llm.model} is not pulled",
                        f"ollama pull {settings.llm.model}",
                    )
                )
        except Exception:
            checks.append(
                Check(
                    "llm: ollama",
                    FAIL,
                    f"cannot reach {settings.llm.ollama_host}",
                    "Install from https://ollama.com and start it.",
                )
            )

    else:
        checks.append(
            Check(
                "llm: scripted",
                WARN,
                "keyword matching only, not a real model",
                "Set JARVIS_LLM__PROVIDER=gemini for actual reasoning.",
            )
        )

    return checks


def _check_stt(settings: Settings) -> Check:
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return Check(
            "speech-to-text", FAIL, "faster-whisper not installed", 'pip install -e ".[voice]"'
        )
    cache = settings.paths.models_dir / "whisper"
    cached = cache.exists() and any(cache.iterdir())
    if cached:
        return Check("speech-to-text", OK, f"{settings.stt.model} ({settings.stt.compute_type})")
    return Check(
        "speech-to-text",
        WARN,
        f"{settings.stt.model} not downloaded yet",
        "python scripts/fetch_models.py --whisper  (or it downloads on first use)",
    )


def _check_tts(settings: Settings) -> list[Check]:
    if settings.tts.provider == "kokoro":
        return _check_kokoro(settings)

    if settings.tts.provider != "piper":
        return [Check(f"text-to-speech: {settings.tts.provider}", OK, "configured")]

    checks: list[Check] = []
    binary = settings.tts.piper_binary or factory.default_piper_binary(settings)
    if binary is not None and Path(binary).exists():
        checks.append(Check("tts: piper binary", OK, str(binary)))
    else:
        checks.append(
            Check("tts: piper binary", WARN, "not found", "python scripts/fetch_models.py --piper")
        )

    voice = factory.resolve_voice_path(settings)
    if voice.exists():
        sidecar = voice.with_suffix(voice.suffix + ".json")
        if sidecar.exists():
            checks.append(Check("tts: voice", OK, voice.name))
        else:
            checks.append(
                Check(
                    "tts: voice",
                    WARN,
                    f"{voice.name} has no .onnx.json beside it",
                    "Re-run: python scripts/fetch_models.py --piper",
                )
            )
    else:
        checks.append(
            Check(
                "tts: voice",
                WARN,
                f"{voice.name} not downloaded",
                "python scripts/fetch_models.py --piper",
            )
        )

    if any(check.status != OK for check in checks):
        from jarvis.providers.tts.sapi import SapiTTS

        fallback = "Windows SAPI" if SapiTTS().is_available() else "printed text"
        checks.append(Check("tts: fallback", OK, f"{fallback} will be used meanwhile"))
    return checks


def _check_kokoro(settings: Settings) -> list[Check]:
    checks: list[Check] = []
    try:
        import kokoro_onnx  # noqa: F401

        checks.append(Check("tts: kokoro-onnx", OK, "installed"))
    except ImportError:
        checks.append(Check("tts: kokoro-onnx", WARN, "not installed", 'pip install -e ".[voice]"'))

    model, voices = factory.resolve_kokoro_paths(settings)
    if model.exists() and voices.exists():
        size = (model.stat().st_size + voices.stat().st_size) / 1_000_000
        checks.append(
            Check("tts: kokoro model", OK, f"{settings.tts.kokoro_voice} ({size:.0f} MB on disk)")
        )
    else:
        missing = model.name if not model.exists() else voices.name
        checks.append(
            Check(
                "tts: kokoro model",
                WARN,
                f"{missing} not downloaded",
                "python scripts/fetch_models.py --kokoro",
            )
        )

    if any(check.status != OK for check in checks):
        from jarvis.providers.tts.sapi import SapiTTS

        fallback = "Windows SAPI" if SapiTTS().is_available() else "printed text"
        checks.append(Check("tts: fallback", OK, f"{fallback} will be used meanwhile"))
    return checks


def _check_wake(settings: Settings) -> Check:
    if settings.wake.provider == "console":
        return Check("wake word", OK, "console trigger (press Enter to talk)")
    try:
        import openwakeword  # noqa: F401
    except ImportError:
        return Check(
            "wake word",
            FAIL,
            "openwakeword not installed",
            'pip install -e ".[voice]"  then  python scripts/fetch_models.py --wakeword',
        )
    return Check("wake word", OK, f"{settings.wake.model} @ threshold {settings.wake.threshold}")


def _check_desktop() -> Check:
    """Is the graphical interface installed, and can its QML be found?

    A WARN rather than a FAIL: the CLI is fully usable without it, and someone running
    headless should not be told their installation is broken.
    """
    try:
        import PySide6  # noqa: F401
        import qasync  # noqa: F401
    except ImportError:
        return Check(
            "desktop interface",
            WARN,
            "not installed",
            r'pip install -e ".[gui]"  then  .\scripts\install_shortcuts.ps1',
        )

    # The QML ships as package data, so an installed copy can have the code and not the
    # interface. That failure only shows up at launch otherwise, as an empty window.
    qml = Path(__file__).parent.parent / "ui" / "desktop" / "qml" / "Main.qml"
    if not qml.exists():
        return Check(
            "desktop interface", FAIL, "QML files are missing", 'reinstall: pip install -e ".[gui]"'
        )

    from PySide6 import __version__ as pyside_version

    return Check("desktop interface", OK, f"PySide6 {pyside_version}; run jarvis-gui")


def _check_audio(settings: Settings) -> list[Check]:
    from jarvis.voice.audio_io import list_devices

    devices = list_devices()
    if not devices:
        return [
            Check(
                "audio devices",
                FAIL,
                "none found (or sounddevice not installed)",
                'pip install -e ".[voice]"',
            )
        ]

    inputs = [device for device in devices if device["inputs"] > 0]
    outputs = [device for device in devices if device["outputs"] > 0]
    checks = [
        Check(
            "audio input",
            OK if inputs else FAIL,
            f"{len(inputs)} device(s): "
            + ", ".join(f"[{d['index']}] {d['name']}" for d in inputs[:3]),
            "" if inputs else "Plug in or enable a microphone.",
        ),
        Check(
            "audio output",
            OK if outputs else FAIL,
            f"{len(outputs)} device(s)",
            "" if outputs else "Enable a speaker or headphones.",
        ),
    ]
    return checks


def _check_filesystem(settings: Settings) -> Check:
    """Which folders the filesystem tools may operate inside.

    WARN, not FAIL, when nothing is configured: the rest of JARVIS works, the model
    just gets "filesystem access is disabled" from those tools until folders are added.
    """
    from jarvis.tools.fs_sandbox import Sandbox

    sandbox = Sandbox.from_settings(settings)
    labels = sandbox.labels
    if not labels:
        return Check(
            "filesystem access",
            WARN,
            "no permitted folders configured",
            "Add folders under [filesystem.roots] in ~/.jarvis/config.toml",
        )
    return Check("filesystem access", OK, f"{len(labels)} folder(s): {', '.join(labels)}")


def _check_pdf(settings: Settings) -> Check:
    """Whether ``read_pdf`` can run: the PDF library imports in the isolated child.

    Asked of a child started exactly the way the tool starts it (no environment, no user
    site), because "installed in this environment" and "importable by the reader process"
    are different claims. FAIL, not WARN: without it a scoped assignment task is told to
    read a PDF and every attempt fails.
    """
    from jarvis.tools.builtin.pdf import reader_version

    version = reader_version()
    fs = settings.filesystem
    if version is None:
        return Check(
            "pdf reading",
            FAIL,
            "the PDF library (pypdf) cannot be imported by the reader process",
            "pip install pypdf   (or reinstall JARVIS: pip install -e .)",
        )
    return Check(
        "pdf reading",
        OK,
        f"pypdf {version}; text only, read-only, up to {fs.max_pdf_bytes // 1_000_000} MB / "
        f"{fs.max_pdf_pages} pages, {fs.pdf_timeout_s:.0f}s and {fs.pdf_max_memory_mb} MB per read",
    )


def _check_ocr(settings: Settings) -> Check:
    """Whether ``ocr_pdf`` can run: the pinned Windows OCR support is installed, and the
    isolated reader process can start the recogniser and see the configured language.

    Asked of a child started exactly the way the tool starts it. WARN, not FAIL, when the support
    is simply absent: it is an optional extra, and the rest of JARVIS -- including ``read_pdf`` --
    works without it; a document with no text layer just cannot be read. FAIL only when it is
    installed and does not work, which is a setup problem with a fix.
    """
    from jarvis.tools.builtin.ocr_pdf import ocr_available, probe_recognisers

    fs = settings.filesystem
    if not fs.ocr_enabled:
        return Check("ocr", OK, "switched off (filesystem.ocr_enabled = false)")
    if sys.platform != "win32":
        return Check(
            "ocr", WARN, "ocr_pdf needs Windows; a PDF with no text layer cannot be read here"
        )
    if not ocr_available():
        return Check(
            "ocr",
            WARN,
            "the OCR support is not installed; a scanned PDF cannot be read",
            "pip install -e .[ocr]   (hash-locked: pip install --require-hashes --no-deps "
            "-r requirements/ocr-windows.txt)",
        )
    languages = probe_recognisers()
    if languages is None:
        return Check(
            "ocr",
            FAIL,
            "installed, but the recogniser would not start in the isolated reader process",
            "pip install --force-reinstall --require-hashes --no-deps "
            "-r requirements/ocr-windows.txt",
        )
    if fs.ocr_language.lower() not in {tag.lower() for tag in languages}:
        return Check(
            "ocr",
            WARN,
            f"no OCR pack for {fs.ocr_language} (installed: {', '.join(languages) or 'none'})",
            "Add the language's OCR pack in Windows settings (Language & region), or set "
            "filesystem.ocr_language",
        )
    return Check(
        "ocr",
        OK,
        f"Windows OCR ({fs.ocr_language}; installed: {', '.join(languages)}); local, read-only, "
        f"contained in a job object; up to {fs.ocr_pages_per_call} pages / {fs.max_ocr_chars:,} "
        f"characters per call, {fs.ocr_timeout_s:.0f}s and {fs.ocr_max_memory_mb} MB per read",
    )


def _check_documents(settings: Settings) -> Check:
    """Whether long documents can be searched: the in-memory, task-scoped index and its limits.

    Nothing to install and nothing to start -- the index is plain Python, and the reading behind
    it is the ``pdf reading`` and ``ocr`` rows above. So this reports the configuration, and warns
    when neither reader could feed it.
    """
    cfg = settings.documents
    if not cfg.enabled:
        return Check("documents", OK, "switched off (documents.enabled = false)")
    from jarvis.tools.builtin.ocr_pdf import ocr_available

    readers = "text layer" + (
        " + OCR" if ocr_available() and settings.filesystem.ocr_enabled else ""
    )
    return Check(
        "documents",
        OK,
        f"searchable index in memory only, released when a task ends ({readers}); up to "
        f"{cfg.max_pages} pages / {cfg.max_chars:,} characters per document, "
        f"{cfg.result_chars:,} characters per result, {cfg.ingest_budget_s:.0f}s per read",
    )


def _check_applications(settings: Settings) -> Check:
    """The application-launch allowlist, and whether each command actually resolves."""
    from jarvis.tools.builtin.applications import _launch_spec, _resolve_command

    allowed = settings.applications.allowed
    if not allowed:
        return Check(
            "application launch",
            WARN,
            "no applications in the allowlist",
            "Add entries under [applications.allowed] in ~/.jarvis/config.toml",
        )

    missing = [
        name for name, spec in allowed.items() if _resolve_command(_launch_spec(spec)[0]) is None
    ]
    if missing:
        return Check(
            "application launch",
            WARN,
            f"{len(allowed)} configured, not found: {', '.join(sorted(missing))}",
            "Fix the command paths in [applications.allowed], or remove those entries",
        )
    names = ", ".join(sorted(allowed))
    return Check("application launch", OK, f"{len(allowed)} application(s): {names}")


def _check_commands(settings: Settings) -> Check:
    """The command policy: are the allowlisted programs and tasks actually runnable?

    WARN, never FAIL: an unresolved entry means that one command is unavailable, not
    that JARVIS is broken. An empty policy is a valid choice (no terminal control).
    """
    from jarvis.tools.command_policy import CommandPolicyError, _resolve_executable

    cfg = settings.commands
    if not cfg.programs and not cfg.tasks and not cfg.processes:
        return Check(
            "command policy",
            WARN,
            "no programs, tasks, or processes configured",
            "Add entries under [commands.*] in ~/.jarvis/config.toml to enable run_command",
        )

    broken: list[str] = []
    for label, program in cfg.programs.items():
        try:
            _resolve_executable(program.executable)
        except CommandPolicyError:
            broken.append(f"program:{label}")
    for label, task in cfg.tasks.items():
        try:
            _resolve_executable(task.command[0] if task.command else "")
        except CommandPolicyError:
            broken.append(f"task:{label}")

    summary = (
        f"{len(cfg.programs)} program(s), {len(cfg.tasks)} task(s), "
        f"{len(cfg.processes)} process(es)"
    )
    if broken:
        return Check(
            "command policy",
            WARN,
            f"{summary}; not resolvable: {', '.join(broken)}",
            "Fix the executable names/paths in [commands.*], or remove those entries",
        )
    return Check("command policy", OK, summary)


def _check_google(settings: Settings) -> Check:
    """Google sign-in: configured? connected? healthy?

    An unconfigured Google integration is optional and OK, not a failure -- JARVIS is
    fully usable without it. Only a state a human has to act on becomes a WARN, and
    only a broken configuration becomes a FAIL.
    """
    from jarvis.google.types import AuthState

    if not settings.google.enabled:
        return Check("google account", OK, "integration disabled in settings")

    try:
        from jarvis.google.service import GoogleAuthService
    except ImportError:
        return Check(
            "google account",
            WARN,
            "the Google auth modules could not be imported",
            'pip install -e ".[google]"',
        )

    try:
        import google_auth_oauthlib  # noqa: F401
    except ImportError:
        return Check(
            "google account",
            WARN,
            "google-auth-oauthlib is not installed",
            'pip install -e ".[google]"  (needed only to sign in)',
        )

    memory = None
    try:
        from jarvis.memory.service import MemoryService

        if settings.memory.enabled:
            memory = MemoryService.open(settings.paths.db_path, settings=settings)
        service = GoogleAuthService(settings, store=memory.store if memory else None)
        status = service.status()
    except Exception as exc:
        return Check("google account", FAIL, str(exc)[:200], "See docs/google-auth.md")
    finally:
        if memory is not None:
            memory.close()

    detail = status.identity.label() if status.identity else status.detail
    by_state = {
        AuthState.DISABLED: (OK, "integration disabled in settings", ""),
        AuthState.NOT_CONFIGURED: (
            OK,
            "not set up (optional)",
            "Run: jarvis google setup   (it finds the downloaded OAuth client for you)",
        ),
        AuthState.NOT_AUTHENTICATED: (
            WARN,
            "configured, but no account is connected",
            "Run: jarvis classroom login",
        ),
        AuthState.AUTHENTICATED: (
            OK,
            f"connected as {detail} ({len(status.scopes)} scope(s))",
            "",
        ),
        AuthState.TOKEN_EXPIRED: (
            OK,
            f"connected as {detail}; access token will refresh on next use",
            "",
        ),
        AuthState.REAUTH_REQUIRED: (
            WARN,
            f"re-authentication needed for {detail}",
            "Run: jarvis google login",
        ),
        AuthState.ERROR: (FAIL, status.detail[:200], status.remediation),
    }
    level, text, fix = by_state.get(status.state, (FAIL, status.detail[:200], ""))
    return Check("google account", level, text, fix)


def _check_classroom(settings: Settings) -> Check:
    """Google Classroom: installed? authorised? which scopes are still missing?

    Optional, like Google itself. Nothing here returns FAIL for "you have not set it
    up" -- an unconfigured Classroom is a capability JARVIS does not have, not a
    machine that is broken. Only a *configured* integration that cannot work is a
    warning worth acting on.
    """
    from jarvis.google.types import AuthState

    if not (settings.google.enabled and settings.google.classroom.enabled):
        return Check("classroom", OK, "integration disabled in settings")

    try:
        from jarvis.google.classroom.service import classroom_client_available
    except ImportError:
        return Check(
            "classroom",
            WARN,
            "the Classroom modules could not be imported",
            'pip install -e ".[classroom]"',
        )

    if not classroom_client_available():
        return Check(
            "classroom",
            OK,
            "not installed (optional)",
            'To read Classroom: pip install -e ".[classroom]"',
        )

    # The Google side has its own check; only report what is specific to Classroom.
    memory = None
    try:
        from jarvis.google.classroom.scopes import CLASSROOM_READONLY_SCOPES
        from jarvis.google.service import GoogleAuthService
        from jarvis.memory.service import MemoryService

        if settings.memory.enabled:
            memory = MemoryService.open(settings.paths.db_path, settings=settings)
        auth = GoogleAuthService(settings, store=memory.store if memory else None)
        status = auth.status()
        granted = set(status.scopes)
        missing = [s for s in CLASSROOM_READONLY_SCOPES if s not in granted]
    except Exception as exc:
        return Check("classroom", WARN, str(exc)[:200], "See docs/classroom.md")
    finally:
        if memory is not None:
            memory.close()

    if status.state in (AuthState.DISABLED, AuthState.NOT_CONFIGURED):
        return Check(
            "classroom",
            OK,
            "waiting on Google sign-in (optional)",
            "Run: jarvis google setup, then jarvis classroom login",
        )
    if not status.connected:
        return Check(
            "classroom",
            OK,
            "no Google account connected (optional)",
            "Run: jarvis classroom login",
        )
    if missing:
        return Check(
            "classroom",
            WARN,
            f"Google connected, but {len(missing)} Classroom scope(s) not granted",
            "Run: jarvis classroom login",
        )
    account = status.identity.label() if status.identity else "the connected account"
    return Check("classroom", OK, f"authorised (read-only) for {account}")


def _check_calendar(settings: Settings) -> Check:
    """Google Calendar: installed? authorised? which scopes are still missing?

    The distinction this exists to draw is between "not set up" and "not authorised".
    Reporting a missing Calendar *scope* as "not configured" would send someone to edit
    settings when what they actually need is one consent screen, so each state below
    names the command that resolves it and no two share a message.

    Optional, like Google itself. Nothing here returns FAIL for "you have not set it
    up" -- that is a capability JARVIS does not have, not a machine that is broken.
    """
    from jarvis.google.types import AuthState

    if not settings.google.enabled:
        return Check("calendar", OK, "Google integration disabled in settings")
    if not settings.google.calendar.enabled:
        return Check("calendar", OK, "integration disabled in settings")

    try:
        from jarvis.google.calendar.service import calendar_client_available
    except ImportError:
        return Check(
            "calendar",
            WARN,
            "the Calendar modules could not be imported",
            'pip install -e ".[calendar]"',
        )

    if not calendar_client_available():
        return Check(
            "calendar",
            OK,
            "not installed (optional)",
            'To read your calendar: pip install -e ".[calendar]"',
        )

    memory = None
    try:
        from jarvis.google.calendar.scopes import CALENDAR_READONLY_SCOPES
        from jarvis.google.service import GoogleAuthService
        from jarvis.google.timezones import resolve_timezone
        from jarvis.memory.service import MemoryService

        if settings.memory.enabled:
            memory = MemoryService.open(settings.paths.db_path, settings=settings)
        auth = GoogleAuthService(settings, store=memory.store if memory else None)
        status = auth.status()
        granted = set(status.scopes)
        missing = [s for s in CALENDAR_READONLY_SCOPES if s not in granted]
        zone = resolve_timezone(settings.google.calendar.timezone, settings.google.timezone)
    except Exception as exc:
        return Check("calendar", WARN, str(exc)[:200], "See docs/calendar.md")
    finally:
        if memory is not None:
            memory.close()

    if status.state in (AuthState.DISABLED, AuthState.NOT_CONFIGURED):
        return Check(
            "calendar",
            OK,
            "waiting on Google sign-in (optional)",
            "Run: jarvis google setup, then jarvis calendar login",
        )
    if not status.connected:
        return Check(
            "calendar",
            OK,
            "no Google account connected (optional)",
            "Run: jarvis calendar login",
        )
    if missing:
        # Deliberately a WARN and not "not configured": the account is connected and
        # the integration is installed. One consent screen is all that is between here
        # and working, and saying so is the whole value of this row.
        return Check(
            "calendar",
            WARN,
            f"Google connected, but {len(missing)} of {len(CALENDAR_READONLY_SCOPES)} "
            "Calendar scope(s) not granted",
            "Run: jarvis calendar login",
        )
    account = status.identity.label() if status.identity else "the connected account"
    return Check("calendar", OK, f"authorised (read-only) for {account}; times in {zone}")


def _check_role_service(
    settings: Settings,
    *,
    name: str,
    enabled: bool,
    role_value: str,
    scopes: tuple[str, ...],
    login: str,
    extra: str,
    docs: str,
) -> Check:
    """The shared doctor row for a role-scoped Google service (Gmail, Drive).

    The distinctions it draws are the ones that send a user to different places:

    * **disabled** or **not installed** -- nothing is wrong, the capability is off;
    * **no account for this role** -- another Google account may well be connected, and
      that is precisely why this is not "Google disconnected". Drive needing a personal
      sign-in says nothing about the college account that Classroom is happily using;
    * **scope missing** -- signed in, one consent screen away;
    * **authorised** -- with the account named, because on a two-account setup "it
      works" is only half the answer.
    """
    from jarvis.google.roles import AccountRole
    from jarvis.google.types import AuthState

    if not settings.google.enabled:
        return Check(name, OK, "Google integration disabled in settings")
    if not enabled:
        return Check(name, OK, "integration disabled in settings")

    try:
        from jarvis.google.service import GoogleAuthService
    except ImportError:
        return Check(name, WARN, "the Google modules could not be imported", extra)

    try:
        import googleapiclient  # noqa: F401
    except ImportError:
        return Check(name, OK, "not installed (optional)", extra)

    role = AccountRole.coerce(role_value)
    if role is None:  # pragma: no cover - the roles are constants
        return Check(name, WARN, f"unknown account role {role_value!r}", docs)

    memory = None
    try:
        from jarvis.memory.service import MemoryService

        if settings.memory.enabled:
            memory = MemoryService.open(settings.paths.db_path, settings=settings)
        auth = GoogleAuthService(settings, store=memory.store if memory else None)
        if not auth.is_configured():
            return Check(
                name,
                OK,
                "waiting on Google setup (optional)",
                f"Run: jarvis google setup, then {login}",
            )
        account = auth.account_for_role(role)
        if account is None:
            # Deliberately not "no Google account": another one may be connected and
            # working. Naming the role is what stops this reading as a global outage.
            return Check(
                name,
                OK,
                f"no {role.value} account connected (optional)",
                f"Run: {login}",
            )
        status = auth.status(account)
        granted = set(status.scopes)
        missing = [s for s in scopes if s not in granted]
        label = status.identity.label() if status.identity else account
    except Exception as exc:
        return Check(name, WARN, str(exc)[:200], docs)
    finally:
        if memory is not None:
            memory.close()

    if status.state is AuthState.REAUTH_REQUIRED:
        return Check(name, WARN, f"re-authentication needed for {label}", f"Run: {login}")
    if missing:
        return Check(
            name,
            WARN,
            f"{label} is connected, but {len(missing)} of {len(scopes)} scope(s) not granted",
            f"Run: {login}",
        )
    return Check(name, OK, f"authorised (read-only) for {label}")


def _check_gmail(settings: Settings) -> Check:
    """Gmail: which account, and is it authorised?"""
    from jarvis.google.gmail.scopes import GMAIL_READONLY_SCOPES
    from jarvis.google.gmail.service import GMAIL_ROLE

    return _check_role_service(
        settings,
        name="gmail",
        enabled=settings.google.gmail.enabled,
        role_value=GMAIL_ROLE.value,
        scopes=GMAIL_READONLY_SCOPES,
        login="jarvis gmail login",
        extra='To read mail: pip install -e ".[gmail]"',
        docs="See docs/gmail-drive.md",
    )


def _check_drive(settings: Settings) -> Check:
    """Drive: which account, and is it authorised?

    Separate from Gmail's row on purpose: they read *different Google accounts*, so one
    can be perfectly healthy while the other has never been connected, and a single
    combined row would make that look like a fault.
    """
    from jarvis.google.drive.scopes import DRIVE_READONLY_SCOPES
    from jarvis.google.drive.service import DRIVE_ROLE

    return _check_role_service(
        settings,
        name="drive",
        enabled=settings.google.drive.enabled,
        role_value=DRIVE_ROLE.value,
        scopes=DRIVE_READONLY_SCOPES,
        login="jarvis drive login",
        extra='To read Drive: pip install -e ".[drive]"',
        docs="See docs/gmail-drive.md",
    )


def _check_drive_staging(settings: Settings) -> Check:
    """Phase 7D: can JARVIS put a copy of approved coursework in the personal Drive?

    A separate row from `drive` because it is a separate *grant*: reading metadata and
    creating app-owned files are different scopes on the same account, and one being
    absent says nothing about the other.
    """
    if not (settings.google.enabled and settings.google.drive.enabled):
        return Check("drive: staging", OK, "Drive integration disabled in settings")

    from jarvis.google.drive.staging import STAGING_ROLE
    from jarvis.google.drive.staging_scopes import DRIVE_STAGING_SCOPES

    return _check_role_service(
        settings,
        name="drive: staging",
        enabled=True,
        role_value=STAGING_ROLE.value,
        scopes=DRIVE_STAGING_SCOPES,
        login="jarvis drive stage-login",
        extra="writes app-created files only, in the personal account",
        docs="See docs/assignments.md",
    )


def _check_submission(settings: Settings) -> Check:
    """Phase 7D: which submission backend is registered, and is it simulated?

    The point of this row is that a person can tell at a glance that nothing here can
    reach their real Classroom. It reports the provider by name and asserts the safety
    property rather than trusting configuration to be right.
    """
    if not (settings.google.enabled and settings.google.classroom.enabled):
        return Check("classroom: submission", OK, "Classroom integration disabled")

    from jarvis.google.classroom.mock_submission import MockClassroomSubmissionProvider
    from jarvis.google.classroom.submission_provider import (
        SubmissionProviderRefused,
        SubmissionProviderRegistry,
    )

    registry = SubmissionProviderRegistry()
    try:
        registry.register(MockClassroomSubmissionProvider())
        provider = registry.require()
    except SubmissionProviderRefused as exc:  # pragma: no cover - a broken build
        return Check("classroom: submission", FAIL, str(exc))

    return Check(
        "classroom: submission",
        OK,
        f"MOCK ONLY ({provider.name}) -- Classroom stays read-only; no live turn-in "
        "exists in this build",
    )


def _check_browser(settings: Settings) -> Check:
    """Browser automation: installed, configured, and are its directories usable?

    Deliberately does **not** launch a browser. A doctor run happens on every start and
    on every "is anything wrong?", and spawning a Chromium each time would make the
    check the most expensive thing in the file and put a browser process on the machine
    as a side effect of asking a question. `jarvis browser status` is the same
    information; `jarvis browser open` is the smoke test.

    The states are separated because they send a user to different places: a missing
    package is a pip install, a missing binary is a `playwright install`, and an
    unwritable directory is neither.
    """
    if not settings.browser.enabled:
        return Check("browser", OK, "integration disabled in settings")

    try:
        from jarvis.browser.driver import chromium_installed, playwright_available
    except ImportError:
        return Check(
            "browser",
            WARN,
            "the browser modules could not be imported",
            'pip install -e ".[browser]"',
        )

    if not playwright_available():
        return Check(
            "browser",
            OK,
            "not installed (optional)",
            'To control a browser: pip install -e ".[browser]"',
        )

    if not chromium_installed():
        return Check(
            "browser",
            WARN,
            "Playwright is installed but Chromium is not downloaded",
            "Run: python -m playwright install chromium",
        )

    # The three directories JARVIS writes into. An unwritable one turns every
    # screenshot and download into a failure at the worst moment, so it is worth
    # finding out here instead.
    for label, directory in (
        ("profile", settings.paths.browser_profile_dir),
        ("downloads", settings.paths.browser_downloads_dir),
        ("screenshots", settings.paths.browser_screenshots_dir),
    ):
        try:
            directory.mkdir(parents=True, exist_ok=True)
            probe = directory / ".jarvis-write-test"
            probe.write_text("", encoding="utf-8")
            probe.unlink()
        except OSError as exc:
            return Check(
                "browser",
                FAIL,
                f"the browser {label} directory is not writable: {str(exc)[:120]}",
                f"Check permissions on {directory}",
            )

    # The profile must not be reachable through the filesystem tools: it holds the
    # cookies of every site the user signs into by hand in JARVIS's browser.
    try:
        from jarvis.tools.fs_sandbox import Sandbox, SandboxError

        sandbox = Sandbox.from_settings(settings)
        try:
            sandbox.resolve(str(settings.paths.browser_profile_dir / "Cookies"))
        except SandboxError:
            pass  # denied, which is the required outcome
        else:
            return Check(
                "browser",
                FAIL,
                "the browser profile is readable through the filesystem tools",
                "This is a bug in JARVIS, not a configuration problem.",
            )
    except Exception:  # pragma: no cover - the sandbox check is best effort
        pass

    mode = "headless" if settings.browser.headless else "visible"
    sites = (
        "the open web"
        if not settings.browser.allowed_origins
        else f"{len(settings.browser.allowed_origins)} allowed origin(s)"
    )
    return Check("browser", OK, f"ready ({mode}, {sites}); not running")


def _check_vision(settings: Settings) -> Check:
    """Can JARVIS look at a page, and does he need to be able to?

    Never a FAIL. Vision is a tie-breaker for verifications that the deterministic checks
    could not settle, so its absence costs some INCONCLUSIVE results and nothing else --
    reporting that as a broken installation would be false. The check exists so that
    "why did it say it could not tell?" has an answer in the same table as everything
    else.
    """
    if not settings.vision.enabled:
        return Check("vision", OK, "visual checking disabled in settings")

    provider = settings.llm.provider
    # Asked of the adapter class rather than assumed from the name, so this stays true
    # if an adapter gains or loses the capability.
    try:
        from jarvis.providers import factory

        supports = bool(factory.provider_supports_vision(provider))
    except Exception:  # pragma: no cover - defensive
        supports = provider == "gemini"

    if not supports:
        return Check(
            "vision",
            OK,
            f"{provider} cannot look at images (visual checks unavailable)",
            "Visual verification needs a vision-capable model: set JARVIS_LLM__PROVIDER=gemini.",
        )

    when = (
        "when a check is inconclusive"
        if settings.vision.verify_when_inconclusive
        else "on request only"
    )
    kept = "kept" if settings.vision.keep_screenshots else "not stored"
    return Check(
        "vision",
        OK,
        f"available via {provider} ({when}, max "
        f"{settings.vision.max_checks_per_workflow}/action, screenshots {kept})",
    )


def _check_router(settings: Settings) -> Check:
    """Which providers JARVIS can route between, and whether it has measured them.

    A WARN only when routing is on and *nothing* is configured, because that is the one
    state where JARVIS genuinely cannot answer. One provider is a working assistant with
    no fallback; the check says so without calling it a fault.
    """
    if not settings.router.enabled:
        return Check("model router", OK, "disabled; using llm.provider directly")

    configured = [p for p in settings.router.providers if settings.provider_configured(p)]
    missing = [p for p in settings.router.providers if p not in configured]

    if not configured:
        return Check(
            "model router",
            WARN,
            "no providers are configured",
            "Set GEMINI_API_KEY (or GROQ_API_KEY / OPENROUTER_API_KEY / "
            "CLOUDFLARE_ACCOUNT_ID + CLOUDFLARE_API_TOKEN) in .env.",
        )

    detail = f"{len(configured)} provider(s): {', '.join(configured)}"

    from jarvis.models.scores import ScoreBook
    from jarvis.models.service import scores_path

    book = ScoreBook.load(scores_path(settings))
    if len(book):
        detail += f"; {len(book)} benchmark score(s)"
    else:
        detail += "; not benchmarked"

    if settings.router.force_model:
        # Worth surfacing: a pinned model is a debugging state that is easy to leave on
        # and then spend a week wondering why routing never happens.
        return Check(
            "model router",
            WARN,
            f"pinned to {settings.router.force_model}",
            "Clear router.force_model to let JARVIS choose per request.",
        )

    fix = ""
    if missing:
        detail += f" (not configured: {', '.join(missing)})"
    if not len(book):
        fix = "Run `jarvis models benchmark` to measure them; routing works without it."
    return Check("model router", OK, detail, fix)


def _check_tasks(settings: Settings) -> Check:
    """Whether planned tasks are being persisted, and whether one is waiting to resume.

    Phase 8B. A planned multi-step task is written to the database step by step, so a
    restart can continue it without re-running finished work. This confirms the store
    is reachable and reports an interrupted task if there is one.
    """
    if not settings.planner.enabled:
        return Check("tasks", OK, "planner disabled; multi-step requests run direct")
    if not settings.memory.enabled:
        return Check(
            "tasks",
            WARN,
            "memory is off, so planned tasks are not persisted or resumable",
            "Enable memory to make interrupted tasks recoverable.",
        )
    try:
        from jarvis.core.tasks.store import TaskStore
        from jarvis.memory.service import MemoryService

        memory = MemoryService.open(settings.paths.db_path, settings=settings)
        try:
            store = TaskStore(memory.store)
            recent = store.recent_tasks(limit=50)
            active = store.active_task()
        finally:
            memory.close()
    except Exception as exc:  # pragma: no cover - a store that will not open
        return Check("tasks", FAIL, f"the task store did not open: {exc}")

    # Phase 8C: a task's contract is only enforceable if every registered tool declares
    # what area it operates in. An undeclared tool is refused inside a scoped task, so a
    # gap here is a bug worth surfacing rather than a silent narrowing.
    try:
        from jarvis.core.permissions.capability import Capability
        from jarvis.tools.builtin import builtin_tools
        from jarvis.tools.registry import ToolRegistry

        registry = ToolRegistry()
        registry.register_all(builtin_tools(include_memory=settings.memory.enabled))
        undeclared = [
            name
            for name, capability in registry.capabilities().items()
            if capability is Capability.UNCLASSIFIED
        ]
    except Exception as exc:  # pragma: no cover - a registry that will not build
        return Check("tasks", FAIL, f"the tool registry did not build: {exc}")
    if undeclared:
        return Check(
            "tasks",
            WARN,
            f"{len(undeclared)} tool(s) declare no capability: {', '.join(undeclared[:4])}",
            "They are refused inside a planned task. Give each a `capability`.",
        )

    detail = f"persisted; {len(recent)} recorded; {len(registry)} tool(s) scoped"
    if active is not None:
        done = len([s for s in active.steps if s.status.finished])
        return Check(
            "tasks",
            WARN,
            f"{detail}; one interrupted ({done}/{len(active.steps)} step(s))",
            "Run `jarvis task resume`, or ask JARVIS to continue it.",
        )
    return Check("tasks", OK, detail)


def _check_dispatch(settings: Settings) -> Check:
    """The Phase 8A conductor: a deterministic route decision per utterance.

    Not a subsystem that can be misconfigured -- it is pure code -- so this only
    confirms it is wired and reports whether the planner it can route to is on. A quick
    self-test on a known utterance catches a broken regex before a turn does.
    """
    from jarvis.core.agent.route import RouteKind, decide_route

    try:
        casual = decide_route("how's it going?", tools=None)
        planned = decide_route(
            "find the project, run the tests, fix the failure, and verify it", tools=None
        )
    except Exception as exc:  # pragma: no cover - a broken pattern
        return Check("dispatch", FAIL, f"route decision raised: {exc}")

    if casual.kind is not RouteKind.CASUAL or planned.kind is not RouteKind.PLANNED_TASK:
        return Check(
            "dispatch",
            FAIL,
            f"self-test wrong: casual->{casual.kind.value}, planned->{planned.kind.value}",
        )

    planner = "planner on" if settings.planner.enabled else "planner off (multi-step runs direct)"
    return Check("dispatch", OK, f"deterministic intent routing active; {planner}")


def _check_resources() -> Check:
    detail_parts: list[str] = []
    status = OK
    fix = ""

    try:
        import psutil

        available_gb = psutil.virtual_memory().available / 1024**3
        detail_parts.append(f"{available_gb:.1f} GB RAM free")
        if available_gb < 2.0:
            status = WARN
            fix = "Whisper plus the wake word model want roughly 1 GB. Close some tabs."
    except Exception:
        detail_parts.append("RAM unknown")

    try:
        free_gb = shutil.disk_usage(sys.prefix).free / 1024**3
        detail_parts.append(f"{free_gb:.1f} GB disk free")
        if free_gb < 3.0:
            status = WARN
            fix = fix or "Models need a couple of gigabytes."
    except OSError:
        detail_parts.append("disk unknown")

    return Check("resources", status, ", ".join(detail_parts), fix)
