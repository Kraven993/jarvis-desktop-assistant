"""The event bus, the error hierarchy, and configuration loading.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_runtime.py
"""

from __future__ import annotations

import tomllib
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from jarvis.config.settings import Settings, load_settings
from jarvis.core.permissions.risk import RiskLevel
from jarvis.runtime.bus import EventBus
from jarvis.runtime.errors import ConfigError, JarvisError, ProviderUnavailable
from jarvis.runtime.events import AgentReplyReady, Event, TurnFailed

# --- bus -------------------------------------------------------------------


async def test_subscriber_receives_its_event_type(bus: EventBus) -> None:
    seen: list[Event] = []
    bus.subscribe(AgentReplyReady, seen.append)

    await bus.publish(AgentReplyReady(text="hello", latency_s=0.1, iterations=1))

    assert len(seen) == 1


async def test_subscriber_does_not_receive_other_types(bus: EventBus) -> None:
    seen: list[Event] = []
    bus.subscribe(AgentReplyReady, seen.append)

    await bus.publish(TurnFailed(stage="stt", error="nope"))

    assert seen == []


async def test_subscribing_to_the_base_type_receives_everything(bus: EventBus) -> None:
    seen: list[Event] = []
    bus.subscribe(Event, seen.append)

    await bus.publish(TurnFailed(stage="stt", error="nope"))
    await bus.publish(AgentReplyReady(text="hi", latency_s=0.0, iterations=1))

    assert len(seen) == 2


async def test_async_handlers_are_awaited(bus: EventBus) -> None:
    seen: list[str] = []

    async def handler(event: AgentReplyReady) -> None:
        seen.append(event.text)

    bus.subscribe(AgentReplyReady, handler)
    await bus.publish(AgentReplyReady(text="async", latency_s=0.0, iterations=1))

    assert seen == ["async"], "publish must not return before async handlers have run"


async def test_a_failing_subscriber_does_not_break_the_others(bus: EventBus) -> None:
    """This is the property the whole system leans on: a broken UI must not kill a turn."""
    seen: list[str] = []

    def broken(event: AgentReplyReady) -> None:
        raise RuntimeError("this handler is bad")

    bus.subscribe(AgentReplyReady, broken)
    bus.subscribe(AgentReplyReady, lambda event: seen.append(event.text))

    await bus.publish(AgentReplyReady(text="survived", latency_s=0.0, iterations=1))

    assert seen == ["survived"]


async def test_a_failing_async_subscriber_does_not_break_the_others(bus: EventBus) -> None:
    seen: list[str] = []

    async def broken(event: AgentReplyReady) -> None:
        raise RuntimeError("async handler is bad")

    bus.subscribe(AgentReplyReady, broken)
    bus.subscribe(AgentReplyReady, lambda event: seen.append(event.text))

    await bus.publish(AgentReplyReady(text="survived", latency_s=0.0, iterations=1))

    assert seen == ["survived"]


async def test_unsubscribe_stops_delivery(bus: EventBus) -> None:
    seen: list[Event] = []
    unsubscribe = bus.subscribe(AgentReplyReady, seen.append)

    unsubscribe()
    await bus.publish(AgentReplyReady(text="hi", latency_s=0.0, iterations=1))

    assert seen == []
    assert bus.subscriber_count() == 0


def test_unsubscribing_twice_is_harmless(bus: EventBus) -> None:
    unsubscribe = bus.subscribe(AgentReplyReady, lambda event: None)
    unsubscribe()
    unsubscribe()


def test_events_are_immutable() -> None:
    """Frozen so one subscriber cannot mutate an event another is about to read."""
    event = AgentReplyReady(text="hi", latency_s=0.0, iterations=1)
    with pytest.raises(FrozenInstanceError):
        event.text = "tampered"  # type: ignore[misc]


# --- errors ----------------------------------------------------------------


def test_errors_carry_their_remedy() -> None:
    error = JarvisError("the thing is missing", remediation="Run: fetch the thing")
    assert "Run: fetch the thing" in str(error), (
        "environmental failures should not cost the reader a web search"
    )


def test_errors_without_a_remedy_read_normally() -> None:
    assert str(JarvisError("just broken")) == "just broken"


def test_provider_unavailable_is_a_provider_error() -> None:
    """Callers fall back to another provider on Unavailable, but not on a genuine failure."""
    from jarvis.runtime.errors import ProviderError

    assert issubclass(ProviderUnavailable, ProviderError)


# --- settings --------------------------------------------------------------


def test_defaults_load_without_any_environment(settings: Settings) -> None:
    assert settings.llm.provider == "gemini"
    assert settings.audio.sample_rate == 16000
    assert settings.audio.frame_size == 1280, "openWakeWord requires 80 ms frames"


def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JARVIS_LLM__PROVIDER", "ollama")
    assert load_settings().llm.provider == "ollama"


def test_keyword_overrides_beat_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI flags must win, without the CLI having to mutate os.environ."""
    monkeypatch.setenv("JARVIS_LLM__PROVIDER", "ollama")
    assert load_settings(llm={"provider": "scripted"}).llm.provider == "scripted"


def test_config_toml_loads_despite_a_windows_byte_order_mark(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A BOM in config.toml must not break startup.

    Windows adds one almost by accident -- Notepad's "UTF-8 with BOM", PowerShell 5.1's
    ``Set-Content -Encoding utf8``, several editors. ``tomllib`` reads bytes and treats
    the mark as content, so the file died on its very first character with "Invalid
    statement (at line 1, column 1)" -- which names neither the cause nor the remedy,
    and sends you hunting through a config that looks perfectly correct on screen.
    """
    monkeypatch.delenv("JARVIS_LLM__PROVIDER", raising=False)
    (isolated_home / "config.toml").write_bytes(
        b"\xef\xbb\xbf" + b'[llm]\nprovider = "scripted"\n'
    )

    # _env_file=None on purpose: a developer with a real .env in the repo root would
    # otherwise have it outrank config.toml, and this test would quietly measure their
    # machine rather than the TOML source it exists to check.
    assert Settings(_env_file=None).llm.provider == "scripted"  # type: ignore[call-arg]


def test_config_toml_still_loads_without_a_byte_order_mark(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The control: the fix must not depend on a BOM being there."""
    monkeypatch.delenv("JARVIS_LLM__PROVIDER", raising=False)
    (isolated_home / "config.toml").write_bytes(b'[llm]\nprovider = "ollama"\n')

    # _env_file=None on purpose: a developer with a real .env in the repo root would
    # otherwise have it outrank config.toml, and this test would quietly measure their
    # machine rather than the TOML source it exists to check.
    assert Settings(_env_file=None).llm.provider == "ollama"  # type: ignore[call-arg]


def test_genuinely_malformed_config_still_raises(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tolerating a BOM must not slide into tolerating broken TOML."""
    monkeypatch.delenv("JARVIS_LLM__PROVIDER", raising=False)
    (isolated_home / "config.toml").write_bytes(b"this is not valid toml at all\n")

    with pytest.raises(tomllib.TOMLDecodeError):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_jarvis_home_redirects_all_state(isolated_home: object) -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.paths.db_path.parent == isolated_home
    assert settings.paths.log_dir.parent == isolated_home


def test_unprefixed_env_vars_cannot_hijack_settings(
    isolated_home: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: nested sections must not read the environment on their own account.

    When they were `BaseSettings` rather than `BaseModel`, `PathSettings.home` picked up
    a bare `HOME` variable -- which exists in Git Bash, WSL and most CI runners -- and
    silently moved the database, the logs and the models somewhere nobody chose.
    """
    monkeypatch.setenv("HOME", "C:/somewhere/else")
    monkeypatch.setenv("MODEL", "hijacked")
    monkeypatch.setenv("PROVIDER", "hijacked")

    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.paths.home == isolated_home
    assert settings.llm.provider == "gemini"
    assert settings.stt.model == "base.en"


def test_the_api_key_is_a_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stray print of the settings object must not leak a key."""
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-value")
    settings = load_settings()
    assert "super-secret-value" not in repr(settings)
    assert settings.gemini_api_key.get_secret_value() == "super-secret-value"  # type: ignore[union-attr]


def test_a_missing_key_explains_how_to_get_one(settings: Settings) -> None:
    with pytest.raises(ConfigError) as excinfo:
        settings.require_gemini_key()
    assert "aistudio.google.com" in str(excinfo.value)


def test_risk_overrides_parse_from_strings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JARVIS_PERMISSIONS__OVERRIDES", '{"get_time": "confirm"}')
    settings = load_settings()
    assert settings.permissions.overrides["get_time"] is RiskLevel.CONFIRM
