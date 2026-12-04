"""The exception hierarchy.

Every JARVIS error carries an optional ``remediation`` string naming the command or
setting that fixes it. This is deliberate: most failures here are environmental --
a model not downloaded, a key not set, a microphone not present -- and an error that
says only "model not found" costs the reader a web search that the raising code could
have saved them.

Errors that represent *user data* being wrong (a malformed tool argument, an unknown
tool name) are not raised at all. They are turned into failed ``ToolResult`` values so
the model can read them and try again; see ``jarvis.tools.executor``.
"""

from __future__ import annotations


class JarvisError(Exception):
    """Base for everything this project raises on purpose."""

    def __init__(self, message: str, *, remediation: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.remediation = remediation

    def __str__(self) -> str:
        if self.remediation:
            return f"{self.message}\n  → {self.remediation}"
        return self.message


class ConfigError(JarvisError):
    """Settings are missing, contradictory, or point at something that isn't there."""


class ProviderError(JarvisError):
    """A swappable component (LLM, STT, TTS, wake word) failed."""


class ProviderUnavailable(ProviderError):
    """The provider cannot start: optional dependency missing, or service unreachable.

    Distinct from ``ProviderError`` because callers can reasonably fall back to
    another provider on this one, and should not on a genuine runtime failure.
    """


class ModelNotFoundError(ProviderUnavailable):
    """A model file the provider needs is not on disk."""


class PermissionDenied(JarvisError):
    """An action was refused by policy or by the human.

    Raised only where a denial must stop a flow outright. Tool denials do not raise;
    they come back as a failed ``ToolResult`` so the agent can explain itself.
    """


class MemoryStoreError(JarvisError):
    """The memory database could not be opened, migrated, or written.

    Named to avoid shadowing the builtin ``MemoryError``.
    """


class AudioError(JarvisError):
    """Capture or playback failed -- no device, device vanished, wrong format."""
