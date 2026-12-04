"""JARVIS -- a voice-driven, tool-using desktop agent.

Layered, each layer depending only downward:

    ui         console rendering and the command line
    voice      capture, endpointing, and the voice turn
    core       the agent loop, the permission gate, the audit record
    tools      what he can do, and the executor that gates it
    memory     conversations and durable facts, in one SQLite file
    providers  the replaceable parts: LLM, speech-to-text, speech, wake word
    runtime    the event bus, logging, and the error hierarchy

Start at :mod:`jarvis.app`, which is the only module that knows how the pieces are
wired together.
"""

from __future__ import annotations

__version__ = "0.1.0"
