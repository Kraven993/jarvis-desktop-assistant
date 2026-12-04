"""The desktop interface.

A client of the event bus and nothing more. It subscribes to the events the pipeline
already publishes, renders them, and offers three ways to act -- start a turn, cancel a
turn, toggle the wake word -- each of which pokes an object the backend owns. It never
calls a tool, never reaches a provider, and cannot bypass the permission broker.

Layout:
    app.py         entry point; binds Qt's loop to asyncio via qasync
    view_model.py  the single bridge: events in, Qt properties out, user actions back
    state.py       maps the event stream onto the visual states (derived, not authoritative)
    approver.py    the permission dialog, behind the existing Approver protocol
    qml/           the interface itself
"""

from __future__ import annotations
