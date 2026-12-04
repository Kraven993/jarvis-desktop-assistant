"""Vision: an observer, not an actor.

JARVIS can look at a screenshot and say what it sees. That is the whole of it, and the
boundary is structural rather than instructed:

* There is **one** operation, :meth:`VisionService.observe`, and it returns a
  :class:`VisualObservation`. That dataclass has no field naming an element to click, a
  value to type, or an action to take -- so there is nowhere for an instruction to go
  even if the model produced one.
* The request carries **no tools**, so a function call is not something the model could
  emit.
* There is **no loop**. One image in, one observation out; the model has no channel
  through which to ask for another screenshot, a click, or a navigation.
* The questions are a **closed set** (:class:`VisualTask`), each with fixed instruction
  text. There is no free-form prompt parameter, so this is a verification component
  rather than a general vision endpoint with a browser attached.

What an observation may do is settle a verification that deterministic checks could not
decide. What it may never do is authorise anything: the permission broker does not
consult vision, and no confidence score can approve an action or turn a deterministic
failure into a success.

Everything an observation carries is derived from a web page, so ``summary`` and
``evidence`` are untrusted data and are framed as such on the way back to the model.
"""

from __future__ import annotations

from jarvis.vision.images import (
    MAX_IMAGES_PER_REQUEST,
    SUPPORTED_MIME_TYPES,
    BoundedImage,
    ImageRefused,
    prepare,
    sniff,
)
from jarvis.vision.models import (
    VisualObservation,
    VisualState,
    VisualTask,
)
from jarvis.vision.service import VisionService, VisionUnavailable, build_vision_service

__all__ = [
    "MAX_IMAGES_PER_REQUEST",
    "SUPPORTED_MIME_TYPES",
    "BoundedImage",
    "ImageRefused",
    "VisionService",
    "VisionUnavailable",
    "VisualObservation",
    "VisualState",
    "VisualTask",
    "build_vision_service",
    "prepare",
    "sniff",
]
