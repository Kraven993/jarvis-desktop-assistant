"""The built-in tools.

Phase 1 shipped four -- clock, system info, and the memory pair -- to prove the
plumbing: registry, schema validation, permission gate, audit, and the reason/act
loop. Phase 2A added local computer control on that same gate: the filesystem tools
(contained to configured folders) and application launching (from an allowlist).
Phase 2B adds controlled terminal and process control (``run_command``, ``run_task``,
``manage_process``) -- allowlisted programs, vetted arguments, never a shell. Phase 2C
adds persistent semantic memory: ``remember`` / ``recall`` / ``forget`` /
``list_memories`` / ``update_memory`` over a validated store. Phase 3B adds read-only
Google Classroom (``classroom_*``) -- five tools that can list and read, and cannot
submit, grade or change anything. Phase 3C adds read-only Google Calendar
(``calendar_*``) -- four more that answer "what do I have tomorrow?" and cannot create,
move or delete an event. Phase 3D adds read-only Gmail
(``gmail_*``, the college account) and read-only Google Drive metadata (``drive_*``,
the personal account) -- seven more that can search and read, and cannot send, share,
download or delete. Phase 4A adds controlled browser
automation (``browser_*``) -- sixteen tools that can navigate, read and interact, and
cannot run script, read a file, or make a raw request. Phase 4B adds the workflow on top
(``browser_form_inspect`` / ``browser_action_*``): propose, preview, execute only
after the user confirms, then verify. Phase 5 adds vision
(``browser_visual_inspect`` / ``browser_visual_verify``) -- two tools that look at
the page and describe it, and cannot click, type or approve anything. Phase 11E adds
``ask_user`` -- a control-flow marker with no side effect, for saying structurally that
a step or a turn is blocked on the user's answer rather than finished or failed. Phase 13
adds ``assignment_plan`` -- reads one Classroom assignment and proposes a reviewable,
ordered work plan; it holds no executor and cannot write, run or submit anything.
"""

from __future__ import annotations

from jarvis.tools.base import Tool
from jarvis.tools.builtin.applications import OpenApplicationTool, application_tools
from jarvis.tools.builtin.assignments import (
    AssignmentInspectTool,
    AssignmentPlanTool,
    AssignmentResolveTool,
    assignment_tools,
)
from jarvis.tools.builtin.browser import browser_tools
from jarvis.tools.builtin.browser_forms import browser_form_tools
from jarvis.tools.builtin.calendar import calendar_tools
from jarvis.tools.builtin.clarify import AskUserTool
from jarvis.tools.builtin.classroom import classroom_tools
from jarvis.tools.builtin.clock import GetTimeTool
from jarvis.tools.builtin.commands import (
    ManageProcessTool,
    RunCommandTool,
    RunTaskTool,
    command_tools,
)
from jarvis.tools.builtin.documents import documents_tools
from jarvis.tools.builtin.drive import drive_tools
from jarvis.tools.builtin.filesystem import filesystem_tools
from jarvis.tools.builtin.gmail import gmail_tools
from jarvis.tools.builtin.memory_tools import (
    ForgetTool,
    ListMemoriesTool,
    RecallTool,
    RememberTool,
    UpdateMemoryTool,
    memory_tools,
)
from jarvis.tools.builtin.ocr_pdf import ocr_tools
from jarvis.tools.builtin.submission import (
    AssignmentStageToDriveTool,
    AssignmentSubmitMockTool,
    submission_tools,
)
from jarvis.tools.builtin.system_info import SystemInfoTool
from jarvis.tools.builtin.vision import (
    BrowserVisualInspectTool,
    BrowserVisualVerifyTool,
    vision_tools,
)

__all__ = [
    "AskUserTool",
    "AssignmentInspectTool",
    "AssignmentPlanTool",
    "AssignmentResolveTool",
    "AssignmentStageToDriveTool",
    "AssignmentSubmitMockTool",
    "BrowserVisualInspectTool",
    "BrowserVisualVerifyTool",
    "ForgetTool",
    "GetTimeTool",
    "ListMemoriesTool",
    "ManageProcessTool",
    "OpenApplicationTool",
    "RecallTool",
    "RememberTool",
    "RunCommandTool",
    "RunTaskTool",
    "SystemInfoTool",
    "UpdateMemoryTool",
    "application_tools",
    "assignment_tools",
    "browser_form_tools",
    "browser_tools",
    "builtin_tools",
    "calendar_tools",
    "classroom_tools",
    "command_tools",
    "documents_tools",
    "drive_tools",
    "filesystem_tools",
    "gmail_tools",
    "memory_tools",
    "ocr_tools",
    "submission_tools",
    "vision_tools",
]


def builtin_tools(*, include_memory: bool = True) -> list[Tool]:
    """Instantiate the built-in tools.

    ``include_memory`` is false when the memory subsystem is disabled, so the model is
    never offered a tool that can only tell it "memory is off". The filesystem and
    application tools are always registered: they are inert (and say so) until folders
    or applications are configured, and gating on config would just hide capabilities
    the user is one TOML line away from wanting.
    """
    tools: list[Tool] = [GetTimeTool(), SystemInfoTool(), AskUserTool()]
    if include_memory:
        tools.extend(memory_tools())
    tools.extend(filesystem_tools())
    # Only where it can run (Windows, with the pinned OCR distributions): a tool that could
    # only ever fail would just invite the model to try it.
    tools.extend(ocr_tools())
    # Reading a long document by retrieval (search, then read the pages that matter). The text
    # layer needs nothing installed, and OCR is used only where it exists, so always offered.
    tools.extend(documents_tools())
    tools.extend(application_tools())
    tools.extend(command_tools())
    tools.extend(classroom_tools())
    tools.extend(assignment_tools())
    tools.extend(submission_tools())
    tools.extend(calendar_tools())
    tools.extend(gmail_tools())
    tools.extend(drive_tools())
    tools.extend(browser_tools())
    tools.extend(browser_form_tools())
    tools.extend(vision_tools())
    return tools
