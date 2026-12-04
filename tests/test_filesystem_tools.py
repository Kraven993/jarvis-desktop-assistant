"""The filesystem tools: behaviour, limits, and enforcement through the executor.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_filesystem_tools.py

Direct-execute tests check what each tool does. The executor tests at the end check
that the risk levels are actually enforced -- a CONFIRM write cannot happen without an
approval, no matter what the tool would do if called.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis.config.settings import Settings
from jarvis.core.audit.log import AuditLog
from jarvis.core.permissions.risk import RiskLevel
from jarvis.tools.base import ToolCall, ToolContext
from jarvis.tools.builtin.filesystem import (
    CopyFileTool,
    CreateDirectoryTool,
    CreateFileTool,
    DeleteFileTool,
    FileMetadataTool,
    FindFilesTool,
    ListDirectoryTool,
    MoveFileTool,
    ReadFileTool,
    RenameFileTool,
    filesystem_tools,
)
from jarvis.tools.registry import ToolRegistry
from tests.conftest import make_executor


@pytest.fixture
def sandbox_settings(settings: Settings, tmp_path: Path) -> Settings:
    """Settings whose only filesystem root is a throwaway 'space' directory."""
    space = tmp_path / "space"
    space.mkdir()
    settings.filesystem.roots = {"space": space}
    settings.filesystem.include_project_root = False
    return settings


@pytest.fixture
def space(sandbox_settings: Settings) -> Path:
    return next(iter(sandbox_settings.filesystem.roots.values()))


def _ctx(settings: Settings) -> ToolContext:
    return ToolContext(session_id="fs-test", settings=settings)


# --- list_directory --------------------------------------------------------


async def test_list_directory_with_no_path_lists_the_roots(sandbox_settings: Settings) -> None:
    result = await ListDirectoryTool().execute({}, _ctx(sandbox_settings))
    assert result.ok
    assert result.data == {"roots": ["space"]}


async def test_list_directory_distinguishes_files_from_folders(
    sandbox_settings: Settings, space: Path
) -> None:
    (space / "notes.txt").write_text("x", encoding="utf-8")
    (space / "College").mkdir()
    result = await ListDirectoryTool().execute({"path": "space"}, _ctx(sandbox_settings))
    kinds = {item["name"]: item["kind"] for item in result.data["entries"]}
    assert kinds == {"notes.txt": "file", "College": "dir"}


async def test_list_directory_on_a_missing_path_fails_cleanly(sandbox_settings: Settings) -> None:
    result = await ListDirectoryTool().execute({"path": "space/ghost"}, _ctx(sandbox_settings))
    assert not result.ok
    assert "Nothing exists" in result.content


async def test_list_directory_on_a_file_is_redirected(
    sandbox_settings: Settings, space: Path
) -> None:
    (space / "f.txt").write_text("x", encoding="utf-8")
    result = await ListDirectoryTool().execute({"path": "space/f.txt"}, _ctx(sandbox_settings))
    assert not result.ok
    assert "is a file" in result.content


async def test_list_directory_hides_the_trash_folder(
    sandbox_settings: Settings, space: Path
) -> None:
    (space / ".jarvis-trash").mkdir()
    (space / "real.txt").write_text("x", encoding="utf-8")
    result = await ListDirectoryTool().execute({"path": "space"}, _ctx(sandbox_settings))
    names = {item["name"] for item in result.data["entries"]}
    assert names == {"real.txt"}


async def test_unauthorized_path_is_refused_by_every_read_tool(
    sandbox_settings: Settings, tmp_path: Path
) -> None:
    outside = str(tmp_path / "space" / ".." / "elsewhere")
    for tool in (ListDirectoryTool(), FileMetadataTool(), ReadFileTool()):
        args = {"path": outside}
        result = await tool.execute(args, _ctx(sandbox_settings))
        assert not result.ok, tool.name
        assert "outside every folder" in result.content


# --- file_metadata -------------------------------------------------------


async def test_file_metadata_reports_type_and_size(
    sandbox_settings: Settings, space: Path
) -> None:
    (space / "data.bin").write_bytes(b"0123456789")
    result = await FileMetadataTool().execute({"path": "space/data.bin"}, _ctx(sandbox_settings))
    assert result.data["kind"] == "file"
    assert result.data["size_bytes"] == 10


async def test_file_metadata_on_a_directory_has_no_size(
    sandbox_settings: Settings, space: Path
) -> None:
    (space / "d").mkdir()
    result = await FileMetadataTool().execute({"path": "space/d"}, _ctx(sandbox_settings))
    assert result.data["kind"] == "directory"
    assert result.data["size_bytes"] is None


# --- find_files ----------------------------------------------------------


async def test_find_files_matches_a_glob_recursively(
    sandbox_settings: Settings, space: Path
) -> None:
    (space / "a").mkdir()
    (space / "a" / "physics-hw.pdf").write_text("x", encoding="utf-8")
    (space / "b").mkdir()
    (space / "b" / "notes.txt").write_text("x", encoding="utf-8")
    result = await FindFilesTool().execute({"pattern": "*.pdf"}, _ctx(sandbox_settings))
    assert result.ok
    assert [m["path"] for m in result.data["matches"]] == ["space/a/physics-hw.pdf"]


async def test_find_files_is_case_insensitive(sandbox_settings: Settings, space: Path) -> None:
    (space / "Report.PDF").write_text("x", encoding="utf-8")
    result = await FindFilesTool().execute({"pattern": "*report*"}, _ctx(sandbox_settings))
    assert len(result.data["matches"]) == 1


async def test_find_files_skips_excluded_directories(
    sandbox_settings: Settings, space: Path
) -> None:
    (space / "node_modules").mkdir()
    (space / "node_modules" / "junk.txt").write_text("x", encoding="utf-8")
    (space / "keep.txt").write_text("x", encoding="utf-8")
    result = await FindFilesTool().execute({"pattern": "*.txt"}, _ctx(sandbox_settings))
    assert [m["path"] for m in result.data["matches"]] == ["space/keep.txt"]


async def test_find_files_is_bounded_by_max_results(
    sandbox_settings: Settings, space: Path
) -> None:
    for i in range(10):
        (space / f"f{i}.log").write_text("x", encoding="utf-8")
    result = await FindFilesTool().execute(
        {"pattern": "*.log", "max_results": 3}, _ctx(sandbox_settings)
    )
    assert result.data["truncated"] is True
    assert len(result.data["matches"]) == 3


async def test_find_files_reports_no_matches(sandbox_settings: Settings) -> None:
    result = await FindFilesTool().execute({"pattern": "*.nothing"}, _ctx(sandbox_settings))
    assert result.ok
    assert result.data["matches"] == []


# --- read_file -----------------------------------------------------------


async def test_read_file_returns_text(sandbox_settings: Settings, space: Path) -> None:
    (space / "hello.txt").write_text("Good evening, sir.", encoding="utf-8")
    result = await ReadFileTool().execute({"path": "space/hello.txt"}, _ctx(sandbox_settings))
    assert "Good evening, sir." in result.content
    assert result.data["truncated"] is False


async def test_read_file_truncates_at_the_byte_cap(
    sandbox_settings: Settings, space: Path
) -> None:
    sandbox_settings.filesystem.max_read_bytes = 100
    (space / "big.txt").write_text("A" * 5000, encoding="utf-8")
    result = await ReadFileTool().execute({"path": "space/big.txt"}, _ctx(sandbox_settings))
    assert result.data["bytes_read"] == 100
    assert result.data["truncated"] is True
    assert "truncated" in result.content


async def test_read_file_truncates_at_the_line_cap(
    sandbox_settings: Settings, space: Path
) -> None:
    sandbox_settings.filesystem.max_read_lines = 5
    (space / "many.txt").write_text("\n".join(str(n) for n in range(100)), encoding="utf-8")
    result = await ReadFileTool().execute({"path": "space/many.txt"}, _ctx(sandbox_settings))
    assert result.data["truncated"] is True
    assert result.content.count("\n") < 12


async def test_read_file_honours_a_tighter_caller_limit(
    sandbox_settings: Settings, space: Path
) -> None:
    (space / "x.txt").write_text("B" * 1000, encoding="utf-8")
    result = await ReadFileTool().execute(
        {"path": "space/x.txt", "max_bytes": 50}, _ctx(sandbox_settings)
    )
    assert result.data["bytes_read"] == 50


async def test_read_file_refuses_binary(sandbox_settings: Settings, space: Path) -> None:
    (space / "img.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\x00binary")
    result = await ReadFileTool().execute({"path": "space/img.png"}, _ctx(sandbox_settings))
    assert not result.ok
    assert "binary" in result.content


async def test_read_file_on_a_directory_is_redirected(
    sandbox_settings: Settings, space: Path
) -> None:
    (space / "d").mkdir()
    result = await ReadFileTool().execute({"path": "space/d"}, _ctx(sandbox_settings))
    assert not result.ok
    assert "is a folder" in result.content


# --- writes: behaviour ---------------------------------------------------


async def test_create_directory_makes_nested_folders(
    sandbox_settings: Settings, space: Path
) -> None:
    result = await CreateDirectoryTool().execute(
        {"path": "space/College/Semester1"}, _ctx(sandbox_settings)
    )
    assert result.ok
    assert (space / "College" / "Semester1").is_dir()


async def test_create_directory_refuses_an_existing_path(
    sandbox_settings: Settings, space: Path
) -> None:
    (space / "there").mkdir()
    result = await CreateDirectoryTool().execute({"path": "space/there"}, _ctx(sandbox_settings))
    assert not result.ok
    assert "already exists" in result.content


async def test_create_file_writes_content(sandbox_settings: Settings, space: Path) -> None:
    result = await CreateFileTool().execute(
        {"path": "space/todo.md", "content": "- ship phase 2a"}, _ctx(sandbox_settings)
    )
    assert result.ok
    assert (space / "todo.md").read_text(encoding="utf-8") == "- ship phase 2a"


async def test_create_file_will_not_overwrite(sandbox_settings: Settings, space: Path) -> None:
    (space / "keep.txt").write_text("original", encoding="utf-8")
    result = await CreateFileTool().execute(
        {"path": "space/keep.txt", "content": "new"}, _ctx(sandbox_settings)
    )
    assert not result.ok
    assert (space / "keep.txt").read_text(encoding="utf-8") == "original"


async def test_rename_file_changes_the_name_in_place(
    sandbox_settings: Settings, space: Path
) -> None:
    (space / "draft.txt").write_text("x", encoding="utf-8")
    result = await RenameFileTool().execute(
        {"path": "space/draft.txt", "new_name": "final.txt"}, _ctx(sandbox_settings)
    )
    assert result.ok
    assert not (space / "draft.txt").exists()
    assert (space / "final.txt").exists()


async def test_rename_file_rejects_a_path_as_the_new_name(
    sandbox_settings: Settings, space: Path
) -> None:
    (space / "a.txt").write_text("x", encoding="utf-8")
    result = await RenameFileTool().execute(
        {"path": "space/a.txt", "new_name": "../a.txt"}, _ctx(sandbox_settings)
    )
    assert not result.ok
    assert "bare name" in result.content


async def test_move_file_relocates(sandbox_settings: Settings, space: Path) -> None:
    (space / "from").mkdir()
    (space / "to").mkdir()
    (space / "from" / "f.txt").write_text("x", encoding="utf-8")
    result = await MoveFileTool().execute(
        {"source": "space/from/f.txt", "destination": "space/to"}, _ctx(sandbox_settings)
    )
    assert result.ok
    assert (space / "to" / "f.txt").exists()
    assert not (space / "from" / "f.txt").exists()


async def test_copy_file_leaves_the_original(sandbox_settings: Settings, space: Path) -> None:
    (space / "src.txt").write_text("payload", encoding="utf-8")
    result = await CopyFileTool().execute(
        {"source": "space/src.txt", "destination": "space/copy.txt"}, _ctx(sandbox_settings)
    )
    assert result.ok
    assert (space / "src.txt").exists()
    assert (space / "copy.txt").read_text(encoding="utf-8") == "payload"


async def test_move_refuses_to_clobber(sandbox_settings: Settings, space: Path) -> None:
    (space / "a.txt").write_text("a", encoding="utf-8")
    (space / "b.txt").write_text("b", encoding="utf-8")
    result = await MoveFileTool().execute(
        {"source": "space/a.txt", "destination": "space/b.txt"}, _ctx(sandbox_settings)
    )
    assert not result.ok
    assert (space / "b.txt").read_text(encoding="utf-8") == "b"


async def test_writes_reject_unauthorized_destinations(
    sandbox_settings: Settings, space: Path, tmp_path: Path
) -> None:
    (space / "a.txt").write_text("x", encoding="utf-8")
    escape = str(tmp_path / "space" / ".." / "loot.txt")
    result = await MoveFileTool().execute(
        {"source": "space/a.txt", "destination": escape}, _ctx(sandbox_settings)
    )
    assert not result.ok
    assert "outside every folder" in result.content


# --- delete_file: recoverable ------------------------------------------


async def test_delete_file_moves_to_trash_not_unlink(
    sandbox_settings: Settings, space: Path
) -> None:
    (space / "gone.txt").write_text("bring me back", encoding="utf-8")
    result = await DeleteFileTool().execute({"path": "space/gone.txt"}, _ctx(sandbox_settings))
    assert result.ok
    assert not (space / "gone.txt").exists()
    trashed = list((space / ".jarvis-trash").iterdir())
    assert len(trashed) == 1
    assert trashed[0].read_text(encoding="utf-8") == "bring me back"


async def test_delete_file_refuses_the_root_itself(sandbox_settings: Settings) -> None:
    result = await DeleteFileTool().execute({"path": "space"}, _ctx(sandbox_settings))
    assert not result.ok
    assert "root folder" in result.content


async def test_delete_file_refuses_something_already_in_trash(
    sandbox_settings: Settings, space: Path
) -> None:
    trash = space / ".jarvis-trash"
    trash.mkdir()
    (trash / "old.txt").write_text("x", encoding="utf-8")
    result = await DeleteFileTool().execute(
        {"path": "space/.jarvis-trash/old.txt"}, _ctx(sandbox_settings)
    )
    assert not result.ok


# --- disabled filesystem ----------------------------------------------


async def test_tools_are_inert_when_no_roots_configured(settings: Settings) -> None:
    settings.filesystem.roots = {}
    settings.filesystem.include_project_root = False
    result = await ListDirectoryTool().execute({"path": "documents"}, _ctx(settings))
    assert not result.ok
    assert "disabled" in result.content


# --- risk classification --------------------------------------------


def test_risk_levels_are_as_specified() -> None:
    by_name = {tool.name: tool.risk for tool in filesystem_tools()}
    assert by_name == {
        "list_directory": RiskLevel.SAFE,
        "file_metadata": RiskLevel.SAFE,
        "find_files": RiskLevel.LOW,
        "read_file": RiskLevel.LOW,
        "read_pdf": RiskLevel.LOW,  # a reader, like read_file; the parsing runs in a child process
        "create_directory": RiskLevel.CONFIRM,
        "create_file": RiskLevel.CONFIRM,
        "edit_file": RiskLevel.CONFIRM,
        "rename_file": RiskLevel.CONFIRM,
        "move_file": RiskLevel.CONFIRM,
        "copy_file": RiskLevel.CONFIRM,
        "delete_file": RiskLevel.CONFIRM,
    }


def test_every_filesystem_tool_forbids_unknown_arguments() -> None:
    for tool in filesystem_tools():
        assert tool.parameters.get("additionalProperties") is False, tool.name


# --- enforcement through the executor -------------------------------


async def test_a_write_cannot_happen_without_approval(
    sandbox_settings: Settings, space: Path, audit: AuditLog
) -> None:
    registry = ToolRegistry()
    registry.register(CreateFileTool())
    # answers=[] -> the approver says no to everything.
    executor = make_executor(registry, audit, sandbox_settings, answers=[])

    result = await executor.execute(
        ToolCall(
            id="1",
            name="create_file",
            arguments={"path": "space/should-not-exist.txt", "content": "nope"},
        ),
        _ctx(sandbox_settings),
    )
    assert not result.ok
    assert not (space / "should-not-exist.txt").exists()


async def test_an_approved_write_goes_through_the_executor(
    sandbox_settings: Settings, space: Path, audit: AuditLog
) -> None:
    registry = ToolRegistry()
    registry.register(CreateFileTool())
    executor = make_executor(registry, audit, sandbox_settings, answers=[True])

    result = await executor.execute(
        ToolCall(
            id="1",
            name="create_file",
            arguments={"path": "space/approved.txt", "content": "ok"},
        ),
        _ctx(sandbox_settings),
    )
    assert result.ok
    assert (space / "approved.txt").read_text(encoding="utf-8") == "ok"


async def test_a_safe_read_runs_without_a_prompt(
    sandbox_settings: Settings, space: Path, audit: AuditLog
) -> None:
    (space / "r.txt").write_text("read me", encoding="utf-8")
    registry = ToolRegistry()
    registry.register(ReadFileTool())
    # No answers queued at all: if it asked, it would fail.
    executor = make_executor(registry, audit, sandbox_settings, answers=[])

    result = await executor.execute(
        ToolCall(id="1", name="read_file", arguments={"path": "space/r.txt"}),
        _ctx(sandbox_settings),
    )
    assert result.ok
    assert "read me" in result.content


async def test_malformed_arguments_are_rejected_before_execution(
    sandbox_settings: Settings, audit: AuditLog
) -> None:
    registry = ToolRegistry()
    registry.register(ReadFileTool())
    executor = make_executor(registry, audit, sandbox_settings, answers=[])

    result = await executor.execute(
        ToolCall(id="1", name="read_file", arguments={"wrong": "key"}),
        _ctx(sandbox_settings),
    )
    assert not result.ok


# --- LLM -> tool-call -> executor -> result, end to end -------------


async def test_model_can_list_a_directory_through_the_agent_loop(
    sandbox_settings: Settings, space: Path, audit: AuditLog
) -> None:
    from jarvis.core.agent.context import ContextBuilder
    from jarvis.core.agent.loop import AgentLoop
    from jarvis.memory.working import WorkingMemory
    from jarvis.providers.llm.protocol import LLMResponse
    from jarvis.providers.llm.scripted import ScriptedLLM

    (space / "physics.pdf").write_text("x", encoding="utf-8")

    registry = ToolRegistry()
    registry.register(FindFilesTool())
    llm = ScriptedLLM(
        [
            LLMResponse(
                tool_calls=(
                    ToolCall(id="1", name="find_files", arguments={"pattern": "*.pdf"}),
                )
            ),
            LLMResponse(text="I found physics.pdf in space."),
        ]
    )
    agent = AgentLoop(
        llm=llm,
        registry=registry,
        executor=make_executor(registry, audit, sandbox_settings, answers=[]),
        context_builder=ContextBuilder(WorkingMemory(3000)),
        settings=sandbox_settings,
        max_iterations=4,
    )

    result = await agent.run("find my physics assignment", "s1")

    assert result.tool_calls == ["find_files"]
    tool_message = llm.calls[1][-1]
    assert "space/physics.pdf" in tool_message.content
    assert "BEGIN TOOL OUTPUT" in tool_message.content


async def test_a_confirm_write_is_gated_inside_the_loop(
    sandbox_settings: Settings, space: Path, audit: AuditLog
) -> None:
    from jarvis.core.agent.context import ContextBuilder
    from jarvis.core.agent.loop import AgentLoop
    from jarvis.memory.working import WorkingMemory
    from jarvis.providers.llm.protocol import LLMResponse
    from jarvis.providers.llm.scripted import ScriptedLLM

    registry = ToolRegistry()
    registry.register(CreateDirectoryTool())
    llm = ScriptedLLM(
        [
            LLMResponse(
                tool_calls=(
                    ToolCall(id="1", name="create_directory", arguments={"path": "space/College"}),
                )
            ),
            LLMResponse(text="You did not approve that, so the folder was not created."),
        ]
    )
    agent = AgentLoop(
        llm=llm,
        registry=registry,
        executor=make_executor(registry, audit, sandbox_settings, answers=[False]),
        context_builder=ContextBuilder(WorkingMemory(3000)),
        settings=sandbox_settings,
        max_iterations=4,
    )

    await agent.run("make a College folder", "s1")

    assert not (space / "College").exists()
