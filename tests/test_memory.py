"""Memory: schema, sessions, turns, facts, and the working-set window.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_memory.py
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from jarvis.memory.protocol import Turn
from jarvis.memory.service import MemoryService
from jarvis.memory.store import SCHEMA_VERSION, MemoryStore
from jarvis.memory.working import WorkingMemory, estimate_tokens
from jarvis.runtime.errors import MemoryStoreError

# --- store -----------------------------------------------------------------


def test_a_new_database_is_migrated_to_the_current_schema() -> None:
    store = MemoryStore(":memory:")
    assert store.schema_version() == SCHEMA_VERSION
    store.close()


def test_migrations_are_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "jarvis.db"
    MemoryStore(db_path).close()
    reopened = MemoryStore(db_path)
    assert reopened.schema_version() == SCHEMA_VERSION, (
        "reopening an existing database must not re-run migrations"
    )
    reopened.close()


def test_an_unopenable_database_raises_with_a_remedy(tmp_path: Path) -> None:
    directory = tmp_path / "not-a-file"
    directory.mkdir()
    with pytest.raises(MemoryStoreError) as excinfo:
        MemoryStore(directory)
    assert excinfo.value.remediation, "environmental failures must say how to fix them"


# --- episodic --------------------------------------------------------------


def test_turns_round_trip(memory: MemoryService) -> None:
    memory.start_session("s1")
    memory.add_turn("s1", "user", "hello")
    memory.add_turn("s1", "assistant", "Good evening.")

    turns = memory.recent_turns("s1")
    assert [(turn.role, turn.content) for turn in turns] == [
        ("user", "hello"),
        ("assistant", "Good evening."),
    ]


def test_recent_turns_are_oldest_first(memory: MemoryService) -> None:
    """Prompts need chronological order; reversing at each call site invites bugs."""
    memory.start_session("s1")
    for i in range(5):
        memory.add_turn("s1", "user", f"message {i}")

    turns = memory.recent_turns("s1", limit=3)
    assert [turn.content for turn in turns] == ["message 2", "message 3", "message 4"]


def test_sessions_are_isolated(memory: MemoryService) -> None:
    memory.start_session("s1")
    memory.start_session("s2")
    memory.add_turn("s1", "user", "private to one")

    assert memory.recent_turns("s2") == []


def test_restarting_a_session_is_not_an_error(memory: MemoryService) -> None:
    """Resuming after a crash should not need special handling."""
    memory.start_session("s1")
    memory.start_session("s1")
    memory.add_turn("s1", "user", "still here")
    assert len(memory.recent_turns("s1")) == 1


def test_turn_metadata_survives(memory: MemoryService) -> None:
    memory.start_session("s1")
    memory.add_turn("s1", "tool", "result", meta={"tool": "get_time", "ok": True})
    assert memory.recent_turns("s1")[0].meta == {"tool": "get_time", "ok": True}


def test_search_turns_finds_a_substring(memory: MemoryService) -> None:
    memory.start_session("s1")
    memory.add_turn("s1", "user", "my dissertation is about compilers")
    assert len(memory.search_turns("dissertation")) == 1
    assert memory.search_turns("astrophysics") == []


# --- semantic --------------------------------------------------------------


def test_facts_round_trip(memory: MemoryService) -> None:
    memory.remember_fact("preferred_editor", "neovim", category="preference")
    fact = memory.get_fact("preferred_editor")
    assert fact is not None
    assert fact.value == "neovim"
    assert fact.category == "preference"


def test_remembering_the_same_key_updates_rather_than_duplicates(memory: MemoryService) -> None:
    """Two contradictory answers to one question is worse than one corrected answer."""
    memory.remember_fact("preferred_editor", "vscode")
    memory.remember_fact("preferred_editor", "neovim")

    assert len(memory.all_facts()) == 1
    assert memory.get_fact("preferred_editor").value == "neovim"  # type: ignore[union-attr]


def test_fact_keys_are_normalised(memory: MemoryService) -> None:
    memory.remember_fact("Preferred Editor", "neovim")
    assert memory.get_fact("preferred_editor") is not None


def test_an_empty_key_is_rejected(memory: MemoryService) -> None:
    with pytest.raises(ValueError):
        memory.remember_fact("   ", "value")


def test_forget_reports_whether_anything_was_there(memory: MemoryService) -> None:
    memory.remember_fact("temporary", "gone soon")
    assert memory.forget_fact("temporary") is True
    assert memory.forget_fact("temporary") is False


def test_fact_search_matches_on_keywords(memory: MemoryService) -> None:
    memory.remember_fact("preferred_editor", "neovim with a dark theme")
    memory.remember_fact("home_city", "Chennai")

    results = memory.search_facts("which editor do I use")
    assert results
    assert results[0].key == "preferred_editor"


def test_stopwords_do_not_create_spurious_matches(memory: MemoryService) -> None:
    """Without a stopword list, 'what is my editor' would rank every fact containing 'is'."""
    memory.remember_fact("preferred_editor", "neovim")
    memory.remember_fact("home_city", "Chennai is where I live")

    results = memory.search_facts("what is my editor")

    assert [fact.key for fact in results] == ["preferred_editor"], (
        "only the content word 'editor' should have matched"
    )


def test_a_contentless_query_falls_back_to_recent_facts(memory: MemoryService) -> None:
    """Documented behaviour: a query of nothing but stopwords gets recent background."""
    memory.remember_fact("home_city", "Chennai")
    time.sleep(0.01)
    memory.remember_fact("preferred_editor", "neovim")

    results = memory.search_facts("what is that")

    assert [fact.key for fact in results] == ["preferred_editor", "home_city"]


def test_content_words_that_match_nothing_return_nothing(memory: MemoryService) -> None:
    """The recency fallback is only for contentless queries, not for failed searches."""
    memory.remember_fact("home_city", "Chennai")
    assert memory.search_facts("quantum chromodynamics") == []


def test_recency_breaks_ties(memory: MemoryService) -> None:
    memory.remember_fact("project_one", "a project about compilers")
    time.sleep(0.01)
    memory.remember_fact("project_two", "a project about compilers")

    results = memory.search_facts("project compilers")
    assert results[0].key == "project_two", "equally relevant facts should surface the newer one"


# --- working memory --------------------------------------------------------


def _turn(index: int, content: str) -> Turn:
    return Turn(id=index, session_id="s1", role="user", content=content, created_at=0.0)


def test_short_history_is_kept_whole() -> None:
    turns = [_turn(i, "short") for i in range(5)]
    window = WorkingMemory(3000).window(turns)
    assert len(window.turns) == 5
    assert window.dropped == 0


def test_long_history_is_trimmed_from_the_front() -> None:
    turns = [_turn(i, "x" * 400) for i in range(20)]  # ~100 tokens each
    window = WorkingMemory(300).window(turns)

    assert window.dropped > 0
    assert window.turns[-1] is turns[-1], "the most recent turn must always survive"


def test_a_single_oversized_turn_is_still_included() -> None:
    """Dropping what the user just said would be worse than exceeding the budget."""
    turns = [_turn(1, "y" * 100_000)]
    window = WorkingMemory(100).window(turns)
    assert len(window.turns) == 1


def test_token_estimate_is_roughly_proportional() -> None:
    assert estimate_tokens("") == 1
    assert estimate_tokens("a" * 400) == 100
