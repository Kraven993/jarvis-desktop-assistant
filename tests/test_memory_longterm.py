"""The long-term memory store: CRUD, dedup, conflict, provenance, persistence.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_memory_longterm.py
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from jarvis.memory.embeddings import HashingEmbedder
from jarvis.memory.longterm import LongTermMemory, MemoryRejected
from jarvis.memory.store import MemoryStore
from jarvis.memory.types import Confidence, MemoryOrigin, MemoryType


@pytest.fixture
def lt() -> LongTermMemory:
    return LongTermMemory(MemoryStore(":memory:"), HashingEmbedder())


# --- create / read ---------------------------------------------------------


def test_remember_stores_and_returns_a_record(lt: LongTermMemory) -> None:
    """`remember` is the unprivileged entry point: it cannot mint USER provenance.

    Asking for HIGH confidence and USER origin here yields MODEL at MEDIUM, because
    this is the write path arbitrary tool code can reach. The privileged path is
    exercised in `test_only_an_utterance_can_produce_user_provenance` below.
    """
    record = lt.remember(
        "The user prefers Python.",
        type=MemoryType.PREFERENCE,
        confidence=Confidence.HIGH,
        origin=MemoryOrigin.USER,
    )
    assert record.id
    assert record.type is MemoryType.PREFERENCE
    assert record.confidence is Confidence.MEDIUM
    assert record.origin is MemoryOrigin.MODEL
    assert record.active is True
    assert lt.get(record.id) == record


def test_only_an_utterance_can_produce_user_provenance(lt: LongTermMemory) -> None:
    """The privileged writer: content is derived, never supplied."""
    written = lt.remember_user_utterance("I prefer Python", session_id="s1")
    assert len(written) == 1
    assert written[0].origin is MemoryOrigin.USER
    assert written[0].content == "The user prefers Python."


def test_content_is_trimmed_and_length_checked(lt: LongTermMemory) -> None:
    with pytest.raises(MemoryRejected):
        lt.remember("  x ")
    long = lt.remember("y " * 800)
    assert len(long.content) <= 600


def test_importance_is_clamped(lt: LongTermMemory) -> None:
    assert lt.remember("a thing", importance=99).importance == 5
    assert lt.remember("another thing", importance=-4).importance == 1


def test_an_unknown_type_becomes_note(lt: LongTermMemory) -> None:
    assert lt.remember("a thing", type="wat").type is MemoryType.NOTE


def test_list_filters_by_type_and_active(lt: LongTermMemory) -> None:
    lt.remember("pref one", type=MemoryType.PREFERENCE)
    project = lt.remember("proj one", type=MemoryType.PROJECT)
    lt.deactivate(project.id)

    assert {r.content for r in lt.records(type=MemoryType.PREFERENCE)} == {"pref one"}
    assert lt.records(type=MemoryType.PROJECT) == []
    assert len(lt.records(active=None)) == 2


# --- update / forget -----------------------------------------------------


def test_update_changes_fields_and_logs_an_event(lt: LongTermMemory) -> None:
    record = lt.remember("The user likes tea.", importance=2)
    updated = lt.update(record.id, content="The user prefers strong tea.", importance=4)
    assert updated is not None
    assert updated.content == "The user prefers strong tea."
    assert updated.importance == 4
    assert any(e["event"] == "updated" for e in lt.history(record.id))


def test_deactivate_removes_from_normal_retrieval(lt: LongTermMemory) -> None:
    record = lt.remember("The user dislikes dark mode.")
    assert lt.deactivate(record.id) is True
    assert lt.get(record.id) is not None  # still there...
    assert record.id not in {r.id for r in lt.records(active=True)}  # ...just not active
    assert lt.deactivate(record.id) is False  # already gone


def test_a_deactivated_memory_never_comes_back_via_search(lt: LongTermMemory) -> None:
    record = lt.remember("The user's dog is called Biscuit.", type=MemoryType.RELATIONSHIP)
    lt.deactivate(record.id)
    hits = lt.deactivate_matching("dog Biscuit")  # ranking runs over active only
    assert hits == []


# --- deduplication -----------------------------------------------------


def test_an_exact_repeat_reinforces_rather_than_duplicates(lt: LongTermMemory) -> None:
    # LOW then MEDIUM: both are available to an ordinary (MODEL) write, so this still
    # exercises reinforcement rather than the provenance ceiling.
    first = lt.remember("The user prefers Celsius.", confidence=Confidence.LOW)
    second = lt.remember("The user prefers Celsius.", confidence=Confidence.MEDIUM)
    assert second.id == first.id
    assert second.confidence is Confidence.MEDIUM  # reinforced upward
    assert lt.count() == 1


def test_a_close_paraphrase_is_deduplicated(lt: LongTermMemory) -> None:
    lt.remember("The user prefers concise answers.", type=MemoryType.PREFERENCE)
    lt.remember("The user prefers concise replies.", type=MemoryType.PREFERENCE)
    assert lt.count() == 1


def test_a_different_fact_is_not_deduplicated(lt: LongTermMemory) -> None:
    lt.remember("The user prefers Python.", type=MemoryType.PREFERENCE)
    lt.remember("The user lives in Chennai.", type=MemoryType.PERSONAL_FACT)
    assert lt.count() == 2


# --- conflict / supersession ----------------------------------------


def test_a_conflicting_preference_supersedes_the_old_one(lt: LongTermMemory) -> None:
    old = lt.remember("The user prefers the dark theme.", type=MemoryType.PREFERENCE)
    new = lt.remember(
        "The user actually prefers the light theme now.", type=MemoryType.PREFERENCE
    )

    assert new.id != old.id
    refreshed_old = lt.get(old.id)
    assert refreshed_old is not None and refreshed_old.active is False
    assert refreshed_old.superseded_by == new.id
    active_ids = {r.id for r in lt.records(active=True)}
    assert active_ids == {new.id}


def test_supersession_keeps_the_history(lt: LongTermMemory) -> None:
    old = lt.remember("The user prefers tabs for indentation.", type=MemoryType.PREFERENCE)
    lt.remember(
        "The user is switching to spaces for indentation.", type=MemoryType.PREFERENCE
    )
    events = [e["event"] for e in lt.history(old.id)]
    assert "created" in events and "superseded" in events


def test_a_lower_confidence_memory_does_not_supersede_a_higher_one(lt: LongTermMemory) -> None:
    lt.remember("The user prefers Python.", type=MemoryType.PREFERENCE, confidence=Confidence.HIGH)
    lt.remember(
        "The user might prefer Ruby.", type=MemoryType.PREFERENCE, confidence=Confidence.LOW
    )
    contents = {r.content for r in lt.records(active=True)}
    assert "The user prefers Python." in contents


# --- keyed compatibility --------------------------------------------


def test_upsert_keyed_replaces_by_key(lt: LongTermMemory) -> None:
    lt.upsert_keyed(key="preferred_editor", content="vscode")
    lt.upsert_keyed(key="preferred_editor", content="neovim")
    assert lt.count() == 1
    assert lt.get_by_key("preferred_editor").content == "neovim"  # type: ignore[union-attr]


def test_two_different_keys_with_identical_content_coexist(lt: LongTermMemory) -> None:
    lt.upsert_keyed(key="project_a", content="a thing about compilers")
    lt.upsert_keyed(key="project_b", content="a thing about compilers")
    assert lt.count() == 2


# --- privacy at the store layer -----------------------------------


@pytest.mark.parametrize(
    "unsafe",
    [
        "My password is s3cr3t-value-here",
        "the api key is sk-abcdefghijklmnop1234567890",
        "-----BEGIN RSA PRIVATE KEY-----",
    ],
)
def test_the_store_refuses_credentials(lt: LongTermMemory, unsafe: str) -> None:
    with pytest.raises(MemoryRejected):
        lt.remember(unsafe)
    assert lt.count() == 0


# --- persistence / robustness ------------------------------------


def test_memories_survive_a_reconnect(tmp_path: Path) -> None:
    db = tmp_path / "jarvis.db"
    first = LongTermMemory(MemoryStore(db), HashingEmbedder())
    rid = first.remember("The user's timezone is IST.", type=MemoryType.PERSONAL_FACT).id
    first._store.close()

    second = LongTermMemory(MemoryStore(db), HashingEmbedder())
    again = second.get(rid)
    assert again is not None and again.content == "The user's timezone is IST."
    second._store.close()


def test_a_malformed_row_does_not_crash_a_listing(lt: LongTermMemory) -> None:
    lt.remember("a valid memory")
    # Hand-corrupt a row: junk type/confidence, non-numeric importance.
    lt._store.execute(
        "UPDATE memories SET importance = 'abc', type = 'garbage', confidence = 'weird'"
    )
    records = lt.records(active=True)  # from_row must coerce, not raise
    assert records and records[0].type is MemoryType.NOTE
    assert records[0].importance == 3  # clamp_importance fell back to the default


def test_a_broken_embedder_still_lets_a_memory_be_stored() -> None:
    class Exploding:
        name = "boom"
        dim = 8

        def is_available(self) -> bool:
            return True

        def embed(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("no")

    lt = LongTermMemory(MemoryStore(":memory:"), Exploding())
    record = lt.remember("The user prefers dark mode.")
    assert record.id
    assert lt.embedding_coverage() == (0, 1)  # stored, just unembedded


def test_backfill_embeds_unembedded_memories(lt: LongTermMemory) -> None:
    record = lt.remember("The user studies physics.")
    lt._store.execute("DELETE FROM memory_embeddings WHERE memory_id = ?", (record.id,))
    assert lt.embedding_coverage()[0] == 0
    assert lt.backfill_embeddings() == 1
    assert lt.embedding_coverage()[0] == 1


def test_mark_used_bumps_the_counter(lt: LongTermMemory) -> None:
    record = lt.remember("The user prefers metric units.")
    lt.mark_used([record.id])
    lt.mark_used([record.id])
    assert lt.get(record.id).use_count == 2  # type: ignore[union-attr]
    assert lt.get(record.id).last_used_at is not None  # type: ignore[union-attr]
    _ = time.time()
