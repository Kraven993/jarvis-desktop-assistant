"""Following Classroom's page tokens without running away.

Run:  .venv\\Scripts\\python.exe -m pytest tests/test_classroom_pagination.py

The first page is never guaranteed to be the whole answer, and a paging loop with no
brake is a way to burn somebody's API quota. Both halves are pinned here.
"""

from __future__ import annotations

from typing import Any

from jarvis.google.classroom.pagination import Page, collect


class Server:
    """A fake list endpoint that hands out pages in order."""

    def __init__(self, pages: list[Page]) -> None:
        self._pages = pages
        self.tokens_seen: list[str | None] = []
        self.calls = 0

    def __call__(self, token: str | None) -> Page:
        self.tokens_seen.append(token)
        page = self._pages[min(self.calls, len(self._pages) - 1)]
        self.calls += 1
        return page


class EndlessServer:
    """A server that never runs out, handing back a *fresh* token every time.

    Distinct from a server that repeats one token: that is caught by the loop
    detector, and this is what actually exercises the page cap.
    """

    def __init__(self, per_page: int = 1) -> None:
        self._per_page = per_page
        self.calls = 0

    def __call__(self, token: str | None) -> Page:
        self.calls += 1
        return Page(
            items=[{"id": f"{self.calls}-{n}"} for n in range(self._per_page)],
            next_page_token=f"token-{self.calls}",
        )


def _items(*ids: str) -> list[dict[str, Any]]:
    return [{"id": i} for i in ids]


# --- the happy paths ------------------------------------------------------


def test_a_single_page_is_returned_whole() -> None:
    result = collect(Server([Page(_items("a", "b"), None)]))
    assert [i["id"] for i in result.items] == ["a", "b"]
    assert result.truncated is False
    assert result.pages_fetched == 1


def test_multiple_pages_are_followed_and_concatenated() -> None:
    server = Server(
        [
            Page(_items("a", "b"), "tok1"),
            Page(_items("c", "d"), "tok2"),
            Page(_items("e"), None),
        ]
    )
    result = collect(server)
    assert [i["id"] for i in result.items] == ["a", "b", "c", "d", "e"]
    assert result.pages_fetched == 3
    assert result.truncated is False


def test_the_page_token_is_passed_back_to_the_server() -> None:
    server = Server([Page(_items("a"), "tok1"), Page(_items("b"), None)])
    collect(server)
    assert server.tokens_seen == [None, "tok1"]


def test_an_empty_result_is_not_an_error() -> None:
    result = collect(Server([Page([], None)]))
    assert result.items == []
    assert result.truncated is False


def test_an_empty_page_with_a_token_still_advances() -> None:
    """Classroom does return these; stopping on one would lose the rest."""
    server = Server([Page([], "tok1"), Page(_items("a"), None)])
    result = collect(server)
    assert [i["id"] for i in result.items] == ["a"]
    assert result.pages_fetched == 2


# --- the brakes -----------------------------------------------------------


def test_the_page_limit_stops_and_says_it_truncated() -> None:
    result = collect(EndlessServer(), max_pages=3)
    assert result.pages_fetched == 3
    assert result.truncated is True
    assert len(result.items) == 3


def test_the_item_limit_stops_and_says_it_truncated() -> None:
    server = Server([Page(_items(*[str(n) for n in range(50)]), "more")])
    result = collect(server, max_items=10)
    assert len(result.items) == 10
    assert result.truncated is True


def test_a_repeated_page_token_is_treated_as_the_end() -> None:
    """A server looping on one token would otherwise page forever."""
    looping = Server([Page(_items("a"), "same"), Page(_items("b"), "same")])
    result = collect(looping, max_pages=100)
    assert result.pages_fetched == 2
    assert [i["id"] for i in result.items] == ["a", "b"]
    # Every page it offered was seen, so this is complete, not truncated.
    assert result.truncated is False


def test_pagination_cannot_run_away_even_with_a_generous_item_limit() -> None:
    server = EndlessServer()
    result = collect(server, max_pages=5, max_items=1_000_000)
    assert result.pages_fetched == 5
    assert server.calls == 5  # it really did stop calling


def test_both_brakes_are_independent() -> None:
    """Whichever limit is hit first wins."""
    by_items = collect(EndlessServer(per_page=10), max_pages=100, max_items=25)
    assert len(by_items.items) == 25 and by_items.truncated is True

    by_pages = collect(EndlessServer(per_page=1), max_pages=4, max_items=1000)
    assert by_pages.pages_fetched == 4 and by_pages.truncated is True


# --- malformed input ------------------------------------------------------


def test_non_dict_items_are_skipped() -> None:
    server = Server([Page([{"id": "a"}, "junk", None, {"id": "b"}], None)])  # type: ignore[list-item]
    result = collect(server)
    assert [i["id"] for i in result.items] == ["a", "b"]


def test_an_error_from_the_server_propagates() -> None:
    """Pagination does not swallow API failures; the service layer decides."""
    import pytest

    def boom(token: str | None) -> Page:
        raise RuntimeError("500 from Google")

    with pytest.raises(RuntimeError):
        collect(boom)
