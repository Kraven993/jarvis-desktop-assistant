r"""The lexical passage index: deterministic, bounded, and right about *which page*.

    .venv\Scripts\python.exe -m pytest tests/test_documents_index.py -q

No PDF, no tool and no model here: the index is pure text in, ranked passages out. What is pinned
is what a step relies on -- that the page whose text answers the question outranks pages that
merely share words with it; that the same query gives the same order every time; that a passage
is never longer than its bound; that a heading labels the text under it and is never dropped.
"""

from __future__ import annotations

import pytest

from jarvis.documents import index as ix
from jarvis.documents.index import (
    Query,
    build_index,
    is_heading,
    outline,
    split_page,
    stem,
    tokens_of,
)

# =============================================================================================
# Words
# =============================================================================================


@pytest.mark.parametrize(
    ("word", "stemmed"),
    [
        ("policies", "policy"),
        ("chunks", "chunk"),
        ("chunking", "chunk"),
        ("stored", "stor"),
        ("class", "class"),
        ("process", "process"),
        ("is", "is"),
        ("bus", "bus"),
        ("embeddings", "embedding"),
        ("marks", "mark"),
        ("ies", "ies"),
    ],
)
def test_stemming_is_light_and_deterministic(word: str, stemmed: str) -> None:
    assert stem(word) == stemmed
    assert stem(stem(word)) == stem(word) or word in ("embeddings", "chunking")


def test_tokens_drop_stop_words_unless_asked_to_keep_them() -> None:
    assert tokens_of("The retention of the vector stores") == ["retention", "vector", "store"]
    assert tokens_of("what is the", keep_stop=True) == ["what", "is", "the"]
    assert tokens_of("") == []


def test_a_query_of_only_stop_words_still_searches_for_them() -> None:
    query = Query.parse("what is the")

    assert query.terms == ["what", "is", "the"] and not query.empty()


def test_quoted_phrases_are_kept_whole_and_their_words_are_also_terms() -> None:
    query = Query.parse('retention "vector store" policy')

    assert query.phrases == [["vector", "store"]]
    assert query.terms == ["retention", "policy", "vector", "store"]
    assert Query.parse("").empty() and Query.parse("   ").empty()


# =============================================================================================
# Headings and passages
# =============================================================================================


@pytest.mark.parametrize(
    "line",
    [
        "Unit 5: Retrieval-Augmented Generation",
        "Assignment Task 3 (10 marks)",
        "Question 4",
        "Q2. Describe the roles of chunking",
        "1.2 Data retention",
        "4. Evaluation",
        "MARKING RUBRIC",
        "Table 1: model comparison",
        "Retention Policy Design",
        "Summary",
    ],
)
def test_heading_shaped_lines_are_recognised(line: str) -> None:
    assert is_heading(line)


@pytest.mark.parametrize(
    "line",
    [
        "",
        "   ",
        "----",
        "12345",
        "this is an ordinary sentence in the middle of a paragraph that goes on.",
        "a lower case fragment",
        "Assignment tasks are listed at the end of each unit, with their marks.",
        "Q2. Describe the roles of chunking, embedding and the vector store.",
        "x" * 200,
        "The retrieval model selects passages that are relevant to the query and then, after a "
        "while, more.",
    ],
)
def test_ordinary_text_is_not_a_heading(line: str) -> None:
    assert not is_heading(line)


def test_passages_are_bounded_whatever_the_layout() -> None:
    page = "word " * 2_000  # one very long line
    passages, _ = split_page(1, page, "", 0)

    assert passages and all(len(p.text) <= ix.PASSAGE_MAX for p in passages)
    assert " ".join(p.text.replace("\n", " ") for p in passages).split() == page.split()


def test_a_page_of_short_lines_is_grouped_into_passages_near_the_target() -> None:
    page = "\n".join(f"line number {i} of the page with some words" for i in range(60))

    passages, _ = split_page(3, page, "", 10)

    assert len(passages) > 3
    assert [p.index for p in passages] == list(range(10, 10 + len(passages)))
    assert all(p.page == 3 for p in passages)
    assert all(len(p.text) <= ix.PASSAGE_MAX for p in passages)


def test_a_heading_starts_a_passage_and_labels_everything_under_it() -> None:
    page = (
        "Introduction\nSome opening words here.\nAssignment Task 2 (10 marks)\nCompare two things."
    )

    passages, section = split_page(1, page, "", 0)

    assert [p.section for p in passages] == ["Introduction", "Assignment Task 2 (10 marks)"]
    assert section == "Assignment Task 2 (10 marks)"
    assert passages[1].text.startswith("Assignment Task 2")


def test_the_section_in_force_carries_across_pages() -> None:
    index = build_index({1: "Chapter 1 Basics\nfirst words", 2: "continuing text with no heading"})

    assert [p.section for p in index.passages] == ["Chapter 1 Basics", "Chapter 1 Basics"]


def test_blank_pages_and_blank_lines_produce_nothing() -> None:
    assert split_page(1, "", "", 0) == ([], "")
    assert split_page(1, "\n\n   \n", "", 0)[0] == []
    assert build_index({}).search(Query.parse("anything")) == []


def test_outline_lists_headings_in_page_order_and_is_bounded() -> None:
    pages = {n: f"Chapter {n} Title\nbody text {n}" for n in range(1, 40)}

    found = outline(pages, limit=5)

    assert [p for p, _ in found] == [1, 2, 3, 4, 5]
    assert found[0] == (1, "Chapter 1 Title")
    assert len(outline(pages, limit=100)) == 39


# =============================================================================================
# Ranking: the right page wins
# =============================================================================================


def _doc() -> dict[int, str]:
    """A 30-page document: decoys share words with the answer; one page has the answer."""
    pages = {
        n: f"General notes {n}\nThis page covers unrelated material about topic {n}."
        for n in range(1, 31)
    }
    pages[2] = "Glossary\nA vector is a list of numbers. A store keeps things. Policy means a rule."
    pages[4] = "Retention in databases\nData retention means keeping rows for a period of time."
    pages[9] = "Vector stores\nA vector store holds embeddings for nearest neighbour search."
    pages[21] = "Vector stores again\nAnother vector store paragraph, about indexes and recall."
    pages[17] = (
        "Assignment Task 3 (10 marks)\n"
        "Design a retention policy for a private vector store and explain who may delete data."
    )
    return pages


def test_the_page_that_answers_outranks_pages_that_only_share_words() -> None:
    hits = build_index(_doc()).search(Query.parse("retention policy vector store"))

    assert hits[0].passage.page == 17
    assert {h.passage.page for h in hits[:5]} >= {17, 9, 21}
    assert 4 in {h.passage.page for h in hits}  # a partial match is found, but lower


def test_a_quoted_phrase_beats_the_same_words_scattered() -> None:
    hits = build_index(_doc()).search(Query.parse('"retention policy"'))

    assert hits[0].passage.page == 17
    assert hits[0].score > hits[-1].score


def test_a_heading_match_counts_for_more_than_body_text_alone() -> None:
    pages = {
        1: "Notes\nA remark mentioning marks and assignments in passing.",
        2: "Assignment Task 1 (5 marks)\nExplain chunk size.",
    }

    hits = build_index(pages).search(Query.parse("assignment marks"))

    assert hits[0].passage.page == 2


def test_more_of_the_query_beats_more_repeats_of_one_word() -> None:
    pages = {1: "vector " * 40, 2: "vector store retention policy"}

    hits = build_index(pages).search(Query.parse("vector store retention policy"))

    assert hits[0].passage.page == 2


def test_the_same_term_in_many_sections_returns_each_section_labelled() -> None:
    hits = build_index(_doc()).search(Query.parse("vector store"))

    sections = {h.passage.section for h in hits}
    assert {"Vector stores", "Vector stores again"} <= sections


def test_a_table_row_is_found_by_its_cells() -> None:
    pages = {
        1: "Table 1: model comparison\nModel  Parameters  Context  Licence\n"
        "Gamma-70B  70 billion  32,768  Restricted\nDelta-Mini  1.5 billion  4,096  Open",
        2: "Prose about parameters and licences in general terms.",
    }

    hits = build_index(pages).search(Query.parse("gamma 70b restricted licence"))

    assert hits[0].passage.page == 1 and "Gamma-70B" in hits[0].passage.text


def test_words_with_no_match_return_nothing_not_the_closest_noise() -> None:
    assert build_index(_doc()).search(Query.parse("zebra quantum")) == []


# =============================================================================================
# Determinism, filters, per-page cap
# =============================================================================================


def test_the_same_query_gives_the_same_order_every_time() -> None:
    index = build_index(_doc())
    runs = [
        [
            (h.passage.page, h.passage.index, h.score)
            for h in index.search(Query.parse("vector store"))
        ]
        for _ in range(5)
    ]
    rebuilt = [
        (h.passage.page, h.passage.index, h.score)
        for h in build_index(_doc()).search(Query.parse("vector store"))
    ]

    assert all(r == runs[0] for r in runs) and runs[0] == rebuilt


def test_equal_scores_are_ordered_by_page_then_position() -> None:
    pages = {n: "identical words on every page" for n in (5, 3, 9, 1)}

    hits = build_index(pages).search(Query.parse("identical words"))

    assert [h.passage.page for h in hits] == [1, 3, 5, 9]


def test_page_filters_restrict_the_search() -> None:
    index = build_index(_doc())

    assert {h.passage.page for h in index.search(Query.parse("vector store"), first_page=10)} == {
        21,
        17,
    }
    assert {h.passage.page for h in index.search(Query.parse("vector store"), last_page=9)} <= {
        2,
        9,
    }
    assert index.search(Query.parse("vector store"), first_page=25) == []
    assert index.search(Query.parse("vector store"), first_page=9, last_page=9)[0].passage.page == 9


def test_no_page_may_crowd_out_the_rest() -> None:
    pages = {
        1: "\n".join(f"vector store line {i} " + "filler " * 30 for i in range(40)),
        2: "one vector store mention",
    }

    hits = build_index(pages).search(Query.parse("vector store"), per_page=2)

    assert [h.passage.page for h in hits].count(1) == 2 and 2 in [h.passage.page for h in hits]


def test_scores_are_positive_rounded_and_descending() -> None:
    hits = build_index(_doc()).search(Query.parse("retention policy vector store"))

    scores = [h.score for h in hits]
    assert all(s > 0 for s in scores) and scores == sorted(scores, reverse=True)
    assert all(s == round(s, 4) for s in scores)


# =============================================================================================
# Each signal is decisive somewhere
# =============================================================================================


def test_passage_size_is_bounded_by_a_number_not_by_a_constant_that_could_change_with_it() -> None:
    assert ix.PASSAGE_MAX == 900 and ix.PASSAGE_TARGET == 450
    passages, _ = split_page(1, "word " * 5_000, "", 0)

    assert max(len(p.text) for p in passages) <= 900


def test_covering_more_of_the_query_can_beat_a_higher_raw_score_on_fewer_terms() -> None:
    """Page 1 has the one rare word; pages 2-5 have the two commoner ones. On raw BM25 alone page 1
    is first; a passage that answers more of the question must be."""
    pages = {1: "alpha"}
    pages.update({n: "beta gamma" for n in range(2, 6)})
    pages.update({n: "zeta zeta" for n in range(6, 18)})

    hits = build_index(pages).search(Query.parse("alpha beta gamma"))

    assert hits[0].passage.page == 2
    assert 1 in [h.passage.page for h in hits] and hits[0].score > hits[-1].score
    assert [h.passage.page for h in hits].index(1) > 0


def test_an_exact_phrase_beats_the_same_words_in_another_order_even_on_a_later_page() -> None:
    pages = {1: "the policy for retention is short", 2: "the retention policy is short"}

    hits = build_index(pages).search(Query.parse('"retention policy"'))

    assert [h.passage.page for h in hits] == [2, 1]
    assert hits[0].score > hits[1].score


def test_a_word_in_the_section_heading_lifts_a_passage_above_the_same_word_in_plain_text() -> None:
    pages = {
        1: "Notes\nThe budget is discussed here in passing and at some length elsewhere.",
        2: "Budget planning\nThe figures are discussed here in passing and at length elsewhere.",
    }

    hits = build_index(pages).search(Query.parse("budget"))

    assert hits[0].passage.page == 2 and hits[0].passage.section == "Budget planning"
