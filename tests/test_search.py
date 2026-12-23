import pytest

from docs_mcp.chunking import split_markdown
from docs_mcp.search import SearchIndex, tokenize


def test_chunks_keep_heading_and_line():
    chunks = split_markdown("a.md", "# Title\n\n## Prices\nBike $8\n\n## Hours\n9 to 19\n")
    assert [(c.heading, c.source, c.text) for c in chunks] == [
        ("Prices", "a.md:3", "Bike $8"),
        ("Hours", "a.md:6", "9 to 19"),
    ]


def test_text_before_first_heading_is_kept():
    assert split_markdown("a.md", "Intro\n")[0].source == "a.md:1"


def test_codes_stay_in_one_piece():
    assert tokenize("What is the BP-204?") == ["bp-204"]


def test_finds_the_right_section(index):
    assert index.search("electric bike battery charging")[0].chunk.heading == "Charging"


def test_known_code_is_found_even_below_the_threshold(index):
    index.min_similarity = 1.1
    assert index.search("CH-118")[0].chunk.heading == "Spare parts"
    assert index.search("ZZ-999") == []


def test_out_of_scope_question_returns_nothing(index):
    assert index.search("sourdough bread recipe") == []


def test_limit(index):
    assert len(index.search("electric bike", limit=2)) == 2


def test_empty_folder_is_an_error():
    with pytest.raises(ValueError):
        SearchIndex([], None, None)
