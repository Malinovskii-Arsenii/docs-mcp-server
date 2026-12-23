from pathlib import Path

import numpy as np
import pytest

from docs_mcp.chunking import load_folder
from docs_mcp.search import SearchIndex, tokenize

DOCS = Path(__file__).parent.parent / "docs"


def fake_embed(texts: list[str]) -> np.ndarray:
    """Word-count vectors: fast, repeatable, and no model download in unit tests."""
    vectors = np.zeros((len(texts), 512))
    for row, text in enumerate(texts):
        for word in tokenize(text):
            vectors[row, sum(ord(c) * 31**i for i, c in enumerate(word)) % 512] += 1
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


@pytest.fixture
def index() -> SearchIndex:
    return SearchIndex(load_folder(DOCS), fake_embed, fake_embed, min_similarity=0.15)
