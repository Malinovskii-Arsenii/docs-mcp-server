import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from docs_mcp.chunking import Chunk

KEYWORD_WEIGHT = 0.02
MIN_SIMILARITY = 0.6
CODE = re.compile(r"[a-z]+-?\d+")
STOP_WORDS = set(
    """
    a about am an and any are as at be by can could did do does for from get had has have how i
    if in is it its me my of on or our should so than that the their then there this to was we
    were what when where which who why will with would you your
    """.split()
)

Embed = Callable[[list[str]], np.ndarray]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    similarity: float


def tokenize(text: str) -> list[str]:
    """Split into words. Codes such as BP-204 stay in one piece."""
    words = re.findall(r"[a-z]+-\d+|[a-z0-9]+", text.lower())
    return [word for word in words if word not in STOP_WORDS]


class KeywordIndex:
    """BM25: finds exact words such as product codes and prices."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [Counter(tokenize(text)) for text in texts]
        self.lengths = [sum(doc.values()) for doc in self.docs]
        self.average = sum(self.lengths) / len(self.lengths)
        self.document_count = Counter(word for doc in self.docs for word in doc)
        self.k1, self.b = k1, b

    def knows_code(self, query: str) -> bool:
        """True if the query names a code from the documents, such as E12 or BP-204."""
        return any(CODE.fullmatch(w) and w in self.document_count for w in tokenize(query))

    def scores(self, query: str) -> np.ndarray:
        result = np.zeros(len(self.docs))
        for word in set(tokenize(query)):
            found_in = self.document_count[word]
            if not found_in:
                continue
            idf = math.log(1 + (len(self.docs) - found_in + 0.5) / (found_in + 0.5))
            for i, doc in enumerate(self.docs):
                count = doc[word]
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average)
                result[i] += idf * count * (self.k1 + 1) / (count + norm)
        return result


class SearchIndex:
    def __init__(
        self,
        chunks: list[Chunk],
        embed_documents: Embed,
        embed_query: Embed,
        min_similarity: float = MIN_SIMILARITY,
        keyword_weight: float = KEYWORD_WEIGHT,
    ):
        if not chunks:
            raise ValueError("No Markdown content to index")
        self.chunks = chunks
        self.embed_query = embed_query
        self.min_similarity = min_similarity
        self.keyword_weight = keyword_weight
        texts = [f"{chunk.heading}\n{chunk.text}" for chunk in chunks]
        self.keywords = KeywordIndex(texts)
        self.vectors = embed_documents(texts)

    def search(self, query: str, limit: int = 3, mode: str = "hybrid") -> list[Hit]:
        similarity = self.vectors @ self.embed_query([query])[0]
        if similarity.max() < self.min_similarity and not self.keywords.knows_code(query):
            return []

        scores = np.zeros(len(self.chunks))
        if mode in ("vector", "hybrid"):
            scores += similarity
        if mode in ("keyword", "hybrid"):
            keywords = self.keywords.scores(query)
            if keywords.max() > 0:
                # Scale BM25 to 0..1, then let it adjust the vector score instead of outvoting it.
                scores += self.keyword_weight * keywords / keywords.max()

        best = [i for i in np.argsort(-scores, kind="stable")[:limit] if scores[i] > 0]
        return [Hit(self.chunks[i], round(float(similarity[i]), 3)) for i in best]


def fastembed_functions(model_name: str = "BAAI/bge-small-en-v1.5") -> tuple[Embed, Embed]:
    """Local embedding model: no API key, documents never leave the machine."""
    from fastembed import TextEmbedding

    model = TextEmbedding(model_name)
    return (
        lambda texts: np.array(list(model.embed(texts))),
        lambda texts: np.array(list(model.query_embed(texts))),
    )
