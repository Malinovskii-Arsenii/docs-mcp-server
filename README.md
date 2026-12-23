# docs-mcp-server

An MCP server that lets an AI assistant (Claude, Cursor and others) search a folder of Markdown documents and cite the exact file and line. If the documents do not cover a question, the server says so instead of returning a random passage.

Embeddings run locally, so there is no API key and the server does not send your documents to an embedding API. The passages it finds do go to the assistant you connect.

The sample documents describe a fictional bike rental shop.

## Tools

| Tool | What it does |
| --- | --- |
| `search_docs(query, limit)` | Returns the best passages with a source such as `repairs.md:15`, or `found: false` |
| `list_docs()` | Lists the documents |
| `read_doc(file)` | Returns one whole document |

Example result for "What is part BP-310?" (first passage, text shortened):

```json
{
  "source": "repairs.md:15",
  "heading": "Spare parts",
  "text": "Common part codes: BP-204 brake pads for city bikes, BP-310 brake pads for electric bikes..."
}
```

## Run it

You need [uv](https://docs.astral.sh/uv/). The first start downloads the embedding model.

```bash
git clone https://github.com/Malinovskii-Arsenii/docs-mcp-server
cd docs-mcp-server
uv sync
```

Add it to Claude Code (use your own folder instead of `docs` if you like):

```bash
claude mcp add docs -- uv run --directory /path/to/docs-mcp-server docs-mcp docs
```

Or serve it over HTTP with Docker:

```bash
docker build -t docs-mcp .
docker run -p 127.0.0.1:8000:8000 docs-mcp
```

The address is `http://127.0.0.1:8000/mcp`. There is no login, so do not expose it to the internet as it is.

## How search works

1. Each document is split by headings, so one passage covers one topic.
2. A local model (`bge-small-en-v1.5`) compares the meaning of the question and each passage.
3. BM25 keyword search slightly adjusts the order.
4. If the best similarity is below 0.6, the server returns nothing. The exception is a code that exists in the documents, such as `E12` or `CH-118`.

## Search quality

`uv run python evals/run.py` runs two sets of questions with known answers. I tuned the settings on `dev` and kept `test` separate.

| Set | Mode | hit@1 | hit@3 | MRR |
| --- | --- | --- | --- | --- |
| dev, 23 questions | keyword | 0.26 | 0.61 | 0.41 |
| | vector | 0.91 | 1.00 | 0.95 |
| | **hybrid** | **0.91** | **1.00** | **0.96** |
| test, 18 questions | keyword | 0.78 | 0.94 | 0.85 |
| | vector | 0.94 | 1.00 | 0.97 |
| | **hybrid** | **0.94** | **1.00** | **0.97** |

Out-of-scope questions refused: 5 of 7 on dev, 6 of 6 on test.

What I learned from these numbers:

- **The usual hybrid recipe made search worse.** Reciprocal rank fusion with equal weights dropped hit@3 on dev from 1.00 to 0.83. It only looks at positions, so weak keyword matches outvoted confident vector matches. Adding a small BM25 bonus to the vector score fixed that.
- **On this data, hybrid is almost the same as vector alone.** The gain is one hundredth of MRR on dev. I would measure again on a larger set of documents before relying on it.
- **The first test run found a real bug.** The query `CH-118` was refused because a bare code has low similarity. I added the exception for known codes after that, so the test score is no longer fully independent (hit@3 was 0.94 before the fix).

## Limits

- 23 short passages and 41 answerable questions are a small benchmark. The threshold of 0.6 needs to be checked again for other documents.
- Related questions without an answer can pass the threshold, for example "Can I pay with Bitcoin?". The assistant then gets passages about payment, and the server instructions tell it not to guess.
- The index lives in memory and is built at start, so restart the server after changing documents. For a large collection I would move the vectors to pgvector.
- English only, because of the embedding model.

## Tests

```bash
uv run pytest
uv run ruff check .
```

Unit tests use fake embeddings, so they are fast and need no model. CI also runs the quality check and starts the Docker image without network access.
