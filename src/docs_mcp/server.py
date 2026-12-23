import argparse
from pathlib import Path
from typing import Annotated

from mcp.server import MCPServer
from pydantic import BaseModel, Field

from docs_mcp.chunking import load_folder
from docs_mcp.search import SearchIndex, fastembed_functions

INSTRUCTIONS = """Answer questions using the documents on this server.
Call search_docs first and cite the source of every fact, for example (returns.md:5).
If search_docs finds nothing, say that the documents do not cover it. Do not guess."""


class Passage(BaseModel):
    source: str
    heading: str
    text: str
    similarity: float


class SearchResult(BaseModel):
    found: bool
    passages: list[Passage]


def create_server(folder: Path, index: SearchIndex) -> MCPServer:
    server = MCPServer("docs", instructions=INSTRUCTIONS)
    files = sorted({chunk.file for chunk in index.chunks})

    @server.tool()
    def search_docs(
        query: Annotated[str, Field(min_length=2, max_length=500)],
        limit: Annotated[int, Field(ge=1, le=10)] = 3,
    ) -> SearchResult:
        """Find passages that answer a question. Returns text with its file and line number."""
        hits = index.search(query, limit)
        passages = [
            Passage(
                source=hit.chunk.source,
                heading=hit.chunk.heading,
                text=hit.chunk.text,
                similarity=hit.similarity,
            )
            for hit in hits
        ]
        return SearchResult(found=bool(passages), passages=passages)

    @server.tool()
    def list_docs() -> list[str]:
        """List the available documents."""
        return files

    @server.tool()
    def read_doc(file: str) -> str:
        """Read one whole document. Use a name from list_docs."""
        # Only indexed names are accepted, so "../secret" can never leave the folder.
        if file not in files:
            raise ValueError(f"Unknown document: {file}. Call list_docs to see the names.")
        return (folder / file).read_text(encoding="utf-8")

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="MCP server for a folder of Markdown docs")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--http", action="store_true", help="serve over HTTP instead of stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    chunks = load_folder(args.folder)
    if not chunks:
        parser.error(f"no Markdown files with text in {args.folder}")
    server = create_server(args.folder, SearchIndex(chunks, *fastembed_functions()))

    if args.http:
        server.run("streamable-http", host=args.host, port=args.port)
    else:
        server.run()


if __name__ == "__main__":
    main()
