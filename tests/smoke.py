"""Call a running server the way a real MCP client does: python tests/smoke.py [url]"""

import asyncio
import sys

from mcp import Client


async def main(url: str) -> None:
    async with Client(url) as client:
        found = await client.call_tool("search_docs", {"query": "What is part BP-310?"})
        assert found.structured_content["passages"][0]["source"] == "repairs.md:15", found
        empty = await client.call_tool("search_docs", {"query": "How do I bake bread?"})
        assert empty.structured_content["found"] is False, empty
    print("ok")


asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/mcp"))
