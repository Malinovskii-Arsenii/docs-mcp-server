import asyncio

import pytest
from conftest import DOCS
from mcp import Client

from docs_mcp.server import create_server


@pytest.fixture
def call(index):
    def run(tool, arguments=None):
        async def session():
            async with Client(create_server(DOCS, index)) as client:
                return await client.call_tool(tool, arguments or {})

        return asyncio.run(session())

    return run


def test_search_returns_a_citable_source(call):
    result = call("search_docs", {"query": "flat tire tube"}).structured_content
    assert result["found"] is True
    assert result["passages"][0]["source"] == "repairs.md:9"


def test_search_says_when_nothing_is_found(call):
    result = call("search_docs", {"query": "sourdough bread recipe"}).structured_content
    assert result == {"found": False, "passages": []}


def test_list_and_read(call):
    assert "safety.md" in call("list_docs").structured_content["result"]
    assert "Theft" in call("read_doc", {"file": "safety.md"}).structured_content["result"]


@pytest.mark.parametrize("file", ["../README.md", "/etc/passwd", "missing.md"])
def test_read_doc_cannot_leave_the_folder(call, file):
    assert call("read_doc", {"file": file}).is_error


def test_limit_is_validated(call):
    assert call("search_docs", {"query": "bike", "limit": 99}).is_error
