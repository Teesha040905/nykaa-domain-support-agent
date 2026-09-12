import pytest
from fastmcp import Client

from mcp_integration.server import mcp_server


@pytest.mark.asyncio
async def test_mcp_tool_registered():
    async with Client(mcp_server) as client:
        tools = await client.list_tools()
        tool_names = {t.name for t in tools}
        assert "check_order_status_tool" in tool_names


@pytest.mark.asyncio
async def test_mcp_tool_call_known_record():
    async with Client(mcp_server) as client:
        result = await client.call_tool("check_order_status_tool", {"record_id": "ORD0001"})
        data = result.data
        assert data["record_id"] == "ORD0001"
        assert "status" in data
        assert "escalation_score" in data


@pytest.mark.asyncio
async def test_mcp_tool_call_second_record():
    async with Client(mcp_server) as client:
        result = await client.call_tool("check_order_status_tool", {"record_id": "ORD0002"})
        assert result.data["record_id"] == "ORD0002"
