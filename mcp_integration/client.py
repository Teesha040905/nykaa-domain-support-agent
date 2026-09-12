"""
Separate MCP client process. Connects to the running MCP server over HTTP
(/mcp) and calls check_order_status_tool for at least two different record
IDs, printing standardized responses.

The server must already be running:
    python -m mcp_integration.server

Then run the client in a separate process:
    python -m mcp_integration.client
"""

import asyncio
import json
import os

from fastmcp import Client

MCP_HOST = os.environ.get("MCP_HOST", "127.0.0.1")
MCP_PORT = int(os.environ.get("MCP_PORT", "8765"))
MCP_URL = f"http://{MCP_HOST}:{MCP_PORT}/mcp"

RECORD_IDS = ["ORD0001", "ORD0002"]


async def call_order_status(record_id: str) -> dict:
    async with Client(MCP_URL) as client:
        result = await client.call_tool("check_order_status_tool", {"record_id": record_id})
        return result.data


async def main():
    results = {}
    for record_id in RECORD_IDS:
        data = await call_order_status(record_id)
        results[record_id] = data
        print(f"Order {record_id}: {json.dumps(data, indent=2)}")
    return results


if __name__ == "__main__":
    asyncio.run(main())
