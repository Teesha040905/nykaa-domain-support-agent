"""
Private local MCP server exposing check_order_status as an MCP tool over
HTTP transport, at the /mcp endpoint.

NOTE on naming: this package is named `mcp_integration` (not `mcp`) because
a top-level `mcp/` package in this repo would shadow the real `mcp` SDK
package that `fastmcp` depends on internally (verified: `import mcp` from
inside this repo's root resolved to our own package instead of the
installed SDK). Renaming avoids that import collision.

Run: python -m mcp_integration.server
"""

import os

from fastmcp import FastMCP

from agent.tools import check_order_status

MCP_HOST = os.environ.get("MCP_HOST", "127.0.0.1")
MCP_PORT = int(os.environ.get("MCP_PORT", "8765"))

mcp_server = FastMCP(name="nykaa-support-tools")


@mcp_server.tool
def check_order_status_tool(record_id: str) -> dict:
    """
    Check the status of a Nykaa order by its record ID (format ORD0001).

    Returns a dict with: status, order_value_inr, escalation_score,
    escalation_required. Raises an error if record_id is not found in the
    order dataset.
    """
    return check_order_status(record_id)


if __name__ == "__main__":
    mcp_server.run(transport="http", host=MCP_HOST, port=MCP_PORT, path="/mcp")
