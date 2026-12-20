"""Servidor MCP stdio local para a matriz de navegador e ferramentas."""
import json
import sys

TOOLS = [
    {"name": "echo", "description": "Repete texto de teste.",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "fail", "description": "Retorna erro de ferramenta controlado.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "rpc_error", "description": "Retorna erro JSON-RPC controlado.",
     "inputSchema": {"type": "object", "properties": {}}},
]

for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    method = request.get("method")
    response = {"jsonrpc": "2.0", "id": request["id"]}
    if method == "initialize":
        response["result"] = {
            "protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
            "serverInfo": {"name": "matrix", "version": "1"},
        }
    elif method == "tools/list":
        response["result"] = {"tools": TOOLS}
    elif method == "tools/call":
        params = request.get("params", {})
        name = params.get("name")
        if name == "echo":
            text = params.get("arguments", {}).get("text", "")
            response["result"] = {"content": [{"type": "text", "text": text}]}
        elif name == "fail":
            response["result"] = {"isError": True, "content": [{"type": "text", "text": "falha controlada"}]}
        else:
            response["error"] = {"code": -32603, "message": "falha RPC controlada"}
    else:
        response["error"] = {"code": -32601, "message": "método desconhecido"}
    print(json.dumps(response), flush=True)
