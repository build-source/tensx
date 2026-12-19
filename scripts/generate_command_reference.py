#!/usr/bin/env python3
"""Build the administrative input reference from Rust request structs.

This is an offline documentation generator. Unrecognized Rust types remain
unconstrained and are reported for review. The HTTP handlers remain authoritative.
"""
from pathlib import Path
import argparse
import json
import re

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "engine/crates/tensx-cli/src"
OUTPUT = ROOT / "docs/reference/admin-operations.json"
MARKDOWN = ROOT / "docs/reference/ADMIN_OPERATIONS.md"
OPENAPI = ROOT / "docs/reference/openapi.json"


def block_end(text, start):
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{": depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0: return i
    raise ValueError("Unclosed Rust block")


def camel(name):
    a, *rest = name.split("_")
    return a + "".join(s[:1].upper() + s[1:] for s in rest)


def structs():
    result = {}
    files = [SRC / "server.rs", *sorted(SRC.glob("*.rs"))]
    for file in files:
        text = file.read_text()
        for m in re.finditer(r'(?m)^(?:pub(?:\([^)]*\))?\s+)?struct\s+(\w+)\s*\{', text):
            name = m[1]
            if name in result: continue
            end = block_end(text, m.end() - 1)
            prefix = text[max(0, m.start() - 500):m.start()].split("\n")
            attrs = []
            for line in reversed(prefix):
                if line.strip().startswith("#["): attrs.insert(0, line.strip())
                elif not line.strip() or line.strip().startswith("///"): continue
                else: break
            result[name] = ("\n".join(attrs), text[m.end():end])
    return result


STRUCTS = structs()
UNKNOWN = set()


def schema(typ, seen=()):
    typ = typ.strip()
    typ = re.sub(r'\s+', '', typ)
    if typ in ("String", "str", "PathBuf", "Uuid"): return {"type": "string"}
    if typ == "bool": return {"type": "boolean"}
    if re.fullmatch(r'[iu](8|16|32|64|128|size)', typ):
        return {"type": "integer", **({"minimum": 0} if typ.startswith("u") else {})}
    if typ in ("f32", "f64"): return {"type": "number"}
    if typ in ("Value", "serde_json::Value"): return {}
    m = re.fullmatch(r'Option<(.+)>', typ)
    if m: return {"anyOf": [schema(m[1], seen), {"type": "null"}]}
    m = re.fullmatch(r'Vec<(.+)>', typ)
    if m: return {"type": "array", "items": schema(m[1], seen)}
    if re.match(r'(?:\w+::)*(?:HashMap|BTreeMap)<', typ): return {"type": "object"}
    if typ in seen: return {"description": f"Recursive {typ}"}
    if typ in STRUCTS:
        attrs, body = STRUCTS[typ]
        props, required, field_attrs, description = {}, [], [], []
        all_default = bool(re.search(r'#\[serde\([^\]]*\bdefault\b', attrs))
        for line in body.splitlines():
            line = line.strip()
            if line.startswith("///"):
                description.append(line[3:].strip()); continue
            if line.startswith("#["):
                field_attrs.append(line); continue
            m = re.match(r'(?:pub(?:\([^)]*\))?\s+)?(\w+)\s*:\s*(.+),\s*$', line)
            if not m: continue
            field, field_type = m.groups()
            attr = "\n".join(field_attrs)
            if "skip_deserializing" in attr or re.search(r'\bskip\b', attr):
                field_attrs, description = [], []; continue
            rename = re.search(r'\brename\s*=\s*"([^"]+)"', attr)
            name = rename[1] if rename else camel(field) if 'rename_all = "camelCase"' in attrs else field
            prop = schema(field_type, (*seen, typ))
            if description: prop = {**prop, "description": " ".join(description)}
            props[name] = prop
            if not all_default and not field_type.strip().startswith("Option<") and not re.search(r'\bdefault\b', attr):
                required.append(name)
            field_attrs, description = [], []
        if not props:
            UNKNOWN.add(typ)
            return {"type": "object", "additionalProperties": True, "description": typ}
        return {"type": "object", "properties": props,
                "additionalProperties": "deny_unknown_fields" not in attrs,
                **({"required": required} if required else {})}
    UNKNOWN.add(typ)
    return {"description": f"Rust type {typ}; see the HTTP handler for constraints"}


def openapi(operations):
    paths = {}
    for name, op in operations.items():
        schema_in = op["inputSchema"]
        props = schema_in["properties"]
        path = re.sub(r":(\w+)", r"{\1}", op["path"])
        params = []
        for key, val in props.get("path", {}).get("properties", {}).items():
            params.append({"name": key, "in": "path", "required": True, "schema": val})
        for key, val in props.get("query", {}).get("properties", {}).items():
            params.append({"name": key, "in": "query",
                           "required": key in props["query"].get("required", []), "schema": val})
        response = {"description": "Resposta da operação", "content": {
            "application/json": {"schema": {}}, "*/*": {"schema": {}}}}
        if name in ("ollama_chat", "ollama_generate"):
            response["content"]["application/x-ndjson"] = {"schema": {"type": "string"}}
        if name in ("openai_chat", "sync_events", "agent_events"):
            response["content"]["text/event-stream"] = {"schema": {"type": "string"}}
        item = {"operationId": name, "summary": name, "responses": {
            "200": response, "default": {"description": "Erro HTTP ou resposta específica do handler"}}}
        if params: item["parameters"] = params
        if "body" in props:
            item["requestBody"] = {"required": "body" in schema_in.get("required", []),
                "content": {"application/json": {"schema": props["body"]}}}
        paths.setdefault(path, {})[op["method"].lower()] = item
    return {"openapi": "3.1.0", "info": {"title": "TensX API", "version": "1",
        "description": "API de inferência e administração. Consulte a documentação de operação para permissões."},
        "servers": [{"url": "http://127.0.0.1:11434"}], "paths": paths,
        "components": {"securitySchemes": {"bearerAuth": {"type": "http", "scheme": "bearer"},
            "apiKey": {"type": "apiKey", "in": "header", "name": "X-API-Key"}}},
        "security": [{}, {"bearerAuth": []}, {"apiKey": []}]}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    server = (SRC / "server.rs").read_text()
    router = server[server.index("fn build_app_router("):]
    router = router[:router.index("#[cfg(test)]")]
    routes = {}
    for m in re.finditer(r'\.route\(\s*"([^"]+)"\s*,(.*?)(?=\n\s*\.route\(|\n\s*\.layer\(|\Z)', router, re.S):
        path, tail = m.groups()
        for method, handler in re.findall(r'\b(get|post|put|patch|delete)\((\w+)\)', tail):
            routes[(method.upper(), path)] = handler
    routes[("POST", "/api/studio/auth/login")] = "local_auth::login"
    routes[("POST", "/api/studio/auth/logout")] = "local_auth::logout"
    operations = re.findall(r'\(\s*"([^"]+)",\s*"([A-Z]+)",\s*"([^"]+)",?\s*\)', (SRC / "control_operations.rs").read_text())
    core = [("health","GET","/health"),("metrics","GET","/metrics"),
            ("ollama_tags","GET","/api/tags"),("ollama_ps","GET","/api/ps"),
            ("ollama_show","POST","/api/show"),("ollama_chat","POST","/api/chat"),
            ("ollama_generate","POST","/api/generate"),("openai_models","GET","/v1/models"),
            ("openai_chat","POST","/v1/chat/completions")]
    core_types = {"ollama_chat":"OllamaChatReq",
                  "ollama_generate":"OllamaGenerateReq", "openai_chat":"OpenAiChatReq"}
    out = {}
    for name, method, path in [*core, *operations]:
        handler = routes.get((method, path), "")
        body_type, query_type = core_types.get(name), None
        if handler.startswith("studio_"):
            match = re.search(r'async fn ' + handler + r'\((.*?)\n\}', server, re.S)
            if not match: raise ValueError(f"Missing handler {handler}")
            text = match[1]
            typed = re.search(r'let \w+: (\w+)\s*=.*?parse_json_lenient', text, re.S)
            # A request may also be extracted directly by Axum.
            direct = re.search(r'Json<([\w:]+)>', text)
            query = re.search(r'Query<([\w:]+)>', text)
            body_type = typed[1] if typed else direct[1].split("::")[-1] if direct else None
            query_type = query[1].split("::")[-1] if query else None
        props = {}
        required = []
        keys = re.findall(r':(\w+)', path)
        if keys:
            props["path"] = {"type":"object", "properties":{k:{"type":"string"} for k in keys},
                             "required":keys, "additionalProperties":False}
            required.append("path")
        if query_type:
            props["query"] = schema(query_type)
            if props["query"].get("required"): required.append("query")
        else:
            props["query"] = {"type":"object", "additionalProperties":{"type":["string","number","boolean"]}}
        if body_type:
            props["body"] = schema(body_type)
            if props["body"].get("required") and name not in ("notify_test", "run_workflow"):
                required.append("body")
        elif method in ("POST", "PUT", "PATCH"):
            props["body"] = {"type":"object", "additionalProperties":True}
        if name == "auth_login":
            props["body"] = {"type":"object","properties":{"key":{"type":"string","writeOnly":True}},"required":["key"]}
            required.append("body")
        out[name] = {"method":method, "path":path, "inputSchema":{"type":"object","properties":props,
                    "required":required,"additionalProperties":False}}
    data = json.dumps({"format_version":1,"operations":out}, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    lines = ["# Operações administrativas", "",
             "Referência gerada. Consulte o [JSON completo](admin-operations.json) para os schemas dos campos.",
             "Use `tensx admin describe NOME` para consultar a versão instalada.", "",
             "| Operação | HTTP | Caminho | Campos de entrada |", "| --- | --- | --- | --- |"]
    for name, op in sorted(out.items()):
        fields = []
        for group, prop in op["inputSchema"]["properties"].items():
            names = list(prop.get("properties", {}))
            if names:
                fields.append(group + "." + ", ".join(names))
        lines.append(f"| `{name}` | {op['method']} | `{op['path']}` | " +
                     (" · ".join(f"`{f}`" for f in fields) or "—") + " |")
    markdown = "\n".join(lines) + "\n"
    openapi_data = json.dumps(openapi(out), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.check:
        if not OPENAPI.exists() or OPENAPI.read_text() != openapi_data:
            raise SystemExit("OpenAPI reference is stale. Run this generator.")
        if not OUTPUT.exists() or OUTPUT.read_text() != data or not MARKDOWN.exists() or MARKDOWN.read_text() != markdown:
            raise SystemExit("Reference is stale. Run this generator.")
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(data)
        MARKDOWN.write_text(markdown)
        OPENAPI.write_text(openapi_data)
    print(f"{len(out)} operations. Unresolved types: {', '.join(sorted(UNKNOWN)) or 'none'}")


if __name__ == "__main__":
    main()
