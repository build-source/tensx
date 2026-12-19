#!/usr/bin/env python3
"""Compara tokens do Ministral em entradas idênticas no TensX e Transformers."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_hashes(root, expected):
    verified = {}
    for name, digest in expected.items():
        if Path(name).name != name:
            raise ValueError("Nome de arquivo inválido no manifesto: " + name)
        actual = sha256(root / name)
        if actual != digest:
            raise ValueError("Arquivo original difere do manifesto: " + name)
        verified[name] = actual
    return verified


def suite():
    tools = [
        {"type": "function", "function": {"name": "read_file", "description": "Leia um arquivo.",
         "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
        {"type": "function", "function": {"name": "write_file", "description": "Grave um arquivo.",
         "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                        "required": ["path", "content"]}}},
    ]
    system = "[SYSTEM_PROMPT]Use as ferramentas solicitadas. Responda em português.[/SYSTEM_PROMPT]"
    definitions = "[AVAILABLE_TOOLS]" + json.dumps(tools, ensure_ascii=False, separators=(",", ":")) + "[/AVAILABLE_TOOLS]"
    task = "[INST]Leia entrada.txt com read_file. Some os dois números e grave apenas o resultado em saida.txt usando write_file. Verifique com read_file e conclua.[/INST]"
    read = '[TOOL_CALLS]read_file[ARGS]{"path":"entrada.txt"}</s>[TOOL_RESULTS]17 e 25[/TOOL_RESULTS]'
    write = '[TOOL_CALLS]write_file[ARGS]{"path":"saida.txt","content":"42"}</s>[TOOL_RESULTS]Arquivo gravado.[/TOOL_RESULTS]'
    return [
        ("sum", "<s>[SYSTEM_PROMPT]Responda apenas o resultado.[/SYSTEM_PROMPT][INST]Quanto é 17 + 25?[/INST]"),
        ("tool_read", "<s>" + system + definitions + task),
        ("tool_write", "<s>" + system + definitions + task + read),
        ("tool_verify", "<s>" + system + definitions + task + read + write),
        ("json", '<s>[SYSTEM_PROMPT]Responda somente JSON válido.[/SYSTEM_PROMPT][INST]Retorne um objeto com o campo resultado igual a 42.[/INST]'),
    ]


def fixture_suite(directory, renderer, limit, template=None):
    paths = sorted(directory.glob("request-*.json"))[:limit]
    if not paths:
        raise ValueError("Nenhuma fixture request-*.json encontrada")
    cases = []
    for path in paths:
        payload = json.loads(path.read_text())
        env = {**os.environ, "TENSX_PARITY_FIXTURE": str(path.resolve())}
        if template is not None:
            env["TENSX_PARITY_TEMPLATE"] = str(template.resolve())
        run = subprocess.run([str(renderer.resolve()), "--exact",
                              "server::tests::render_ministral_parity_fixture", "--ignored", "--nocapture"],
                             env=env, capture_output=True, text=True, check=True)
        marker = "PARITY_PROMPT="
        if marker not in run.stdout:
            raise RuntimeError("Renderizador não retornou o prompt")
        prompt, _ = json.JSONDecoder().raw_decode(run.stdout.split(marker, 1)[1])
        cases.append((path.stem, prompt, payload))
    return cases


def capture(args):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    manifest = json.loads((args.bundle / "model.tensx.json").read_text())
    resources = verify_hashes(args.source, manifest["resources"])
    tokenizer_sha = resources["tokenizer.json"]
    source_hashes = verify_hashes(args.source, {
        shard["source"]: shard["source_sha256"] for shard in manifest["shards"]
    })
    cases = []
    entries = (fixture_suite(args.fixture_dir, args.renderer, args.max_fixtures)
               if args.fixture_dir else [(name, prompt, None) for name, prompt in suite()])
    for name, prompt, payload in entries:
        input_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        variants = {}
        for variant in (["no_graph", "graph"] if args.graph else ["no_graph"]):
            cmd = [str(args.tensx.resolve()), "run", str(args.bundle), "--prompt", prompt,
                   "--tokens", str(args.tokens), "--max-seq", str(max(256, len(input_ids) + args.tokens + 16)),
                   "--no-stop-eos", "--spec-k", "0", "--print-ids", "--temperature", "0"]
            if variant == "no_graph":
                cmd.append("--no-graph")
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            match = re.search(r"IDS=(\[[^\n]*\])", result.stdout)
            if not match:
                raise RuntimeError("TensX não retornou IDs: " + result.stderr[-1000:])
            ids = ast.literal_eval(match.group(1))
            if len(ids) != args.tokens:
                raise RuntimeError(f"Esperados {args.tokens} tokens, recebidos {len(ids)}")
            variants[variant] = ids
        case = {"name": name, "prompt": prompt, "input_ids": input_ids, "generated": variants}
        if payload is not None:
            case["fixture"] = payload
        cases.append(case)
        print("Capturado " + name, file=sys.stderr, flush=True)
    data = {"schema": 1, "tokens": args.tokens, "tokenizer_sha256": tokenizer_sha,
            "binary_sha256": sha256(args.tensx), "bundle_model_id": manifest.get("model_id"),
            "source_sha256": source_hashes, "resource_sha256": resources,
            "cases": cases}
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def compare_ids(generated, logits, tokenizer, eos):
    """Compara a distribuição original condicionada aos tokens emitidos pelo TensX."""
    if not generated or len(logits) != len(generated):
        raise ValueError("Tokens e logits devem ter o mesmo comprimento positivo")
    rows = []
    for step, (token, values) in enumerate(zip(generated, logits)):
        top = values.float().topk(min(5, values.numel()))
        best = int(values.argmax())
        if token != best:
            token_score = float(values[token])
            rows.append({"step": step, "tensx_id": token, "reference_id": best,
                         "tensx_token": tokenizer.decode([token], skip_special_tokens=False),
                         "reference_token": tokenizer.decode([best], skip_special_tokens=False),
                         "reference_rank_of_tensx": int((values > values[token]).sum()) + 1,
                         "reference_margin_top2": float(top.values[0] - top.values[1]),
                         "reference_top5": [{"id": int(i), "token": tokenizer.decode([int(i)], skip_special_tokens=False),
                                             "logit": float(v)} for i, v in zip(top.indices, top.values)]})
        if token in eos:
            break
    first = rows[0]["step"] if rows else None
    return {"matching_prefix": first if first is not None else step + 1,
            "first_divergence": rows[0] if rows else None,
            "mismatches_on_tensx_path": len(rows), "compared_steps": step + 1}


def compare(args):
    import torch
    import transformers
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer, Mistral3ForConditionalGeneration
    torch.set_num_threads(args.threads)
    data = json.loads(args.capture.read_text())
    if args.case:
        data["cases"] = [c for c in data["cases"] if c["name"] in args.case]
        if not data["cases"]:
            raise ValueError("Nenhum caso selecionado")
    verify_hashes(args.source, data["source_sha256"])
    if data.get("resource_sha256"):
        verify_hashes(args.source, data["resource_sha256"])
    if sha256(args.source / "tokenizer.json") != data["tokenizer_sha256"]:
        raise ValueError("Tokenizer mudou desde a captura")
    tokenizer = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    model = Mistral3ForConditionalGeneration.from_pretrained(
        str(args.source), dtype=torch.bfloat16, local_files_only=True).to(args.device).eval()
    official = None
    if any("fixture" in c for c in data["cases"]):
        official = AutoTokenizer.from_pretrained(str(args.source), local_files_only=True)
        official.chat_template = (args.source / "chat_template.jinja").read_text()
    eos = model.config.text_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    results = []
    with torch.inference_mode():
        for case in data["cases"]:
            # Uma única passagem causal fornece logits para cada prefixo dos tokens TensX.
            variants = {}
            cached = {}
            for name, generated in case["generated"].items():
                key = tuple(generated)
                if key not in cached:
                    ids = torch.tensor([case["input_ids"] + generated[:-1]], device=args.device)
                    out = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                use_cache=False, logits_to_keep=len(generated))
                    cached[key] = compare_ids(generated, out.logits[0], tokenizer, eos)
                variants[name] = cached[key]
            result = {"name": case["name"], "input_tokens": len(case["input_ids"]), "variants": variants}
            if "fixture" in case:
                fixture = case["fixture"]
                encoded = official.apply_chat_template(fixture["messages"], tools=fixture.get("tools"),
                                                       tokenize=True, add_generation_prompt=True)
                if isinstance(encoded, dict) or hasattr(encoded, "keys"):
                    encoded = encoded["input_ids"]
                local = case["input_ids"]
                first = next((i for i, (a, b) in enumerate(zip(local, encoded)) if a != b), None)
                if first is None and len(local) != len(encoded):
                    first = min(len(local), len(encoded))
                result["official_template"] = {"tokens": len(encoded), "first_different_token": first,
                                               "identical": first is None}
                if args.probe_official:
                    # Mede o efeito do template com o próprio Transformers na trajetória TensX.
                    generated = case["generated"].get("graph") or case["generated"]["no_graph"]
                    ids = torch.tensor([list(encoded) + generated[:-1]], device=args.device)
                    output = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                   use_cache=False, logits_to_keep=len(generated))
                    result["official_reference_on_native_path"] = compare_ids(
                        generated, output.logits[0], tokenizer, eos)
            results.append(result)
            print("Comparado " + case["name"], file=sys.stderr, flush=True)
    report = {"schema": 1, "reference": "Transformers Mistral3 BF16", "transformers": transformers.__version__,
              "reference_device": args.device, "reference_mode": "causal_full_prefill_teacher_forced",
              "tensx_binary_sha256": data["binary_sha256"], "tokenizer_sha256": data["tokenizer_sha256"],
              "source_sha256": data.get("source_sha256"), "resource_sha256": data.get("resource_sha256"),
              "bundle_model_id": data["bundle_model_id"], "cases": results,
              "note": "Após a primeira divergência, os logits são condicionados à trajetória TensX. "
                      "Diferenças CPU/CUDA e prefill/decode podem afetar empates."}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return all(v["first_divergence"] is None for r in results for v in r["variants"].values())



def generate_official(args):
    """Gera com o template oficial para avaliar o efeito da formatação."""
    import torch
    import transformers
    from transformers import AutoTokenizer, Mistral3ForConditionalGeneration
    from tokenizers import Tokenizer
    torch.set_num_threads(args.threads)
    data = json.loads(args.capture.read_text())
    verify_hashes(args.source, data["source_sha256"])
    if data.get("resource_sha256"):
        verify_hashes(args.source, data["resource_sha256"])
    if sha256(args.source / "tokenizer.json") != data["tokenizer_sha256"]:
        raise ValueError("Tokenizer mudou desde a captura")
    case = next((c for c in data["cases"] if c["name"] == args.case), None)
    if not case or "fixture" not in case:
        raise ValueError("Caso de agente não encontrado")
    tok = AutoTokenizer.from_pretrained(str(args.source), local_files_only=True)
    tok.chat_template = (args.source / "chat_template.jinja").read_text()
    fixture = case["fixture"]
    ids = tok.apply_chat_template(fixture["messages"], tools=fixture.get("tools"),
                                  tokenize=True, add_generation_prompt=True, return_tensors="pt")
    if not isinstance(ids, torch.Tensor):
        ids = ids["input_ids"]
    ids = ids.to(args.device)
    model = Mistral3ForConditionalGeneration.from_pretrained(
        str(args.source), dtype=torch.bfloat16, local_files_only=True).to(args.device).eval()
    with torch.inference_mode():
        output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                max_new_tokens=args.tokens, do_sample=False,
                                pad_token_id=tok.eos_token_id)
    generated = output[0, ids.shape[-1]:].tolist()
    native = case["generated"].get("graph") or case["generated"]["no_graph"]
    shared = next((i for i, (a, b) in enumerate(zip(native, generated)) if a != b),
                  min(len(native), len(generated)))
    raw_tok = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    def clean(tokens):
        text = raw_tok.decode(tokens, skip_special_tokens=False)
        return re.sub(r"/tmp/tensx-agent-smoke-[^/\s\"]+", "<workspace>", text)
    report = {"schema": 1, "case": args.case, "reference_device": args.device,
              "transformers": transformers.__version__, "reference_template": "official",
              "generated_tokens": len(generated), "native_matching_prefix": shared,
              "native_text": clean(native), "official_text": clean(generated),
              "note": "A geração oficial usa o template do checkpoint. O texto TensX está limitado aos tokens da captura."}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

def check_templates(args):
    """Compara o texto renderizado pelo servidor com o template do checkpoint."""
    from transformers import AutoTokenizer
    from tokenizers import Tokenizer
    official = AutoTokenizer.from_pretrained(str(args.source), local_files_only=True)
    official.chat_template = (args.source / "chat_template.jinja").read_text()
    raw = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    results = []
    for name, native, fixture in fixture_suite(args.fixture_dir, args.renderer, args.max_fixtures, args.source / "chat_template.jinja"):
        reference = official.apply_chat_template(
            fixture["messages"], tools=fixture.get("tools"), tokenize=False,
            add_generation_prompt=True,
        )
        native_ids = raw.encode(native, add_special_tokens=False).ids
        reference_ids = raw.encode(reference, add_special_tokens=False).ids
        first = next((i for i, (a, b) in enumerate(zip(native_ids, reference_ids)) if a != b), None)
        if first is None and len(native_ids) != len(reference_ids):
            first = min(len(native_ids), len(reference_ids))
        results.append({"name": name, "text_identical": native == reference,
                        "tokens_identical": native_ids == reference_ids,
                        "native_tokens": len(native_ids), "official_tokens": len(reference_ids),
                        "first_different_token": first})
    args.output.write_text(json.dumps({"schema": 1, "cases": results}, ensure_ascii=False, indent=2) + "\n")
    return all(r["text_identical"] for r in results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    cap = sub.add_parser("capture")
    cap.add_argument("--source", type=Path, required=True)
    cap.add_argument("--bundle", type=Path, required=True)
    cap.add_argument("--tensx", type=Path, required=True)
    cap.add_argument("--tokens", type=int, default=32)
    cap.add_argument("--graph", action="store_true")
    cap.add_argument("--fixture-dir", type=Path, help="Pedidos sintéticos capturados do agente")
    cap.add_argument("--renderer", type=Path, help="Binário de testes Rust com renderizador de fixtures")
    cap.add_argument("--max-fixtures", type=int, default=2)
    cap.add_argument("--output", type=Path, required=True)
    ref = sub.add_parser("compare")
    ref.add_argument("--source", type=Path, required=True)
    ref.add_argument("--capture", type=Path, required=True)
    ref.add_argument("--device", default="cpu")
    ref.add_argument("--threads", type=int, default=12)
    ref.add_argument("--case", action="append", help="Nome do caso a comparar")
    ref.add_argument("--probe-official", action="store_true",
                     help="Mede também os logits do template oficial na trajetória TensX")
    ref.add_argument("--output", type=Path, required=True)
    gen = sub.add_parser("generate-official")
    gen.add_argument("--source", type=Path, required=True)
    gen.add_argument("--capture", type=Path, required=True)
    gen.add_argument("--case", required=True)
    gen.add_argument("--tokens", type=int, default=96)
    gen.add_argument("--device", default="cpu")
    gen.add_argument("--threads", type=int, default=12)
    gen.add_argument("--output", type=Path, required=True)
    templates = sub.add_parser("check-templates")
    templates.add_argument("--source", type=Path, required=True)
    templates.add_argument("--fixture-dir", type=Path, required=True)
    templates.add_argument("--renderer", type=Path, required=True)
    templates.add_argument("--max-fixtures", type=int, default=3)
    templates.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "check-templates":
        if args.max_fixtures < 1:
            parser.error("--max-fixtures deve ser positivo")
        return 0 if check_templates(args) else 1
    if args.mode == "capture":
        if args.tokens < 1 or args.max_fixtures < 1:
            parser.error("--tokens e --max-fixtures devem ser positivos")
        if args.fixture_dir and not args.renderer:
            parser.error("--fixture-dir exige --renderer")
        capture(args)
        return 0
    if args.mode == "generate-official":
        if args.tokens < 1:
            parser.error("--tokens deve ser positivo")
        generate_official(args)
        return 0
    return 0 if compare(args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
