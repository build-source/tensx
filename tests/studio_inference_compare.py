"""Measure the same installed model through the Studio chat API on each version."""
import argparse
import json
import time
import urllib.request


def measure(base, model, messages, thinking, limit):
    body = json.dumps({'model': model, 'messages': messages, 'think': thinking,
                       'stream': True, 'options': {'temperature': 0, 'num_predict': limit}}).encode()
    req = urllib.request.Request(base + '/api/chat', data=body, headers={'Content-Type': 'application/json'})
    start = time.monotonic()
    first = None
    thinking_chars = content_chars = 0
    final = {}
    with urllib.request.urlopen(req, timeout=300) as response:
        for line in response:
            if not line.strip():
                continue
            item = json.loads(line)
            message = item.get('message', {})
            thought, content = message.get('thinking', ''), message.get('content', '')
            if first is None and (thought or content):
                first = time.monotonic() - start
            thinking_chars += len(thought)
            content_chars += len(content)
            if item.get('done'):
                final = item
    duration = time.monotonic() - start
    count = final.get('eval_count', 0)
    seconds = final.get('eval_duration', 0) / 1e9
    return {'thinking': thinking, 'ttft_ms': round(first * 1000) if first is not None else None,
            'total_ms': round(duration * 1000), 'tokens': count,
            'tok_s': round(max(0, count - 1) / seconds, 2) if seconds else None,
            'thinking_chars': thinking_chars, 'content_chars': content_chars,
            'prefix_cached': final.get('prefix_cached', 0)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--url', required=True)
    p.add_argument('--model', default='qwen4-35b-a3b-tensx')
    p.add_argument('--label', required=True)
    args = p.parse_args()
    prompt = 'Uma caixa tem 12 lápis. Compro mais 8 caixas iguais e distribuo todos os lápis entre 6 pessoas. Explique o cálculo.'
    messages = [{'role': 'user', 'content': prompt}]
    for name, msg, thinking, limit in [
        ('normal', messages, False, 96), ('repetido', messages, False, 96),
        ('thinking', messages, True, 96),
        ('seguimento', messages + [{'role': 'assistant', 'content': 'Cada pessoa recebe 18 lápis.'},
                                   {'role': 'user', 'content': 'E se fossem 9 pessoas?'}], False, 64)]:
        print(json.dumps({'version': args.label, 'case': name,
                          **measure(args.url.rstrip('/'), args.model, msg, thinking, limit)}), flush=True)


if __name__ == '__main__':
    main()
