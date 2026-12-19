"""Studio API smoke tests. Write checks require a disposable server and --isolated."""
import argparse
import base64
import json
import queue
import threading
import urllib.error
import urllib.request
import uuid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', required=True)
    parser.add_argument('--isolated', action='store_true')
    args = parser.parse_args()
    base = args.url.rstrip('/')
    failures = []

    def request(path, method='GET', data=None, headers=None, expected=200):
        h = dict(headers or {})
        body = None
        if data is not None:
            body = json.dumps(data).encode()
            h['Content-Type'] = 'application/json'
        req = urllib.request.Request(base + path, data=body, headers=h, method=method)
        try:
            with urllib.request.urlopen(req, timeout=15) as response:
                status, raw = response.status, response.read()
        except urllib.error.HTTPError as exc:
            status, raw = exc.code, exc.read()
        if status != expected:
            raise AssertionError(f'{method} {path}: HTTP {status}, esperado {expected}')
        try:
            return json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            return raw

    reads = ['/health', '/metrics', '/api/tags', '/api/ps', '/v1/models',
             '/api/studio/conversations', '/api/studio/stats', '/api/studio/models/downloads',
             '/api/studio/mcps', '/api/studio/agent/info', '/api/studio/agent/audit',
             '/api/studio/artifacts', '/api/studio/cache/stats', '/api/studio/cache/memories',
             '/api/studio/rules', '/api/studio/hooks', '/api/studio/workflows',
             '/api/studio/checkpoints', '/api/studio/schedules', '/api/studio/workspaces',
             '/api/studio/skills', '/api/studio/tasks', '/api/studio/pty/list',
             '/api/studio/remote/status', '/api/studio/update/status']
    for path in reads:
        try:
            request(path)
            print('OK', path)
        except Exception as exc:
            failures.append(str(exc))
            print('FALHA', path, exc)

    if args.isolated:
        cid = 'smoke_' + uuid.uuid4().hex
        events = queue.Queue()
        ready = threading.Event()

        def read_events():
            try:
                with urllib.request.urlopen(base + '/api/studio/sync/events', timeout=12) as stream:
                    for line in stream:
                        if line.startswith(b'data: '):
                            event = json.loads(line[6:])
                            if event.get('type') == 'connected':
                                ready.set()
                            events.put(event)
                            if event.get('type') == 'conversation_stream' and event.get('id') == cid:
                                return
            except Exception as exc:
                events.put(exc)

        threading.Thread(target=read_events, daemon=True).start()
        try:
            assert ready.wait(5), 'SSE não conectou'
            path = '/api/studio/conversations/' + cid
            payload = {'title': 'Teste isolado', 'messages': [{'role': 'user', 'content': 'PC'}]}
            first = request(path, 'PUT', payload, {'X-TensX-Revision': '0', 'X-TensX-Client-Id': 'pc'})
            assert first['revision'] == 1
            request('/api/studio/sync/live', 'POST', {'id': cid, 'content': 'celular'}, {'X-TensX-Client-Id': 'mobile'})
            while True:
                event = events.get(timeout=5)
                if isinstance(event, Exception):
                    raise event
                if event.get('type') == 'conversation_stream' and event.get('id') == cid:
                    assert event['client_id'] == 'mobile' and event['content'] == 'celular'
                    break
            payload['messages'].append({'role': 'user', 'content': 'celular'})
            second = request(path, 'PUT', payload, {'X-TensX-Revision': '1', 'X-TensX-Client-Id': 'mobile'})
            assert second['revision'] == 2
            request(path, 'PUT', payload, {'X-TensX-Revision': '1'}, expected=409)
            assert request(path)['messages'][-1]['content'] == 'celular'
            request(path + '/meta', 'PATCH', {'pinned': True})
            assert request(path)['revision'] == 3
            request(path + '/export?format=markdown')
            request('/api/studio/documents/extract', 'POST', {
                'filename': 'teste.txt', 'content_base64': base64.b64encode(b'teste de documento').decode()})
            request(path, 'DELETE')
            print('OK sincronização SSE, revisão, conflito, metadados, exportação e documento')
        except Exception as exc:
            failures.append(str(exc))
            print('FALHA escrita isolada:', exc)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
