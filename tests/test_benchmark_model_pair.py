import importlib.util
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import unittest

spec = importlib.util.spec_from_file_location("benchmark_model_pair", Path(__file__).resolve().parents[1] / "scripts/benchmark_model_pair.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if payload["model"] != "test":
            self.send_error(400)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for event in [
            {"choices": [{"delta": {"content": "Olá"}}]},
            {"choices": [{"delta": {"content": " mundo"}}]},
            {"choices": [], "usage": {"completion_tokens": 3, "prompt_tokens": 2}},
        ]:
            self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *args):
        pass


class BenchmarkTests(unittest.TestCase):
    def test_streaming(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = bench.endpoint(f"http://127.0.0.1:{server.server_port}/v1", False)
            result = bench.measure(url, "test", "Olá", 8, 5)
            self.assertEqual(result["completion_tokens"], 3)
            self.assertEqual(result["output_sha256"], bench.digest("Olá mundo".encode()))
            self.assertGreater(result["tokens_per_second"], 0)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_endpoint_restrictions(self):
        for url in ("https://example.com/v1", "http://user:pass@localhost/v1", "http://localhost/v1?key=x"):
            with self.assertRaises(ValueError):
                bench.endpoint(url, False)
        self.assertEqual(bench.endpoint("https://example.com/v1", True), "https://example.com/v1/chat/completions")

    def test_compare_requires_same_conditions(self):
        sample = {"prompt_index": 0, "tokens_per_second": 10, "ttft_seconds": 0.1, "output_sha256": "abc"}
        report = {"schema": 1, "checkpoint": "revision", "precision": "bf16", "hardware": "test",
                  "prompts_sha256": "hash", "parameters": {"max_tokens": 4}, "samples": [sample]}
        self.assertEqual(bench.compare(report, report)["speed_ratio"], 1)
        with self.assertRaises(ValueError):
            bench.compare(report, {**report, "precision": "int4"})


if __name__ == "__main__":
    unittest.main()
