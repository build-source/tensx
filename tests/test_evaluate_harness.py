import datetime as dt
import unittest
from scripts.evaluate_harness import suite, reasoning_suite, code_check, compare, base_url, summary


class EvaluationTests(unittest.TestCase):
    def test_suite_has_distinct_categories(self):
        cases = suite(dt.datetime.now().astimezone())
        self.assertEqual(len(cases), len({c["name"] for c in cases}))
        self.assertGreaterEqual(len({c["category"] for c in cases}), 8)
        self.assertTrue(any(c.get("tools") for c in cases))

    def test_code_is_interpreted_without_execution(self):
        self.assertTrue(code_check("def dobro(x):\n    return x * 2"))
        self.assertTrue(code_check("```python\ndef dobro(x):\n    return x + x\n```"))
        self.assertFalse(code_check("def dobro(x):\n    return __import__('os').system('false')"))
        self.assertFalse(code_check("def dobro(x):\n    return x + 1"))

    def test_endpoint_and_comparison(self):
        with self.assertRaises(ValueError):
            base_url("https://example.com")
        self.assertEqual(base_url("http://127.0.0.1:1234/"), "http://127.0.0.1:1234")
        a = {"schema": 1, "model": "m", "samples": [{"case": "c", "repeat": 0, "passed": True}],
             "summary": {}}
        b = {**a, "samples": [{"case": "c", "repeat": 0, "passed": False}]}
        self.assertEqual(compare(a, b)["regressions"], ["c"])
        with self.assertRaises(ValueError):
            compare(a, {**b, "model": "different"})
        self.assertEqual(summary([{"passed": False, "error": "timeout"}])["errors"], 1)

    def test_reasoning_and_explicit_thinking_comparison(self):
        cases = {c["name"]: c for c in reasoning_suite()}
        self.assertTrue(cases["divisiveis"]["check"]("47"))
        self.assertFalse(cases["divisiveis"]["check"]("48"))
        self.assertTrue(cases["fila"]["check"]("Ana, Bia, Caio, Dora"))
        a = {"schema": 1, "model": "m", "thinking_requested": False,
             "samples": [{"case": "c", "repeat": 0, "passed": False}], "summary": {}}
        b = {**a, "thinking_requested": True}
        with self.assertRaises(ValueError):
            compare(a, b)
        self.assertEqual(compare(a, b, compare_thinking=True)["regressions"], [])


if __name__ == "__main__":
    unittest.main()
