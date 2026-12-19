import datetime as dt
import unittest

from scripts.benchmark_harness import cases, clock_context, needs_clock, valid_sum_call


class HarnessBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.now = dt.datetime(2026, 12, 19, 13, 53, tzinfo=dt.timezone(dt.timedelta(hours=-3)))

    def test_clock_and_relevance(self):
        line = clock_context(self.now)
        self.assertIn("sábado, 19/12/2026 às 13:53", line)
        self.assertIn("UTC-03:00", line)
        self.assertTrue(needs_clock("Oi!"))
        self.assertTrue(needs_clock("Que dia é hoje?"))
        self.assertFalse(needs_clock("Quanto é 17 vezes 23?"))

    def test_quality_checks(self):
        checks = {name: check for name, _, check in cases(self.now)}
        self.assertTrue(checks["saudacao"]("Boa tarde!"))
        self.assertFalse(checks["saudacao"]("Bom dia ou boa tarde!"))
        self.assertFalse(checks["saudacao"]("Boa tarde! Isso equivale a 17h."))
        self.assertTrue(checks["data"]("sábado, 19/12/2026"))
        self.assertTrue(checks["calculo"]("391"))
        self.assertTrue(checks["historico"]("15"))

    def test_tool_arguments(self):
        self.assertTrue(valid_sum_call([{"function": {"name": "somar", "arguments": '{"a":7,"b":5}'}}]))
        self.assertFalse(valid_sum_call([{"function": {"name": "somar", "arguments": {"a": [], "b": 5}}}]))


if __name__ == "__main__":
    unittest.main()
