"""Offline contract tests for TPOT41's A3 backend."""
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from a3_backend import A3Engine


class TestStream(unittest.TestCase):
    def setUp(self):
        self.engine = A3Engine.__new__(A3Engine)
        self.engine.eos_id = 1
        self.engine.model = "ds41flash"
        self.engine.url = "http://127.0.0.1/v1"

    def stream(self, *events):
        data = b"".join(b"data: " + event + b"\n\n" for event in events)
        with patch("a3_backend.urlopen", return_value=io.BytesIO(data)) as api:
            result = list(self.engine.generate_stream([20, 30], max_new_tokens=8))
            payload = json.loads(api.call_args.args[0].data)
            self.assertEqual(payload["prompt"], [20, 30])
            self.assertTrue(payload["return_token_ids"])
            self.assertFalse(payload["add_special_tokens"])
            return result

    def test_multiple_packets(self):
        events = self.stream(b'{"choices":[{"token_ids":[11,12]}]}',
                             b'{"choices":[{"token_ids":[13,1]}]}', b"[DONE]")
        self.assertEqual([e[0] for e in events], [[11, 12], [13], []])
        self.assertTrue(events[-1][1])
        self.assertIn("Output: 3 tok", events[-1][2]["client_summary"])

    def test_empty(self):
        events = self.stream(b'{"choices":[{"token_ids":[1]}]}', b"[DONE]")
        self.assertIn("TPOT: N/A", events[-1][2]["client_summary"])

    def test_failure(self):
        for chunk in [b'{"choices":[]}', b'{"error":"failed"}',
                      b'{"choices":[{"text":"missing token IDs"}]}']:
            with self.assertRaises(RuntimeError):
                self.stream(chunk)

    def test_context_limit(self):
        args = SimpleNamespace(a3_url=self.engine.url[:-3], served_model=self.engine.model,
                               model=".", max_seq_len=524288, max_tokens=1024)
        models = b'{"data":[{"id":"ds41flash","max_model_len":8192}]}'
        with patch("a3_backend.Tokenizer"), patch("a3_backend.urlopen", return_value=io.BytesIO(models)):
            self.assertEqual(A3Engine(args).stop_pos, 8192)


if __name__ == "__main__":
    unittest.main()
