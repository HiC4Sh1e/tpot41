"""TPOT41 token-level streaming on Ascend A3 via vLLM-Ascend."""
import json
from pathlib import Path
import socket
import time
from types import SimpleNamespace
from urllib.request import Request, urlopen

from tokenizers import Tokenizer


class A3Engine:
    platform = "A3 / vLLM-Ascend"
    start_pos = 0

    def __init__(self, args):
        self.url = args.a3_url.rstrip("/") + "/v1"
        self.model = args.served_model
        self.tokenizer = Tokenizer.from_file(str(Path(args.model) / "tokenizer.json"))
        self.eos_id = self.tokenizer.token_to_id("<｜end▁of▁sentence｜>")
        if self.eos_id is None:
            raise ValueError("Expected DeepSeek tokenizer")
        with urlopen(self.url + "/models", timeout=10) as response:
            models = {m["id"]: m for m in json.load(response)["data"]}
        if self.model not in models:
            raise ValueError(f"Missing {self.model}, available models: {list(models)}")
        limit = models[self.model].get("max_model_len") or args.max_seq_len
        self.stop_pos = min(limit, args.max_seq_len)
        if self.stop_pos < max(16, args.max_tokens) + 80:
            raise ValueError("Reduce --max-tokens for backend context window")
        self.cfg = SimpleNamespace(max_seq_len=self.stop_pos)

    def encode_turn(self, user_text, *, thinking=False):
        suffix = "<think>" if thinking else "</think>"
        text = f"<｜User｜>{user_text}<｜Assistant｜>{suffix}"
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def generate_stream(self, prompt_ids, *, max_new_tokens):
        payload = dict(model=self.model, prompt=prompt_ids, max_tokens=max_new_tokens,
                       temperature=0, stream=True, return_token_ids=True,
                       add_special_tokens=False)
        request = Request(self.url + "/completions", json.dumps(payload).encode(),
                          {"Content-Type": "application/json"})
        start = time.perf_counter()
        first = last = None
        total = initial = 0
        with urlopen(request, timeout=600) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError(event["error"])
                for choice in event["choices"]:
                    ids = choice.get("token_ids") or []
                    if not ids and choice.get("text"):
                        raise RuntimeError("vLLM must support return_token_ids")
                    if ids and ids[-1] == self.eos_id:
                        ids = ids[:-1]
                    if ids:
                        last = time.perf_counter()
                        if first is None:
                            first, initial = last, len(ids)
                        total += len(ids)
                        yield ids, False, None
            else:
                raise RuntimeError("Incomplete vLLM stream")
        ttft = f"{(first-start)*1000:.1f} ms" if first else "N/A"
        tpot = f"{(last-first)*1000/(total-initial):.3f} ms/tok" if total > initial else "N/A"
        summary = (f"\n\n  [A3 client | TTFT: {ttft} ({len(prompt_ids)} prompt tok) | "
                   f"Output: {total} tok | TPOT: {tpot}]\n")
        yield [], True, {"client_summary": summary}


def serve(args, serve_client):
    engine = A3Engine(args)
    with socket.create_server((args.host, args.port), backlog=1) as server:
        print(f"TPOT41 A3 {server.getsockname()} -> {engine.url}", flush=True)
        while True:
            conn, addr = server.accept()
            with conn:
                try:
                    serve_client(conn, addr, engine, None, args.max_tokens)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as exc:
                    print(f"A3 request failed: {exc}", flush=True)
                    try:
                        conn.sendall(b"\n[A3 request failed, check server log]\n")
                    except OSError:
                        pass
