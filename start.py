#!/usr/bin/env python3
"""TPOT41: Single-command, single-stream DeepSeek-V4.1 TP8 netcat inference server.

Usage:
    python3 start.py --port 18888 --model /path/to/DeepSeek-V4.1
    # Connect from another terminal:
    nc 127.0.0.1 18888
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import signal
import socket
import struct
import subprocess
import sys
import warnings

ROOT = Path(__file__).resolve().parent
BUILD_DIR = ROOT / "csrc" / "build"
REQUIRED_SOS = (
    "libmoe.so",
    "libdraft_ffn.so",
    "libinput.so",
    "libattn_normal.so",
    "libattn_indexed.so",
    "libdraft_attn.so",
    "libepilogue.so",
    "libhc.so",
    "libspec.so",
    "libvocab.so",
    "libcomm.so",
)


# ---------------------------------------------------------------------------
# Environment & Supervisor Bootstrap (runs before importing torch / torch_npu)
# ---------------------------------------------------------------------------

def _discover_runtime_env() -> dict[str, str]:
    env = os.environ.copy()
    driver = env.get("ASCEND_DRIVER_PATH", "/usr/local/Ascend/driver")

    bisheng_bin = shutil.which("bisheng", path=env.get("PATH"))
    bisheng_root = str(Path(bisheng_bin).resolve().parents[1]) if bisheng_bin else ""
    cann_candidates = [
        env.get("ASCEND_HOME_PATH", ""),
        env.get("ASCEND_TOOLKIT_HOME", ""),
        bisheng_root,
        "/usr/local/Ascend/cann",
        *(str(p) for p in sorted(Path("/usr/local/Ascend").glob("cann-*"), reverse=True)),
        "/usr/local/Ascend/ascend-toolkit/latest",
    ]
    cann = next((str(Path(p).resolve()) for p in cann_candidates if p and Path(p, "lib64").is_dir()), "")
    if not cann:
        raise RuntimeError("Could not locate Ascend CANN installation; please set ASCEND_HOME_PATH.")

    opp = env.get("ASCEND_OPP_PATH") or f"{cann}/opp"
    ld_parts = [
        f"{cann}/lib64",
        f"{cann}/lib64/plugin/opskernel",
        f"{cann}/lib64/plugin/nnengine",
        f"{opp}/built-in/op_impl/ai_core/tbe/op_tiling",
        f"{driver}/lib64",
        f"{driver}/lib64/common",
        f"{driver}/lib64/driver",
    ]
    if env.get("LD_LIBRARY_PATH"):
        ld_parts.append(env["LD_LIBRARY_PATH"])

    py_parts = [
        str(ROOT),
        f"{cann}/python/site-packages",
        f"{opp}/built-in/op_impl/ai_core/tbe",
    ]
    if env.get("PYTHONPATH"):
        py_parts.append(env["PYTHONPATH"])

    path_parts = [
        f"{cann}/bin",
        f"{cann}/compiler/ccec_compiler/bin",
        f"{cann}/tools/compiler/bin",
    ]
    if env.get("PATH"):
        path_parts.append(env["PATH"])

    env.update(
        ASCEND_HOME_PATH=cann,
        ASCEND_TOOLKIT_HOME=cann,
        ASCEND_OPP_PATH=opp,
        ASCEND_AICPU_PATH=cann,
        TOOLCHAIN_HOME=f"{cann}/toolkit",
        ASCEND_DRIVER_PATH=driver,
        ASCEND_RT_VISIBLE_DEVICES=env.get("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7"),
        ASCEND_WORK_PATH=env.get("ASCEND_WORK_PATH", str(ROOT / ".ascend_work")),
        TASK_QUEUE_ENABLE="0",
        PYTORCH_NPU_ALLOC_CONF=env.get("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True"),
        OMP_NUM_THREADS=env.get("OMP_NUM_THREADS", "4"),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        LD_LIBRARY_PATH=":".join(ld_parts),
        PYTHONPATH=":".join(py_parts),
        PATH=":".join(path_parts),
    )
    return env


def _ensure_built(env: dict[str, str]) -> None:
    if all((BUILD_DIR / name).is_file() for name in REQUIRED_SOS):
        return
    print("[TPOT41] Building native Ascend C operators (csrc/build.sh) ...", flush=True)
    subprocess.run(["/bin/bash", str(ROOT / "csrc" / "build.sh")], cwd=str(ROOT), env=env, check=True)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TPOT41 single-stream DeepSeek-V4.1 TP8 netcat server")
    p.add_argument("positional", nargs="*", help="Optional positional [port] [model_dir]")
    p.add_argument("-p", "--port", type=int, default=None, help="TCP port for netcat chat (e.g. 18888)")
    p.add_argument("-m", "--model", "--checkpoint", dest="model", type=str, default=None, help="Model weight directory")
    p.add_argument("--host", type=str, default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    p.add_argument("--max-tokens", type=int, default=1024, help="Default max generated tokens per turn")
    p.add_argument("--max-seq-len", type=int, default=524288, help="Pre-reserved KV cache context window (default: 512K)")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--a3-url", default=os.getenv("TPOT41_A3_URL"),
                   help="A3 vLLM base URL, e.g. http://127.0.0.1:18948")
    p.add_argument("--served-model", default="ds41flash")
    args = p.parse_args()

    for item in args.positional:
        if item.isdigit() and args.port is None:
            args.port = int(item)
        elif args.model is None:
            args.model = item

    if args.port is None or args.model is None:
        p.error("Both listening port (--port) and weight directory (--model) are required.")
    model_path = Path(args.model).resolve()
    if args.a3_url:
        if not (model_path / "tokenizer.json").is_file():
            p.error("A3 requires tokenizer.json in --model")
        if args.max_tokens < 1 or args.max_seq_len < args.max_tokens + 80:
            p.error("Invalid A3 generation or context limit")
    elif not (model_path / "model.safetensors.index.json").is_file():
        p.error(f"Invalid DeepSeek-V4.1 checkpoint directory: {model_path}")
    args.model = str(model_path)
    return args


def _run_supervisor(args: argparse.Namespace) -> int:
    env = _discover_runtime_env()
    _ensure_built(env)
    Path(env["ASCEND_WORK_PATH"]).mkdir(parents=True, exist_ok=True)

    torchrun_cmd = [
        sys.executable, "-m", "torch.distributed.run",
        "--standalone", "--nproc-per-node=8",
        str(Path(__file__).resolve()),
        "--worker",
        "--port", str(args.port),
        "--model", args.model,
        "--host", args.host,
        "--max-tokens", str(args.max_tokens),
        "--max-seq-len", str(args.max_seq_len),
    ]

    proc = subprocess.Popen(torchrun_cmd, cwd=str(ROOT), env=env)

    def _forward_signal(signum, _frame):
        if proc.poll() is None:
            proc.terminate()
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _forward_signal)

    try:
        return proc.wait()
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


# ---------------------------------------------------------------------------
# 8-Rank Worker & Netcat Single-Stream Chat Loop
# ---------------------------------------------------------------------------

class _IncrementalUTF8Decoder:
    """O(1) constant-time streaming BPE -> UTF-8 decoder (holds back incomplete multi-byte tails)."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.ctx_ids: list[int] = []
        self.ctx_text: str = ""
        self.pending_ids: list[int] = []

    def push(self, new_ids: list[int], *, final: bool = False) -> str:
        self.pending_ids.extend(new_ids)
        if not self.pending_ids:
            return ""
        combined = self.ctx_ids + self.pending_ids
        text = self.tok.decode(combined, skip_special_tokens=True)
        if not final and text.endswith("\ufffd"):
            return ""
        delta = text[len(self.ctx_text) :] if text.startswith(self.ctx_text) else self.tok.decode(
            self.pending_ids, skip_special_tokens=True
        )
        self.ctx_ids = combined[-4:]
        self.ctx_text = self.tok.decode(self.ctx_ids, skip_special_tokens=True)
        self.pending_ids.clear()
        return delta


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError
        buf.extend(chunk)
    return bytes(buf)


class _RankControlBus:
    """Zero-timeout localhost TCP control bus from Rank 0 to Ranks 1..7."""

    def __init__(self, rank: int, world: int, dist_mod, device):
        import torch

        self.rank = rank
        self.peers: list[socket.socket] = []
        self.sock: socket.socket | None = None
        if rank == 0:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", 0))
            srv.listen(world - 1)
            port = srv.getsockname()[1]
            port_t = torch.tensor([port], dtype=torch.int32, device=device)
            dist_mod.broadcast(port_t, src=0)
            for _ in range(world - 1):
                c, _ = srv.accept()
                c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.peers.append(c)
            srv.close()
        else:
            port_t = torch.zeros((1,), dtype=torch.int32, device=device)
            dist_mod.broadcast(port_t, src=0)
            port = int(port_t.item())
            c = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            c.connect(("127.0.0.1", port))
            self.sock = c

    def broadcast_task(self, cmd: int, max_tokens: int = 0, prompt_ids: list[int] | None = None) -> None:
        ids = prompt_ids or []
        header = struct.pack("<iii", cmd, max_tokens, len(ids))
        payload = header + (struct.pack(f"<{len(ids)}i", *ids) if ids else b"")
        for peer in self.peers:
            peer.sendall(payload)

    def recv_task(self) -> tuple[int, int, list[int]]:
        assert self.sock is not None
        cmd, max_tokens, n = struct.unpack("<iii", _recv_exact(self.sock, 12))
        if n > 0:
            ids = list(struct.unpack(f"<{n}i", _recv_exact(self.sock, 4 * n)))
        else:
            ids = []
        return cmd, max_tokens, ids

    def close(self) -> None:
        for p in self.peers:
            try:
                p.close()
            except OSError:
                pass
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass


def _strip_thinking_for_history(tokenizer, reply_ids: list[int], thinking: bool) -> list[int]:
    if not thinking:
        return reply_ids
    end_think = tokenizer.token_to_id("</think>")
    if end_think is not None and end_think in reply_ids:
        idx = reply_ids.index(end_think)
        return reply_ids[idx:]
    return reply_ids


def _serve_client(conn: socket.socket, addr, engine, bus: _RankControlBus, default_max_tokens: int) -> None:
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    banner = (
        "======================================================================\n"
        f"  TPOT41 — DeepSeek-V4.1 Single-Stream Engine ({getattr(engine, 'platform', '8x 950DT')}, {engine.cfg.max_seq_len // 1024}K KV)\n"
        "  Commands: /reset (clear context) | /think (toggle CoT) | /quit\n"
        "======================================================================\n"
    )
    conn.sendall(banner.encode("utf-8"))

    history_ids: list[int] = []
    thinking = False
    max_tokens = default_max_tokens
    fp = conn.makefile("rb")

    while True:
        prompt_tag = "\n[User (think)]> " if thinking else "\n[User]> "
        conn.sendall(prompt_tag.encode("utf-8"))
        raw = fp.readline()
        if not raw:
            break
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        if line in ("/quit", "/exit"):
            conn.sendall(b"Bye!\n")
            break
        if line == "/reset":
            history_ids.clear()
            conn.sendall(b"[Context cleared]\n")
            continue
        if line == "/think":
            thinking = not thinking
            state = "ON (<think>)" if thinking else "OFF (fast chat)"
            conn.sendall(f"[Thinking mode: {state}]\n".encode("utf-8"))
            continue
        if line.startswith("/max "):
            try:
                max_tokens = max(16, min(4096, engine.stop_pos - engine.start_pos - 80, int(line.split()[1])))
                conn.sendall(f"[max_new_tokens = {max_tokens}]\n".encode("utf-8"))
            except (IndexError, ValueError):
                conn.sendall(b"[Usage: /max <16..4096>]\n")
            continue
        if line == "/help":
            conn.sendall(b"[Commands: /reset, /think, /max <N>, /quit]\n")
            continue

        turn_ids = engine.encode_turn(line, thinking=thinking)
        full_prompt = history_ids + turn_ids
        max_prompt = max(64, engine.stop_pos - engine.start_pos - max_tokens - 16)
        if len(full_prompt) > max_prompt:
            full_prompt = full_prompt[-max_prompt:]
        if bus is not None:
            bus.broadcast_task(1, max_tokens, full_prompt)

        conn.sendall(b"\n[DeepSeek-V4.1]> " + (b"<think>" if thinking else b""))
        decoder = _IncrementalUTF8Decoder(engine.tokenizer)
        reply_ids: list[int] = []
        final_stats = None

        for tok_chunk, done, stats in engine.generate_stream(full_prompt, max_new_tokens=max_tokens):
            if tok_chunk:
                reply_ids.extend(tok_chunk)
                text_delta = decoder.push(tok_chunk, final=done)
                if text_delta:
                    conn.sendall(text_delta.encode("utf-8"))
            if done:
                tail_delta = decoder.push([], final=True)
                if tail_delta:
                    conn.sendall(tail_delta.encode("utf-8"))
                final_stats = stats

        if final_stats is not None and "client_summary" in final_stats:
            conn.sendall(final_stats["client_summary"].encode("utf-8"))
        elif final_stats is not None:
            summary = (
                f"\n\n  [TTFT: {final_stats['prefill_ms']:.1f} ms ({final_stats['prefill_tokens']} tok) | "
                f"Decode: {final_stats['decode_tokens']} tok / {final_stats['rounds']} rounds in {final_stats['decode_ms']:.2f} ms ({final_stats['tok_per_s']:.0f} tok/s) | "
                f"TPOT: {final_stats['tpot_ms']:.3f} ms/tok | "
                f"ITL: avg {final_stats['itl_mean_ms']:.3f} ms, P50 {final_stats['itl_p50_ms']:.3f} ms, P95 {final_stats['itl_p95_ms']:.3f} ms (step P50 {final_stats['step_p50_ms']:.2f} ms) | "
                f"Accept: {final_stats['acceptance'] * 100:.1f}%]\n"
            )
            conn.sendall(summary.encode("utf-8"))

        kept_reply = _strip_thinking_for_history(engine.tokenizer, reply_ids, thinking)
        if thinking:
            kept_turn = engine.encode_turn(line, thinking=False)
            if kept_reply and kept_reply[0] == engine.tokenizer.token_to_id("</think>"):
                kept_reply = kept_reply[1:]
            history_ids.extend(kept_turn + kept_reply + [engine.eos_id])
        else:
            history_ids.extend(turn_ids + kept_reply + [engine.eos_id])


def _run_worker(args: argparse.Namespace) -> int:
    warnings.filterwarnings("ignore", message=".*allow_internel_format.*")
    warnings.filterwarnings("ignore", message=".*barrier\\(\\): using the device under current context.*")

    import torch
    import torch_npu  # noqa: F401
    import torch.distributed as dist
    from engine import TPOTEngine

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    dist.init_process_group("hccl")

    probe = torch.tensor([local_rank + 1.0], dtype=torch.float32, device=device)
    dist.all_reduce(probe)
    if probe.item() != 36.0:
        raise RuntimeError("TP8 HCCL sanity check failed")

    bus = _RankControlBus(local_rank, 8, dist, device)
    engine = TPOTEngine(args.model, max_seq_len=args.max_seq_len)

    try:
        if local_rank == 0:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((args.host, args.port))
            srv.listen(1)
            print(
                f"\n[TPOT41] Listening on {args.host}:{args.port} — connect via: nc 127.0.0.1 {args.port}\n",
                flush=True,
            )

            def _shutdown(_signum, _frame):
                raise KeyboardInterrupt

            signal.signal(signal.SIGTERM, _shutdown)
            signal.signal(signal.SIGINT, _shutdown)

            try:
                while True:
                    conn, addr = srv.accept()
                    print(f"[TPOT41] Client connected from {addr[0]}:{addr[1]}", flush=True)
                    try:
                        _serve_client(conn, addr, engine, bus, args.max_tokens)
                    except (BrokenPipeError, ConnectionResetError, EOFError):
                        pass
                    finally:
                        try:
                            conn.close()
                        except OSError:
                            pass
                        print(f"[TPOT41] Client {addr[0]}:{addr[1]} disconnected; ready for next session.", flush=True)
            except KeyboardInterrupt:
                print("\n[TPOT41] Shutting down ...", flush=True)
                bus.broadcast_task(0)
            finally:
                srv.close()
        else:
            while True:
                try:
                    cmd, max_tokens, prompt_ids = bus.recv_task()
                except EOFError:
                    break
                if cmd == 0:
                    break
                for _toks, _done, _stats in engine.generate_stream(prompt_ids, max_new_tokens=max_tokens):
                    pass
    finally:
        bus.close()
        engine.close()
        if dist.is_initialized():
            dist.destroy_process_group()
    return 0


def main() -> int:
    args = _parse_args()
    if args.a3_url:
        from a3_backend import serve
        return serve(args, _serve_client)
    if args.worker or "LOCAL_RANK" in os.environ:
        return _run_worker(args)
    return _run_supervisor(args)


if __name__ == "__main__":
    raise SystemExit(main())
