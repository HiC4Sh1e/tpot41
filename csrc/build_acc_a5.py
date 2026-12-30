#!/usr/bin/env python3
"""Build pipeline for compiling tpot41 Ascend C (.asc) operators with acc-a5.

Pipeline per operator:
  1. Device IR export : csrc/<op>.asc -> dav-c310-{cube,vec} .bc/.ll via ccec -flto
                        + llvm-link -S / llvm-dis + 3rdparty/acc-a5/tools/inline.py
  2. Native codegen   : acc-a5-native (with per-operator optimal flags from
                        csrc/acc_a5_profiles.json) -> csrc/build_acc_a5/elfs/<op>/*.elf
  3. Host ABI wrapper : Generate csrc/build_acc_a5/wrappers/<op>_wrapper.cpp using
                        csrc/acc_a5_runtime.h (preserving exact extern "C" ABI) and
                        compile (+ *_host.cpp where applicable) into
                        csrc/build_acc_a5/lib<op>.so.

Usage:
  python3 csrc/build_acc_a5.py
  python3 csrc/build_acc_a5.py --ops spec,vocab,attn_indexed
  python3 csrc/build_acc_a5.py --generate-only --ops spec,vocab,attn_indexed
  python3 csrc/build_acc_a5.py --dry-run
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

CSRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = CSRC_DIR.parent
ACC_A5_DIR = REPO_ROOT / "3rdparty" / "acc-a5"
DEFAULT_PROFILES = CSRC_DIR / "acc_a5_profiles.json"
DEFAULT_OUT_DIR = CSRC_DIR / "build_acc_a5"

MTE_FLAGS = [
    "-DV41_MTE_BLOCKS=16",
    "-DV41_MTE_BANKS=2",
    "-DV41_MTE_POLL_LIMIT=8388608",
]

V41_ENV_SWITCHES = (
    "V41_STRICT_EXACT",
    "V41_MOE_AR_WIRE",
    "V41_TARGET_MX4_K",
    "V41_LM_HEAD_PREC",
    "V41_KV_FP8",
    "V41_CUT2B_WOB_OVERLAP",
    "V41_CUT2A1_W2_DUAL",
)


def _parse_c_int(val: str) -> int | None:
    m = re.match(r"^\s*(-?(?:0x[0-9a-fA-F]+|[0-9]+))[uUlL]*\s*$", val)
    return int(m.group(1), 0) if m else None


def resolve_v41_defines(
    cli_defines: list[str],
    strict_exact: bool = False,
) -> tuple[tuple[str, ...], dict[str, int]]:
    """Resolve V41 compile-time defines (CLI > env > csrc/v41_config.h defaults)."""
    raw: dict[str, str] = {}
    for name in V41_ENV_SWITCHES:
        val = os.environ.get(name, "").strip()
        if val:
            raw[name] = val
    if strict_exact:
        raw["V41_STRICT_EXACT"] = "1"
    for item in cli_defines:
        tok = item.strip()
        if not tok:
            continue
        if tok.startswith("-D"):
            tok = tok[2:].strip()
        if "=" in tok:
            k, v = tok.split("=", 1)
            raw[k.strip()] = v.strip()
        else:
            raw[tok] = "1"

    flags = tuple(f"-D{k}={v}" for k, v in raw.items())

    strict_val = _parse_c_int(raw.get("V41_STRICT_EXACT", "0")) or 0
    eff: dict[str, int] = {
        "V41_STRICT_EXACT": strict_val,
        "V41_MOE_AR_WIRE": 0 if strict_val else 2,
        "V41_TARGET_MX4_K": 5 if strict_val else 3,
        "V41_LM_HEAD_PREC": 0 if strict_val else 1,
        "V41_KV_FP8": 0 if strict_val else 1,
        "V41_CUT2B_WOB_OVERLAP": 0 if strict_val else 1,
        "V41_CUT2A1_W2_DUAL": 0,
    }
    for k, v in raw.items():
        iv = _parse_c_int(v)
        if iv is not None:
            eff[k] = iv
    return flags, eff


@dataclass(frozen=True)
class OpSpec:
    name: str
    asc_file: str
    host_sources: tuple[str, ...] = ()
    extra_cxx_flags: tuple[str, ...] = ()
    uses_hccl: bool = False


OP_SPECS: dict[str, OpSpec] = {
    "moe": OpSpec("moe", "moe.asc", ("moe_host.cpp",), tuple(MTE_FLAGS), True),
    "draft_ffn": OpSpec("draft_ffn", "draft_ffn.asc", ("draft_ffn_host.cpp",), tuple(MTE_FLAGS), True),
    "input": OpSpec("input", "input.asc", (), tuple(MTE_FLAGS), False),
    "attn_normal": OpSpec("attn_normal", "attn_normal.asc"),
    "attn_indexed": OpSpec("attn_indexed", "attn_indexed.asc"),
    "draft_attn": OpSpec("draft_attn", "draft_attn.asc"),
    "epilogue": OpSpec("epilogue", "epilogue.asc"),
    "spec": OpSpec("spec", "spec.asc"),
    "vocab": OpSpec("vocab", "vocab.asc"),
    "comm": OpSpec("comm", "comm.asc"),
    "fused_normal_moe": OpSpec("fused_normal_moe", "fused_normal_moe.asc", (), tuple(MTE_FLAGS), False),
    "fused_indexed_moe": OpSpec("fused_indexed_moe", "fused_indexed_moe.asc", (), tuple(MTE_FLAGS), False),
    "fused_draft_layer": OpSpec("fused_draft_layer", "fused_draft_layer.asc", (), tuple(MTE_FLAGS), False),
    "fused_target_40l": OpSpec("fused_target_40l", "fused_target_40l.asc", (), tuple(MTE_FLAGS), False),
    "fused_bookend_pairs": OpSpec("fused_bookend_pairs", "fused_bookend_pairs.asc", (), tuple(MTE_FLAGS), False),
    "super_draft_pair_a": OpSpec("super_draft_pair_a", "super_draft_pair_a.asc", (), tuple(MTE_FLAGS), False),
    "super_target_pair_b": OpSpec("super_target_pair_b", "super_target_pair_b.asc", (), tuple(MTE_FLAGS), False),
}

ALL_OPS = tuple(OP_SPECS.keys())


@dataclass
class KernelInfo:
    name: str
    core_type: str  # "Cube" | "Vector" | "Mixed"
    namespace: str = ""

    @property
    def qualified_name(self) -> str:
        return f"{self.namespace}::{self.name}" if self.namespace else self.name


@dataclass
class LaunchSite:
    kernel_expr: str
    base_name: str
    template_args: str
    elf_stem: str
    symbol_name: str
    core_type: str


# ---------------------------------------------------------------------------
# Environment & Toolchain Discovery
# ---------------------------------------------------------------------------

def discover_ascend_home() -> Path | None:
    for var in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        val = os.environ.get(var, "").strip()
        if val and Path(val).is_dir():
            return Path(val).resolve()
    bisheng = shutil.which("bisheng")
    if bisheng:
        return Path(bisheng).resolve().parents[1]
    for cand in (
        Path("/usr/local/Ascend/cann"),
        *sorted(Path("/usr/local/Ascend").glob("cann-*"), reverse=True),
        Path("/usr/local/Ascend/ascend-toolkit/latest"),
    ):
        if (cand / "bin" / "bisheng").is_file() or (cand / "lib64").is_dir():
            return cand.resolve()
    return None


def find_tool(name: str, asc_home: Path | None, env_var: str | None = None) -> str | None:
    if env_var:
        val = os.environ.get(env_var, "").strip()
        if val:
            return val
    found = shutil.which(name)
    if found:
        return found
    if asc_home is not None:
        for rel in (
            f"bin/{name}",
            f"compiler/ccec_compiler/bin/{name}",
            f"tools/compiler/bin/{name}",
            f"aarch64-linux/ccec_compiler/bin/{name}",
            f"x86_64-linux/ccec_compiler/bin/{name}",
        ):
            cand = asc_home / rel
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    return None


def find_acc_a5_native(build_if_missing: bool = False, dry_run: bool = False) -> Path | None:
    env_bin = os.environ.get("ACC_A5_NATIVE", "").strip()
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin).resolve()
    for cand in (
        ACC_A5_DIR / "build" / "cmake" / "acc-a5-native",
        ACC_A5_DIR / "build" / "acc-a5-native",
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()
    which_bin = shutil.which("acc-a5-native")
    if which_bin:
        return Path(which_bin).resolve()
    if build_if_missing and ACC_A5_DIR.is_dir():
        cmake_dir = ACC_A5_DIR / "build" / "cmake"
        cfg_cmd = ["cmake", "-S", str(ACC_A5_DIR), "-B", str(cmake_dir), "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=OFF"]
        bld_cmd = ["cmake", "--build", str(cmake_dir), "--parallel", "--target", "acc-a5-native"]
        if dry_run:
            print("[dry-run]", " ".join(cfg_cmd))
            print("[dry-run]", " ".join(bld_cmd))
            return cmake_dir / "acc-a5-native"
        subprocess.run(cfg_cmd, check=True)
        subprocess.run(bld_cmd, check=True)
        return cmake_dir / "acc-a5-native"
    return None


def load_profiles(profile_path: Path) -> tuple[list[str], dict[str, dict]]:
    data = json.loads(profile_path.read_text(encoding="utf-8"))
    default_flags = list(data.get("default", ["-O2"]))
    raw_ops = data.get("operators", {})
    ops: dict[str, dict] = {}
    for k, v in raw_ops.items():
        if isinstance(v, list):
            ops[k] = {"flags": list(v)}
        elif isinstance(v, dict):
            ops[k] = dict(v)
            ops[k].setdefault("flags", list(default_flags))
    return default_flags, ops


def get_op_flags(op_name: str, default_flags: list[str], profiles: dict[str, dict], extra_flags: list[str]) -> list[str]:
    entry = profiles.get(op_name)
    base = list(entry["flags"]) if entry and "flags" in entry else list(default_flags)
    flags = base + list(extra_flags)
    if op_name in ("fused_bookend_pairs", "super_draft_pair_a", "super_target_pair_b") and "--remat-frame-args" not in flags:
        flags.append("--remat-frame-args")
    return flags


# ---------------------------------------------------------------------------
# .asc Parsing & Generic Host Wrapper Generation
# ---------------------------------------------------------------------------

_GLOBAL_RE = re.compile(
    r"__global__\s+([^{;]*?)\bvoid\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
    re.MULTILINE,
)

_LAUNCH_RE = re.compile(
    r"(?P<expr>(?:[A-Za-z_][A-Za-z0-9_]*::)*[A-Za-z_][A-Za-z0-9_]*)"
    r"(?P<tpl>\s*<[^<>]+>)?"
    r"\s*<<<(?P<cfg>.*?)>>>\s*\(",
    re.MULTILINE | re.DOTALL,
)


def _strip_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL)
    code = re.sub(r"//[^\n]*", "", code)
    return code


def _find_matching_brace(src: str, open_idx: int) -> int:
    depth = 0
    i = open_idx
    n = len(src)
    in_str = False
    in_chr = False
    while i < n:
        ch = src[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
        elif in_chr:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "'":
                in_chr = False
        else:
            if ch == "/" and i + 1 < n and src[i + 1] == "/":
                nl = src.find("\n", i + 2)
                i = n if nl == -1 else nl + 1
                continue
            if ch == "/" and i + 1 < n and src[i + 1] == "*":
                end = src.find("*/", i + 2)
                i = n if end == -1 else end + 2
                continue
            if ch == '"':
                in_str = True
            elif ch == "'":
                in_chr = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    return -1


def _find_matching_paren(src: str, open_idx: int) -> int:
    depth = 0
    i = open_idx
    n = len(src)
    in_str = False
    in_chr = False
    while i < n:
        ch = src[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
        elif in_chr:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "'":
                in_chr = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "'":
                in_chr = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    return -1


def _split_top_level_commas(s: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    p_depth = 0
    b_depth = 0
    a_depth = 0
    for ch in s:
        if ch == "(":
            p_depth += 1
        elif ch == ")":
            p_depth = max(0, p_depth - 1)
        elif ch == "[":
            b_depth += 1
        elif ch == "]":
            b_depth = max(0, b_depth - 1)
        elif ch == "<":
            a_depth += 1
        elif ch == ">":
            a_depth = max(0, a_depth - 1)
        elif ch == "," and p_depth == 0 and b_depth == 0 and a_depth == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def parse_kernels(asc_text: str) -> dict[str, KernelInfo]:
    """Discover all __global__ kernel definitions and their CoreType."""
    clean = _strip_comments(asc_text)
    kernels: dict[str, KernelInfo] = {}
    for m in _GLOBAL_RE.finditer(clean):
        quals = m.group(1)
        name = m.group(2)
        if "__cube__" in quals:
            core = "Cube"
        elif "__vector__" in quals:
            core = "Vector"
        else:
            core = "Mixed"
        kernels[name] = KernelInfo(name=name, core_type=core)
    return kernels


def _sanitize_elf_stem(base_name: str, tpl_args: str) -> str:
    if not tpl_args:
        return base_name
    inner = tpl_args.strip()[1:-1]
    tokens = [re.sub(r"[^A-Za-z0-9_-]+", "", t.strip()) for t in inner.split(",")]
    tokens = [t.replace("-", "neg") for t in tokens if t]
    return f"{base_name}__{'_'.join(tokens)}" if tokens else base_name


def _extract_int_defines(asc_text: str) -> dict[str, int]:
    """Extract top-level `#define NAME INT` macro definitions (optional u/U/l/L suffix & trailing comments)."""
    defs: dict[str, int] = {}
    for m in re.finditer(
        r"^\s*#define\s+([A-Za-z_][A-Za-z0-9_]*)\s+([0-9]+)[uUlL]*(?:\s*(?://[^\n]*|/\*.*?\*/))?\s*$",
        asc_text,
        re.MULTILINE,
    ):
        defs.setdefault(m.group(1), int(m.group(2)))
    return defs


def _eval_simple_if_expr(expr: str, defs: dict[str, int]) -> bool | None:
    """Evaluate simple integer macro conditions (`M`, `!M`, `M == N`, `M != N`, `<`, `<=`, `>`, `>=`)."""
    s = expr.strip()
    m_un = re.match(r"^(!)?\s*([A-Za-z_][A-Za-z0-9_]*)\s*$", s)
    if m_un and m_un.group(2) in defs:
        val = bool(defs[m_un.group(2)])
        return (not val) if m_un.group(1) == "!" else val
    m_cmp = re.match(
        r"^([A-Za-z_][A-Za-z0-9_]*)\s*(==|!=|<=|>=|<|>)\s*(-?(?:0x[0-9a-fA-F]+|[0-9]+))[uUlL]*$",
        s,
    )
    if m_cmp and m_cmp.group(1) in defs:
        lhs = defs[m_cmp.group(1)]
        op = m_cmp.group(2)
        rhs = int(m_cmp.group(3), 0)
        if op == "==":
            return lhs == rhs
        if op == "!=":
            return lhs != rhs
        if op == "<":
            return lhs < rhs
        if op == "<=":
            return lhs <= rhs
        if op == ">":
            return lhs > rhs
        if op == ">=":
            return lhs >= rhs
    return None


def _preprocess_simple_if(text: str, defs: dict[str, int]) -> str:
    """Resolve `#if` / `#elif` / `#else` / `#endif` blocks for known integer macros."""
    lines = text.splitlines()
    out: list[str] = []
    # Stack entries: (is_known, active_branch, seen_else)
    stack: list[list] = []
    for line in lines:
        s = line.strip()
        if s.startswith("#if ") or s.startswith("#if\t"):
            res = _eval_simple_if_expr(s[3:], defs)
            if res is not None:
                parent_on = all(st[1] for st in stack if st[0])
                active = parent_on and res
                stack.append([True, active, active])
                continue
        if s.startswith("#if"):
            stack.append([False, True, False])
            if all(st[1] for st in stack if st[0]):
                out.append(line)
            continue
        if s == "#else" and stack:
            if stack[-1][0]:
                parent_on = all(st[1] for st in stack[:-1] if st[0])
                stack[-1][1] = parent_on and (not stack[-1][2])
                stack[-1][2] = True
                continue
        if (s.startswith("#elif ") or s.startswith("#elif\t")) and stack and stack[-1][0]:
            res = _eval_simple_if_expr(s[5:], defs)
            if res is not None:
                parent_on = all(st[1] for st in stack[:-1] if st[0])
                active = parent_on and (not stack[-1][2]) and res
                stack[-1][1] = active
                if active:
                    stack[-1][2] = True
                continue
        if s.startswith("#endif") and stack:
            if stack[-1][0]:
                stack.pop()
                continue
            stack.pop()
        if all(st[1] for st in stack if st[0]):
            out.append(line)
    return "\n".join(out)


def _expand_launch_macros(asc_text: str, host_code: str) -> str:
    """Expand function-like `#define NAME(params...) ... <<<...>>>(...)` macros used in host_code."""
    # Join backslash-continued lines first
    joined = re.sub(r"\\\n", " ", asc_text)
    macro_re = re.compile(
        r"^\s*#define\s+([A-Za-z_][A-Za-z0-9_]*)\(([^)]*)\)\s+(.+)$",
        re.MULTILINE,
    )
    macros: list[tuple[str, list[str], str]] = []
    for m in macro_re.finditer(joined):
        name = m.group(1)
        params = [p.strip() for p in m.group(2).split(",") if p.strip()]
        body = m.group(3).strip()
        if "<<<" in body:
            macros.append((name, params, body))

    for name, params, body in macros:
        call_re = re.compile(rf"\b{re.escape(name)}\s*\(")
        pos = 0
        out: list[str] = []
        while True:
            m = call_re.search(host_code, pos)
            if not m:
                out.append(host_code[pos:])
                break
            out.append(host_code[pos : m.start()])
            open_idx = m.end() - 1
            close_idx = _find_matching_paren(host_code, open_idx)
            if close_idx == -1:
                out.append(host_code[m.start() :])
                break
            args = _split_top_level_commas(host_code[open_idx + 1 : close_idx])
            expanded = body
            if len(args) == len(params):
                for p, a in zip(params, args):
                    expanded = re.sub(rf"\b{re.escape(p)}\b", lambda _, rep=a: rep, expanded)
            out.append(expanded)
            pos = close_idx + 1
        host_code = "".join(out)
    return host_code


def _extract_host_constants(asc_text: str) -> str:
    """Extract top-level and namespace-scoped constexpr scalar constants for host wrappers."""
    defs = _extract_int_defines(asc_text)
    lines = asc_text.splitlines()
    ns_stack: list[tuple[str, int]] = []
    brace_depth = 0
    out_global: list[str] = []
    out_ns: dict[str, list[str]] = {}

    ns_open_re = re.compile(r"^\s*namespace(?:\s+([A-Za-z_][A-Za-z0-9_]*))?\s*\{")
    const_re = re.compile(
        r"^\s*(?:static\s+)?constexpr\s+(?:unsigned(?:\s+int)?|int|uint32_t|int32_t|uint64_t|int64_t|size_t|float|bool)\s+"
        r"[A-Za-z_][A-Za-z0-9_]*\s*=\s*[^;]+;"
    )

    for raw_line in lines:
        line = re.sub(r"//.*$", "", raw_line)
        m_ns = ns_open_re.match(line)
        if m_ns and brace_depth == (ns_stack[-1][1] if ns_stack else 0):
            ns_name = m_ns.group(1) or ""
            brace_depth += line.count("{") - line.count("}")
            ns_stack.append((ns_name, brace_depth))
            continue

        at_scope_depth = brace_depth == (ns_stack[-1][1] if ns_stack else 0)
        if at_scope_depth and const_re.match(line):
            stmt = line.strip()
            cur_ns = ns_stack[-1][0] if ns_stack else ""
            if cur_ns:
                out_ns.setdefault(cur_ns, []).append(stmt)
            else:
                out_global.append(stmt)

        brace_depth += line.count("{") - line.count("}")
        while ns_stack and brace_depth < ns_stack[-1][1]:
            ns_stack.pop()

    def _is_host_safe(stmt: str) -> bool:
        if "sizeof(" not in stmt:
            return True
        return any(t in stmt for t in ("uint32_t", "int32_t", "uint64_t", "int64_t", "float", "bfloat16_t", "uint16_t", "uint8_t"))

    chunks: list[str] = []
    for dname, dval in defs.items():
        if dname.startswith("V41_"):
            chunks.append(f"#ifndef {dname}\n#define {dname} {dval}\n#endif")
    safe_global = [s for s in out_global if _is_host_safe(s)]
    if safe_global:
        chunks.extend(safe_global)
    for ns_name, stmts in out_ns.items():
        safe_stmts = [s for s in stmts if _is_host_safe(s)]
        if safe_stmts:
            chunks.append(f"namespace {ns_name} {{")
            chunks.extend(f"    {s}" for s in safe_stmts)
            chunks.append(f"}} // namespace {ns_name}")
    return "\n".join(chunks)


def _extract_host_helpers_and_extern_c(asc_text: str) -> str:
    """Extract all host-side extern 'C' blocks/functions and any immediately-preceding host helpers."""
    segments: list[tuple[int, int, str]] = []

    # 1. Host helper templates/validators (launch_*, validate_*, *_valid_table)
    for m in re.finditer(
        r"(?:template\s*<[^>]+>\s*)?(?:static\s+)?(?:inline\s+)?(?:void|int|bool|unsigned|uint32_t)\s+"
        r"(?:launch_[A-Za-z0-9_]+|validate_[A-Za-z0-9_]+|[A-Za-z0-9_]+_valid_table)\s*\(",
        asc_text,
    ):
        brace_open = asc_text.find("{", m.end())
        if brace_open == -1:
            continue
        brace_close = _find_matching_brace(asc_text, brace_open)
        if brace_close != -1:
            segments.append((m.start(), brace_close + 1, asc_text[m.start() : brace_close + 1]))

    # 2. `extern "C" { ... }` blocks
    for m in re.finditer(r'extern\s+"C"\s*\{', asc_text):
        open_idx = asc_text.find("{", m.start())
        close_idx = _find_matching_brace(asc_text, open_idx)
        if close_idx != -1:
            segments.append((m.start(), close_idx + 1, asc_text[m.start() : close_idx + 1]))

    # 3. Standalone `extern "C" <ret> <fn>(...) { ... }` definitions (used in moe.asc, draft_ffn.asc, draft_attn.asc)
    for m in re.finditer(r'extern\s+"C"\s+(?!\{)[A-Za-z_][A-Za-z0-9_*\s]*?\(', asc_text):
        # Skip if inside an already captured extern "C" { ... } block
        if any(s <= m.start() < e for s, e, _ in segments):
            continue
        paren_open = asc_text.find("(", m.start())
        paren_close = _find_matching_paren(asc_text, paren_open)
        if paren_close == -1:
            continue
        # Check if this is a definition (followed by '{') rather than a declaration (';')
        rest = asc_text[paren_close + 1 :].lstrip()
        if not rest.startswith("{"):
            continue
        brace_open = asc_text.find("{", paren_close + 1)
        brace_close = _find_matching_brace(asc_text, brace_open)
        if brace_close != -1:
            segments.append((m.start(), brace_close + 1, asc_text[m.start() : brace_close + 1]))

    segments.sort(key=lambda x: x[0])
    # Deduplicate overlapping segments
    merged: list[str] = []
    last_end = -1
    for s, e, text in segments:
        if s >= last_end:
            merged.append(text)
            last_end = e
    return "\n\n".join(merged)


def _rewrite_launches(
    op_name: str,
    host_code: str,
    kernels: dict[str, KernelInfo],
    symbol_map: dict[str, str] | None = None,
) -> tuple[str, list[LaunchSite]]:
    """Rewrite every `kernel[<tpl>]<<<grid, l2ctrl, stream>>>(args...)` into acc_a5_runtime launches."""
    symbol_map = symbol_map or {}
    out: list[str] = []
    sites: list[LaunchSite] = []
    pos = 0
    counter = 0

    while True:
        m = _LAUNCH_RE.search(host_code, pos)
        if not m:
            out.append(host_code[pos:])
            break

        out.append(host_code[pos : m.start()])
        expr = m.group("expr").strip()
        tpl = (m.group("tpl") or "").strip()
        cfg_parts = _split_top_level_commas(m.group("cfg"))
        grid_expr = cfg_parts[0] if len(cfg_parts) >= 1 else "1u"
        stream_expr = cfg_parts[2] if len(cfg_parts) >= 3 else "nullptr"

        paren_open = m.end() - 1
        paren_close = _find_matching_paren(host_code, paren_open)
        if paren_close == -1:
            raise ValueError(f"Unmatched '(' in kernel launch {expr} in {op_name}")
        args_str = host_code[paren_open + 1 : paren_close].strip()

        base_name = expr.split("::")[-1]
        kinfo = kernels.get(base_name)
        core_type = kinfo.core_type if kinfo else "Mixed"
        elf_stem = _sanitize_elf_stem(base_name, tpl)
        sym_name = symbol_map.get(elf_stem, symbol_map.get(base_name, elf_stem))

        sites.append(
            LaunchSite(
                kernel_expr=f"{expr}{tpl}",
                base_name=base_name,
                template_args=tpl,
                elf_stem=elf_stem,
                symbol_name=sym_name,
                core_type=core_type,
            )
        )

        kvar = f"_acc_a5_k_{counter}"
        counter += 1
        elf_rel = f"{op_name}/{elf_stem}.elf"

        launch_args = f"static_cast<uint32_t>({grid_expr}), static_cast<aclrtStream>({stream_expr})"
        if args_str:
            launch_args += f", {args_str}"

        replacement = (
            f"[&]() {{\n"
            f'        static ::tpot41::acc_a5::Kernel {kvar}("{elf_rel}", "{sym_name}", '
            f"::tpot41::acc_a5::CoreType::{core_type});\n"
            f"        return {kvar}.launch({launch_args}\n        );\n"
            f"    }}()"
        )
        out.append(replacement)
        pos = paren_close + 1

    return "".join(out), sites


def _specialize_host_templates(host_code: str) -> str:
    """Replace templated host launch helpers (e.g. launch_hc_mx8_host<MergeMode, WithComm>)
    with concrete specializations for each call site so every <<<...>>> launch has concrete template args."""
    tpl_fn_re = re.compile(
        r"template\s*<([^>]+)>\s*(?:static\s+)?(?:inline\s+)?(?:void|int|unsigned|uint32_t)\s+"
        r"([A-Za-z_][A-Za-z0-9_]*)\s*\(",
        re.MULTILINE,
    )
    search_pos = 0
    while True:
        m = tpl_fn_re.search(host_code, search_pos)
        if not m:
            break
        raw_params = _split_top_level_commas(m.group(1))
        param_names = [p.split()[-1].strip() for p in raw_params if p.strip()]
        fn_name = m.group(2)
        brace_open = host_code.find("{", m.end())
        if brace_open == -1:
            search_pos = m.end()
            continue
        brace_close = _find_matching_brace(host_code, brace_open)
        if brace_close == -1:
            search_pos = m.end()
            continue
        fn_src = host_code[m.start() : brace_close + 1]
        if "<<<" not in fn_src:
            search_pos = brace_close + 1
            continue
        # Find all concrete calls fn_name<args...>(
        call_re = re.compile(rf"\b{re.escape(fn_name)}\s*<([^<>]+)>\s*\(")
        specs: dict[str, tuple[str, list[str]]] = {}
        rest_code = host_code[: m.start()] + host_code[brace_close + 1 :]
        for cm in call_re.finditer(rest_code):
            cargs = _split_top_level_commas(cm.group(1))
            if len(cargs) != len(param_names):
                continue
            suffix = _sanitize_elf_stem("", f"<{cm.group(1)}>").lstrip("_")
            spec_name = f"{fn_name}__{suffix}"
            specs[cm.group(1).strip()] = (spec_name, cargs)
        if not specs:
            search_pos = brace_close + 1
            continue
        # Generate concrete non-template functions
        body_no_tpl = re.sub(r"^template\s*<[^>]+>\s*", "", fn_src)
        gen_fns: list[str] = []
        for raw_arg_str, (spec_name, cargs) in specs.items():
            inst = re.sub(rf"\b{re.escape(fn_name)}\b", spec_name, body_no_tpl, count=1)
            for pname, aval in zip(param_names, cargs):
                inst = re.sub(rf"\b{re.escape(pname)}\b", lambda _, r=aval: r, inst)
            gen_fns.append(inst)
        # Rewrite call sites to call concrete spec_name(
        def _repl_call(cm: re.Match) -> str:
            key = cm.group(1).strip()
            if key in specs:
                return f"{specs[key][0]}("
            return cm.group(0)
        new_rest = call_re.sub(_repl_call, rest_code)
        host_code = "\n\n".join(gen_fns) + "\n\n" + new_rest
        search_pos = 0
    return host_code


def generate_wrapper_cpp(
    op: OpSpec,
    out_dir: Path,
    symbol_map: dict[str, str] | None = None,
    extra_defs: dict[str, int] | None = None,
) -> tuple[Path, list[LaunchSite]]:
    """Generate csrc/build_acc_a5/wrappers/<op>_wrapper.cpp with exact extern 'C' ABI."""
    asc_path = CSRC_DIR / op.asc_file
    asc_text = asc_path.read_text(encoding="utf-8")
    defs = _extract_int_defines(asc_text)
    if extra_defs:
        defs.update(extra_defs)
    preprocessed_text = _preprocess_simple_if(asc_text, defs)
    kernels = parse_kernels(preprocessed_text)
    constants_block = _extract_host_constants(preprocessed_text)
    host_block = _extract_host_helpers_and_extern_c(preprocessed_text)
    host_block = _expand_launch_macros(preprocessed_text, host_block)
    host_block = _specialize_host_templates(host_block)
    rewritten_host, sites = _rewrite_launches(op.name, host_block, kernels, symbol_map)

    # If the host block references namespaces from locally #include'd .asc files
    # (e.g. ag_epilogue::kWorkers in fused_bookend_pairs.asc), extract those constants too.
    ref_namespaces = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)::[A-Za-z_]", rewritten_host))
    ref_namespaces -= {"tpot41", "acc_a5", "CoreType", "std"}
    missing_ns = {ns for ns in ref_namespaces if f"namespace {ns} {{" not in constants_block}
    if missing_ns:
        extra_const_chunks: list[str] = []
        for inc_m in re.finditer(r'^\s*#include\s+"([^"]+\.asc)"', preprocessed_text, re.MULTILINE):
            inc_path = (asc_path.parent / inc_m.group(1)).resolve()
            if not inc_path.is_file():
                continue
            inc_text = inc_path.read_text(encoding="utf-8")
            inc_defs = _extract_int_defines(inc_text)
            if extra_defs:
                inc_defs.update(extra_defs)
            inc_pre = _preprocess_simple_if(inc_text, inc_defs)
            inc_consts = _extract_host_constants(inc_pre)
            for ns in sorted(missing_ns):
                ns_pat = re.compile(rf"(namespace {re.escape(ns)} \{{.*?\}} // namespace {re.escape(ns)})", re.DOTALL)
                m_ns = ns_pat.search(inc_consts)
                if m_ns:
                    extra_const_chunks.append(m_ns.group(1))
                    missing_ns.discard(ns)
        if extra_const_chunks:
            constants_block = (constants_block + "\n" if constants_block else "") + "\n".join(extra_const_chunks)

    # Forward-declare opaque structs referenced via pointer casts (e.g. static_cast<ag_target40::LayerMeta*>(...))
    fwd_decls: dict[str, set[str]] = {}
    for m_cast in re.finditer(r"static_cast\s*<\s*([A-Za-z_][A-Za-z0-9_]*)::([A-Za-z_][A-Za-z0-9_]*)\s*\*", rewritten_host):
        ns, ty = m_cast.group(1), m_cast.group(2)
        if ns not in {"tpot41", "acc_a5", "std"} and f"struct {ty}" not in constants_block:
            fwd_decls.setdefault(ns, set()).add(ty)
    if fwd_decls:
        fwd_lines = [f"namespace {ns} {{ " + " ".join(f"struct {t};" for t in sorted(tys)) + " }"
                     for ns, tys in sorted(fwd_decls.items())]
        constants_block = (constants_block + "\n" if constants_block else "") + "\n".join(fwd_lines)

    wrappers_dir = out_dir / "wrappers"
    wrappers_dir.mkdir(parents=True, exist_ok=True)
    wrapper_path = wrappers_dir / f"{op.name}_wrapper.cpp"

    header = f"""// Auto-generated by csrc/build_acc_a5.py from {op.asc_file}
// Preserves the exact extern "C" ABI of lib{op.name}.so while launching
// acc-a5 compiled ELF binaries via csrc/acc_a5_runtime.h.

#include "acc_a5_runtime.h"
#include "v41_config.h"

#include <cstddef>
#include <cstdint>

// Host-side alias matching Ascend C bfloat16_t pointer ABI (2-byte element).
using bfloat16_t = uint16_t;

// Extracted host-side constants from {op.asc_file}
{constants_block}

// Rewritten host entry points & helpers
{rewritten_host}
"""
    wrapper_path.write_text(header, encoding="utf-8")
    return wrapper_path, sites


# ---------------------------------------------------------------------------
# Stage 1 & 2: Device IR Export & acc-a5-native ELF Compilation
# ---------------------------------------------------------------------------

def _run_cmd(cmd: list[str], log_path: Path | None = None, dry_run: bool = False, cwd: Path | None = None) -> None:
    if dry_run:
        print("[dry-run]", " ".join(cmd))
        return
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log_f:
            log_f.write(f"$ {' '.join(cmd)}\n")
            res = subprocess.run(cmd, stdout=log_f, stderr=subprocess.STDOUT, cwd=str(cwd) if cwd else None)
    else:
        res = subprocess.run(cmd, cwd=str(cwd) if cwd else None)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (rc={res.returncode}): {' '.join(cmd)}" + (f" (see {log_path})" if log_path else ""))


def _discover_ll_symbols(ll_path: Path) -> list[str]:
    if not ll_path.is_file():
        return []
    text = ll_path.read_text(encoding="utf-8", errors="ignore")
    raw = re.findall(r"define\s+[^\n]*?\bvoid\s+@([^\s(]+)\(", text)
    out: list[str] = []
    seen: set[str] = set()
    for sym in raw:
        for suf in ("_mix_aiv", "_mix_aic"):
            if sym.endswith(suf):
                sym = sym[: -len(suf)]
                break
        if sym not in seen:
            seen.add(sym)
            out.append(sym)
    return out


def _normalize_tpl_token(tok: str) -> str:
    t = tok.strip()
    if t == "true":
        return "1"
    if t == "false":
        return "0"
    m = re.match(r"^(-?[0-9]+)[uUlL]*$", t)
    if m:
        return m.group(1)
    return t


def _extract_mangled_tpl_args(sym: str, base_name: str) -> list[str] | None:
    """Extract literal template arguments from an Itanium mangled symbol containing base_name."""
    marker = f"{len(base_name)}{base_name}I"
    idx = sym.find(marker)
    if idx == -1:
        return None
    rest = sym[idx + len(marker) :]
    args: list[str] = []
    i = 0
    while i < len(rest) and rest[i] != "E":
        if rest[i] == "L":
            # Literal: L<type><val>E, e.g. Lb1E, Lj2E, Li4608E, Li_n1E
            end = rest.find("E", i + 2)
            if end == -1:
                return None
            val = rest[i + 2 : end]
            if val.startswith("n"):
                val = "-" + val[1:]
            args.append(val)
            i = end + 1
        else:
            return None
    return args


def _match_symbol(stem: str, base_name: str, tpl_args: str, symbols: list[str]) -> str:
    if stem in symbols:
        return stem
    if not tpl_args and base_name in symbols:
        return base_name
    want_args: list[str] | None = None
    if tpl_args and tpl_args.startswith("<") and tpl_args.endswith(">"):
        want_args = [_normalize_tpl_token(t) for t in _split_top_level_commas(tpl_args[1:-1])]
    # Exact base_name + template-arg match on Itanium mangled names
    exact_base_pattern = f"{len(base_name)}{base_name}"
    candidates = [s for s in symbols if exact_base_pattern in s]
    if want_args is not None:
        for sym in candidates:
            got = _extract_mangled_tpl_args(sym, base_name)
            if got == want_args:
                return sym
        for sym in candidates:
            got = _extract_mangled_tpl_args(sym, base_name)
            if got is not None and len(got) >= len(want_args) and got[: len(want_args)] == want_args:
                return sym
    else:
        for sym in candidates:
            # Prefer non-templated symbol (not followed by 'I')
            idx = sym.find(exact_base_pattern)
            after = sym[idx + len(exact_base_pattern) :]
            if not after.startswith("I"):
                return sym
    if candidates:
        return candidates[0]
    for sym in symbols:
        if base_name in sym:
            return sym
    return stem


def _asc_include_flags(asc_home: Path) -> list[str]:
    incs = [
        f"-I{CSRC_DIR}",
        f"-I{asc_home / 'include'}",
        f"-I{asc_home / 'include' / 'hccl'}",
        f"-I{asc_home / 'include' / 'ascendc'}",
        f"-I{asc_home / 'tikcpp' / 'tikcfw'}",
    ]
    for sub in (
        "asc/include",
        "asc",
        "aarch64-linux/asc/include",
        "aarch64-linux/asc",
        "aarch64-linux/include",
        "x86_64-linux/asc/include",
        "x86_64-linux/asc",
        "x86_64-linux/include",
    ):
        p = asc_home / sub
        if p.is_dir():
            incs.append(f"-I{p}")
    return incs


def export_device_ir(
    op: OpSpec,
    ir_dir: Path,
    asc_home: Path,
    bisheng: str,
    llvm_link: str | None,
    llvm_dis: str | None,
    need_cube: bool,
    need_vec: bool,
    log_path: Path,
    dry_run: bool,
    ir_flags: tuple[str, ...] = (),
    define_flags: tuple[str, ...] = (),
) -> tuple[Path | None, Path | None]:
    """Compile csrc/<op>.asc -> dav-c310-{cube,vec} .bc/.ll via bisheng -flto -c --cce-aicore-only."""
    ir_dir.mkdir(parents=True, exist_ok=True)
    asc_src = CSRC_DIR / op.asc_file
    inc_flags = _asc_include_flags(asc_home)

    def _run_export(extra_ir: tuple[str, ...]) -> tuple[Path | None, Path | None]:
        cmd = [
            bisheng,
            "-std=c++17",
            "-O2",
            "-fPIC",
            "--npu-arch=dav-3510",
            "-DASCENDC_DUMP=0",
            *op.extra_cxx_flags,
            *define_flags,
            "-flto",
            "-c",
            "--cce-aicore-only",
            *ir_flags,
            *extra_ir,
            *inc_flags,
            str(asc_src),
        ]
        _run_cmd(cmd, log_path=log_path, dry_run=dry_run, cwd=ir_dir)

        def _finalize_arch(arch_suffix: str) -> Path | None:
            raw_bc = ir_dir / f"{op.name}_{arch_suffix}.bc"
            raw_ll = ir_dir / f"{op.name}_{arch_suffix}.ll"
            inlined_ll = ir_dir / f"{op.name}_{arch_suffix}.inlined.ll"
            if dry_run:
                return inlined_ll
            matches = sorted(ir_dir.glob(f"*dav-c310-{arch_suffix}.o"))
            if not matches:
                return None
            matches[0].replace(raw_bc)
            converted = False
            for tool, targs in (
                (llvm_link, ["-S", str(raw_bc), "-o", str(raw_ll)]),
                (llvm_dis, [str(raw_bc), "-o", str(raw_ll)]),
            ):
                if tool and not converted:
                    try:
                        _run_cmd([tool, *targs], log_path=log_path, dry_run=dry_run)
                        converted = True
                    except RuntimeError:
                        if raw_ll.exists():
                            raw_ll.unlink()
            if not converted:
                return raw_bc
            return raw_ll

        c_ll = _finalize_arch("cube") if need_cube else None
        v_ll = _finalize_arch("vec") if need_vec else None
        return c_ll, v_ll

    cube_ll, vec_ll = _run_export(())
    if (not dry_run and
        ((need_vec and vec_ll is not None and vec_ll.suffix == ".bc") or
         (need_cube and cube_ll is not None and cube_ll.suffix == ".bc")) and
        "--cce-loop-vfcall-specialization=false" not in ir_flags):
        cube_ll, vec_ll = _run_export(("-mllvm", "--cce-loop-vfcall-specialization=false"))
    return cube_ll, vec_ll


def _ensure_inlined_ll(op_name: str, arch_suffix: str, ir_dir: Path, log_path: Path, dry_run: bool) -> Path | None:
    """Resolve or convert (from .bc via llvm-dis) the device .ll in ir_dir."""
    inlined_ll = ir_dir / f"{op_name}_{arch_suffix}.inlined.ll"
    raw_ll = ir_dir / f"{op_name}_{arch_suffix}.ll"
    raw_bc = ir_dir / f"{op_name}_{arch_suffix}.bc"
    if inlined_ll.is_file():
        return inlined_ll
    if not raw_ll.is_file() and raw_bc.is_file():
        llvm_dis = None
        for cand in (
            ACC_A5_DIR / "build" / "sdk" / "bin" / "llvm-dis",
            shutil.which("llvm-dis"),
        ):
            if cand and Path(cand).is_file():
                llvm_dis = str(cand)
                break
        if not llvm_dis:
            raise RuntimeError(f"Found {raw_bc} but no llvm-dis available to disassemble it")
        _run_cmd([llvm_dis, str(raw_bc), "-o", str(raw_ll)], log_path=log_path, dry_run=dry_run)
    if raw_ll.is_file():
        return raw_ll
    return None


def _audit_elf_disasm(
    elf_path: Path,
    llvm_objdump: str,
    log_path: Path | None = None,
    dry_run: bool = False,
) -> None:
    """Fail fast if llvm-objdump -d reports any <unknown> instructions in elf_path."""
    cmd = [llvm_objdump, "-d", str(elf_path)]
    if dry_run:
        print("[dry-run]", " ".join(cmd))
        return
    res = subprocess.run(cmd, capture_output=True, text=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log_f:
            log_f.write(f"$ {' '.join(cmd)} (audit)\n")
    if res.returncode != 0:
        raise RuntimeError(
            f"llvm-objdump audit failed (rc={res.returncode}) on {elf_path}: {res.stderr.strip()}"
        )
    bad_lines = [line.strip() for line in res.stdout.splitlines() if "<unknown>" in line]
    if bad_lines:
        sample = "; ".join(bad_lines[:5])
        raise RuntimeError(
            f"Disassembly audit failed for {elf_path.name}: {len(bad_lines)} <unknown> "
            f"instruction(s) found (sample: {sample})"
        )


def compile_op(
    op: OpSpec,
    out_dir: Path,
    flags: list[str],
    asc_home: Path | None,
    acc_a5_bin: Path | None,
    ccec: str | None,
    llvm_link: str | None,
    llvm_dis: str | None,
    llvm_objdump: str | None,
    cxx: str | None,
    generate_only: bool,
    ir_only: bool,
    elf_only: bool,
    wrappers_only: bool,
    no_disasm_audit: bool,
    dry_run: bool,
    ir_flags: tuple[str, ...] = (),
    define_flags: tuple[str, ...] = (),
    effective_defs: dict[str, int] | None = None,
) -> str:
    log_path = out_dir / f"{op.name}.log"
    if not dry_run and log_path.exists():
        log_path.unlink()

    # Step 1: Parse .asc & generate initial wrapper to discover all launch sites
    elf_dir = out_dir / "elfs" / op.name
    sym_map_path = elf_dir / "symbol_map.json"
    existing_sym_map: dict[str, str] | None = None
    if wrappers_only and sym_map_path.is_file():
        existing_sym_map = json.loads(sym_map_path.read_text(encoding="utf-8"))

    wrapper_path, sites = generate_wrapper_cpp(op, out_dir, symbol_map=existing_sym_map, extra_defs=effective_defs)
    if generate_only:
        return f"[GEN] {op.name}: {wrapper_path.name} ({len(sites)} launch sites)"

    if not elf_only and asc_home is None:
        raise RuntimeError("ASCEND_HOME_PATH not found; please source CANN set_env.sh")

    elf_dir.mkdir(parents=True, exist_ok=True)
    ir_dir = out_dir / "ir" / op.name

    # Deduplicate unique kernels to compile
    unique_sites: dict[str, LaunchSite] = {}
    for s in sites:
        unique_sites.setdefault(s.elf_stem, s)

    need_cube = any(s.core_type in ("Cube", "Mixed") for s in unique_sites.values())
    need_vec = any(s.core_type in ("Vector", "Mixed") for s in unique_sites.values())

    op_ir_flags = ir_flags
    if ir_only:
        if not ccec:
            raise RuntimeError("ccec compiler not found in PATH or ASCEND_HOME_PATH")
        assert asc_home is not None
        cube_ll, vec_ll = export_device_ir(
            op, ir_dir, asc_home, ccec, llvm_link, llvm_dis, need_cube, need_vec, log_path, dry_run,
            ir_flags=op_ir_flags, define_flags=define_flags,
        )
        return f"[IR] {op.name}: cube={cube_ll.name if cube_ll else '-'} vec={vec_ll.name if vec_ll else '-'}"

    symbol_map: dict[str, str] = {}
    if not wrappers_only:
        if not acc_a5_bin:
            raise RuntimeError(
                "acc-a5-native binary not found; build 3rdparty/acc-a5 or pass --build-compiler"
            )
        if elf_only:
            cube_ll = _ensure_inlined_ll(op.name, "cube", ir_dir, log_path, dry_run) if need_cube else None
            vec_ll = _ensure_inlined_ll(op.name, "vec", ir_dir, log_path, dry_run) if need_vec else None
        else:
            if not ccec:
                raise RuntimeError("ccec compiler not found in PATH or ASCEND_HOME_PATH")
            assert asc_home is not None
            cube_ll, vec_ll = export_device_ir(
                op, ir_dir, asc_home, ccec, llvm_link, llvm_dis, need_cube, need_vec, log_path, dry_run,
                ir_flags=op_ir_flags, define_flags=define_flags,
            )

        # Resolve exact mangled kernel symbols from both exported .ll files
        ll_syms: list[str] = []
        if not dry_run:
            for p in (vec_ll, cube_ll):
                if p:
                    for s in _discover_ll_symbols(p):
                        if s not in ll_syms:
                            ll_syms.append(s)
        for stem, site in unique_sites.items():
            sym = _match_symbol(stem, site.base_name, site.template_args, ll_syms) if ll_syms else site.symbol_name
            symbol_map[stem] = sym
            out_elf = elf_dir / f"{stem}.elf"
            cmd = [str(acc_a5_bin), *flags]
            if len(unique_sites) > 1 or sym != site.base_name:
                cmd += ["--kernel", sym]
            if site.core_type == "Mixed":
                assert cube_ll is not None and vec_ll is not None
                cmd += ["--mixed", str(cube_ll), str(vec_ll)]
            elif site.core_type == "Cube":
                assert cube_ll is not None
                cmd.append(str(cube_ll))
            else:
                assert vec_ll is not None
                cmd.append(str(vec_ll))
            cmd += ["-o", str(out_elf)]
            _run_cmd(cmd, log_path=log_path, dry_run=dry_run)
            if llvm_objdump and not no_disasm_audit:
                _audit_elf_disasm(out_elf, llvm_objdump, log_path=log_path, dry_run=dry_run)

        # Save resolved symbol map & regenerate wrapper with resolved exact ELF symbol names
        if symbol_map and not dry_run:
            sym_map_path.write_text(json.dumps(symbol_map, indent=2) + "\n", encoding="utf-8")
            wrapper_path, _ = generate_wrapper_cpp(op, out_dir, symbol_map=symbol_map, extra_defs=effective_defs)

        if elf_only:
            return f"[ELF] {op.name}: compiled {len(unique_sites)} ELFs"

    # Step 3: Compile host wrapper (+ optional *_host.cpp) into lib<op>.so
    if not cxx:
        raise RuntimeError("Host C++ compiler (g++/c++/clang++) not found")

    so_path = out_dir / f"lib{op.name}.so"
    tmp_so = out_dir / f"lib{op.name}.so.tmp"
    host_srcs = [str(CSRC_DIR / hs) for hs in op.host_sources] + [str(wrapper_path)]
    libs = [f"-L{asc_home / 'lib64'}", "-lascendcl", "-ldl"]
    if op.uses_hccl:
        libs.append("-lhccl")
        if (asc_home / "lib64" / "libhcomm.so").exists():
            libs.append("-lhcomm")
        if (asc_home / "lib64" / "libc_sec.so").exists():
            libs.append("-lc_sec")

    cxx_cmd = [
        cxx,
        "-std=c++17",
        "-O2",
        "-fPIC",
        "-shared",
        f'-DTPOT41_ACC_A5_ELF_DIR_DEFAULT="{out_dir / "elfs"}"',
        *op.extra_cxx_flags,
        *define_flags,
        f"-I{CSRC_DIR}",
        f"-I{asc_home / 'include'}",
        f"-I{asc_home / 'include' / 'hccl'}",
        *host_srcs,
        *libs,
        "-o",
        str(tmp_so),
    ]
    _run_cmd(cxx_cmd, log_path=log_path, dry_run=dry_run)
    if not dry_run:
        tmp_so.rename(so_path)
        size = so_path.stat().st_size
        return f"[OK] lib{op.name}.so ({size} bytes, {len(unique_sites)} ELFs)"
    return f"[DRY-RUN] lib{op.name}.so ({len(unique_sites)} ELFs)"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compile tpot41 csrc operators with acc-a5.")
    p.add_argument(
        "--ops",
        type=str,
        default=",".join(ALL_OPS),
        help=f"Comma-separated list of operators to build (default: all {len(ALL_OPS)}: {','.join(ALL_OPS)})",
    )
    p.add_argument("--profile", type=Path, default=DEFAULT_PROFILES, help="Path to acc_a5_profiles.json")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory (default: csrc/build_acc_a5)")
    p.add_argument("--jobs", "-j", type=int, default=min(4, os.cpu_count() or 1), help="Parallel build jobs")
    p.add_argument("--extra-flag", action="append", default=[], help="Extra flag passed to acc-a5-native (repeatable)")
    p.add_argument(
        "--strict-exact",
        action="store_true",
        help="Preset -DV41_STRICT_EXACT=1 (locks all un-overridden V41_* switches to strict bit-exact zero-loss values)",
    )
    p.add_argument(
        "--define",
        action="append",
        default=[],
        metavar="NAME[=VAL]",
        help="Define compile-time macro passed to device IR export & host C++ compilation (repeatable; CLI overrides env)",
    )
    p.add_argument(
        "-D",
        dest="short_defines",
        action="append",
        default=[],
        metavar="NAME[=VAL]",
        help="Short form of --define NAME[=VAL] (e.g. -DV41_LM_HEAD_PREC=0)",
    )
    p.add_argument("--build-compiler", action="store_true", help="Auto-build 3rdparty/acc-a5 if acc-a5-native is missing")
    p.add_argument("--generate-only", action="store_true", help="Only generate host wrapper .cpp files (no CANN required)")
    p.add_argument("--ir-only", action="store_true", help="Only export device .ll/.bc IR via ccec -flto")
    p.add_argument("--elf-only", action="store_true", help="Only compile existing .ll/.bc IR to .elf via acc-a5-native")
    p.add_argument("--wrappers-only", action="store_true", help="Skip ccec/acc-a5-native and only compile host .so wrappers")
    p.add_argument("--no-disasm-audit", action="store_true", help="Disable automatic llvm-objdump -d <unknown> audit gate")
    p.add_argument("--dry-run", action="store_true", help="Print build commands without executing them")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    selected_ops = [tok.strip() for tok in args.ops.split(",") if tok.strip()]
    unknown = [op for op in selected_ops if op not in OP_SPECS]
    if unknown:
        print(f"error: unknown operator(s): {', '.join(unknown)} (valid: {', '.join(ALL_OPS)})", file=sys.stderr)
        return 2

    default_flags, profiles = load_profiles(args.profile)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    asc_home = None if args.generate_only else discover_ascend_home()
    acc_a5_bin = None if (args.generate_only or args.ir_only or args.wrappers_only) else find_acc_a5_native(args.build_compiler, args.dry_run)
    ccec = None if (args.generate_only or args.elf_only or args.wrappers_only) else (find_tool("bisheng", asc_home, "BISHENG") or find_tool("ccec", asc_home, "CCEC"))
    llvm_link = None if (args.generate_only or args.elf_only or args.wrappers_only) else find_tool("llvm-link", asc_home, "LLVM_LINK")
    llvm_dis = None if (args.generate_only or args.elf_only or args.wrappers_only) else find_tool("llvm-dis", asc_home, "LLVM_DIS")
    llvm_objdump = (
        None
        if (args.generate_only or args.ir_only or args.wrappers_only or args.no_disasm_audit)
        else find_tool("llvm-objdump", asc_home, "LLVM_OBJDUMP")
    )
    cxx = None if (args.generate_only or args.ir_only or args.elf_only) else (os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++") or shutil.which("clang++"))

    define_flags, effective_defs = resolve_v41_defines(
        list(args.define) + list(args.short_defines),
        strict_exact=args.strict_exact,
    )
    print(
        f"[build_acc_a5] defines: {' '.join(define_flags) if define_flags else '(v41_config.h defaults)'} "
        f"[strict={effective_defs['V41_STRICT_EXACT']} moe_wire={effective_defs['V41_MOE_AR_WIRE']} "
        f"target_k={effective_defs['V41_TARGET_MX4_K']} lm_head={effective_defs['V41_LM_HEAD_PREC']} "
        f"kv_fp8={effective_defs['V41_KV_FP8']} cut2b={effective_defs['V41_CUT2B_WOB_OVERLAP']} "
        f"cut2a1={effective_defs['V41_CUT2A1_W2_DUAL']}]"
    )

    rc = 0
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futs = {}
        for op_name in selected_ops:
            op = OP_SPECS[op_name]
            op_flags = get_op_flags(op_name, default_flags, profiles, args.extra_flag)
            op_ir_flags = tuple(profiles.get(op_name, {}).get("ir_flags", []))
            fut = pool.submit(
                compile_op,
                op,
                out_dir,
                op_flags,
                asc_home,
                acc_a5_bin,
                ccec,
                llvm_link,
                llvm_dis,
                llvm_objdump,
                cxx,
                args.generate_only,
                args.ir_only,
                args.elf_only,
                args.wrappers_only,
                args.no_disasm_audit,
                args.dry_run,
                op_ir_flags,
                define_flags,
                effective_defs,
            )
            futs[fut] = op_name

        for fut in as_completed(futs):
            op_name = futs[fut]
            try:
                msg = fut.result()
                print(f"  {msg}")
            except Exception as exc:
                print(f"  [FAIL] {op_name}: {exc}", file=sys.stderr)
                rc = 1

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
