"""Run from the host. Compare all generated IDs, not decoded text or timing."""
import ast
import re
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]


def run(extra):
    cmd = [str(root / "run_native_a3.sh"), "--tokens", "8", *sys.argv[1:], *extra]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, cwd=root)
    print(result.stdout, flush=True)
    result.check_returncode()
    rows = re.findall(r"^output (\[[\d, ]+\])", result.stdout, re.MULTILINE)
    if not rows or (extra and "\ndraft " not in result.stdout):
        raise RuntimeError("Need at least one full speculative verification")
    return ast.literal_eval(rows[-1])


if __name__ == "__main__":
    if "--dspark" in sys.argv:
        raise SystemExit("Pass only arguments common to both paths")
    reference = run([])
    actual = run(["--dspark"])
    if reference != actual:
        raise RuntimeError((reference, actual))
    print("Matched", len(actual), "tokens", actual)
