"""Summarize one or more --profile logs, excluding prefill."""
import ast
from collections import Counter
import re
import sys
from pathlib import Path


def summarize(path):
    rows = []
    counts = Counter()
    for line in Path(path).read_text().splitlines():
        match = re.match(r"output (\[[\d, ]+\])", line)
        if match:
            rows.append(ast.literal_eval(match[1]))
        if line.startswith("stats ") and len(rows) > 1:
            counts.update(ast.literal_eval(line[6:]))
        if line.startswith("decode ms/token "):
            tokens = len(rows[-1]) - 1
            print(path, "TPOT", line.split()[-1], "ms", tokens, "decode tokens",
                  len(rows) - 1, "steps")
            print("IDs", rows[-1])
            for k, v in counts.items():
                if k == "expert_MiB":
                    print("  expert weight MiB/token", round(v / tokens, 2))
                else:
                    print(" ", k, "ms/token", round(v * 1000 / tokens, 2))
            rows.clear()
            counts.clear()


if __name__ == "__main__":
    for path in sys.argv[1:]:
        summarize(path)
