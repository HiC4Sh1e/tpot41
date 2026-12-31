"""Verify all three Flash prompts including token IDs, commit boundaries and TP8 checks."""
import argparse
import ast
from pathlib import Path
from audit_context import audit_lines
from parity_result import summarize


def read(path, repeats, clocks):
    summarize(path, repeats)
    groups = {}
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("case -1 "):
            name = ast.literal_eval(line.split(maxsplit=2)[2])
            if name in groups:
                raise ValueError("duplicate prompt")
            groups[name] = []
        if groups:
            groups[name].append(line)
    if len(groups) != 3:
        raise ValueError("expected three prompts")
    results = {}
    for (name, lines), prefix in zip(groups.items(), (4, 6, 21)):
        print(repr(name[:12]))
        results[name] = audit_lines(lines, prefix, 48, repeats, True, clocks, short=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--require-clocks", action="store_true")
    args = parser.parse_args()
    result = read(args.path, args.repeats, args.require_clocks)
    if args.reference:
        if read(args.reference, args.repeats, False) != result:
            raise ValueError("different output IDs or commit boundaries")
        print("identical output tokens and commit boundaries for all three prompts")
