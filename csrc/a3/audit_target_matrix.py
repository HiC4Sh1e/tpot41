"""Check Target schedules against a shared serial reference and each other."""
import argparse
from pathlib import Path

from audit_context import audit_lines


def audit_matrix(path, prefix, tokens, baseline=None, attention=False, stages=False, workspace=False, query=False, expert=False):
    names = ("full sio publish warm down gate repeat" if expert else
             "control alias repeat query both" if query else
             "control alias repeat" if workspace else
             "control combined draft tail verify embed repeat" if stages else
             "control pv qkpv repeat" if attention else
             "control fp4 hc w2 w2pipe hc2 combined unpaired cold repeat").split()
    lines = path.read_text(errors="replace").splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("target variant ")]
    if not starts:
        raise ValueError("no schedules")
    header = lines[:starts[0]]
    graph = []
    reference = None
    if baseline:
        prior = baseline.read_text(errors="replace").splitlines()
        def digest(rows):
            value, = [row.split()[-1] for row in rows if row.startswith("prefix sha256 ")]
            if len(bytes.fromhex(value)) != 32:
                raise ValueError("invalid prefix digest")
            return value
        if digest(header) != digest(prior):
            raise ValueError("different inputs")
        print("independent baseline")
        reference = audit_lines(prior, prefix, tokens, 5, True, False)
    for start, end in zip(starts, starts[1:]+[len(lines)]):
        print(lines[start])
        body = lines[start+1:end]
        # A graph is captured once, then replayed at stable descriptor addresses.
        captured = [s for s in body if s.startswith("K5 graph kernels per rank ")]
        if captured:
            graph = captured
        if expert and (not any(s.startswith("expert lane ticks ") for s in body)
                       or not any(s.startswith("MoE16 completed epochs ") for s in body)):
            raise ValueError("missing expert timing or completion counters")
        result = audit_lines(header+([] if captured else graph)+body, prefix, tokens, 5, True, expert)
        if reference is not None and reference != result:
            raise ValueError("output or commit boundaries changed")
        reference = result
    if [lines[i].split()[-1] for i in starts] != names:
        raise ValueError("incomplete schedule sweep")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--prefix", type=int, default=1029)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--attention", action="store_true")
    parser.add_argument("--stages", action="store_true")
    parser.add_argument("--workspace", action="store_true")
    parser.add_argument("--query", action="store_true")
    parser.add_argument("--expert", action="store_true")
    args = parser.parse_args()
    audit_matrix(args.path, args.prefix, args.tokens, args.baseline, args.attention, args.stages, args.workspace, args.query, args.expert)
