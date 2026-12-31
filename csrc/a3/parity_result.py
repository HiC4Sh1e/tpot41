"""Read complete bench_verify6 logs and reject missing/failed repetitions."""
import argparse
import ast
from pathlib import Path
from statistics import mean


def summarize(filename, repeats=3):
    lines = Path(filename).read_text(errors="replace").splitlines()
    variants = {}
    variant = ""
    for line in lines:
        if line.startswith("variant "):
            variant = line.split()[1]
        elif variant != "reference":
            variants.setdefault(variant, []).append(line)
    if len(variants)>1:
        variants.pop("", None)
        if set(variants) not in ({"base","sharded"}, {"base","packed","sharded"},
                                  {"wo","gate"},{"wo","gate","qkv"},{"wo","gate","project"},
                                  {"wo","gate","qkv","project"},{"wo","gate","down"},
                                  {"wo","gate","down","qkv"},{"wo","gate","down","project"},
                                  {"wo","gate","down","qkv","project"},
                                  {"wo","gate","project","bank","hc"},
                                  {"bank","hc","score"},{"bank","score"},
                                  {"hc","score","pv"},{"bank","score","pv"},
                                  {"hc","score","pv","out"},{"out","span"},{"span","shared"},{"shared","route"},{"route","layer"},{"route","layer","chain"},
                                  {"route","layer","chain","live"},
                                  {"route","layer","chain","live","kv"},
                                  {"dr8","early","paired"},{"joint","hc8"},{"dwo","dff"},{"dff","dr8"},{"append","ub2"},{"append","all8"},{"append","reuse"},{"append","wob","joint","dq","dwo"},{"append","wob","joint"},{"append","wob"},{"append","striped","qk8"},{"append","striped"},{"verify","append"},{"kv","norm"},{"kv","norm","all"},{"kv","norm","all","verify"}):
            raise ValueError(f"incomplete variants in {filename}")
    for name, data in variants.items():
        summarize_lines(filename, name, data, repeats)


def summarize_lines(filename, name, lines, repeats):
    cases = {}
    current = None
    for line in lines:
        if line.startswith("case "):
            _, r, prompt = line.split(maxsplit=2)
            current = int(r), ast.literal_eval(prompt)
            tpot = steps = tau = None
        elif line.startswith("decode ms/token "):
            tpot = float(line.split()[2])
        elif line.startswith("DSpark K=5 steps "):
            steps, tau = int(line.split()[3]), float(line.split()[7])
        elif line.startswith("verified "):
            _, r, count, prompt = line.split(maxsplit=3)
            if current != (int(r), ast.literal_eval(prompt)) or int(count) != 48:
                raise ValueError(line)
            data = cases.setdefault(current[1], {})
            if int(r) in data or not all((steps, tpot, tau)) or abs(steps*tau-47)>1.e-5:
                raise ValueError(line)
            data[int(r)] = (tpot, steps, tau, tpot*tau)
    if len(cases) != 3 or any(set(rows)!=set(range(repeats+1)) for rows in cases.values()):
        raise ValueError(f"incomplete benchmark: {filename}")
    overall=mean(row[0] for rows in cases.values() for i,row in rows.items() if i>0)
    print(Path(filename).stem, name, f"mean={overall:.3f}", "TPOT_ms steps tau ms_per_step")
    for name, rows in cases.items():
        cols = zip(*(rows[i] for i in range(1, repeats+1)))
        print(repr(name[:12]), *(f"{mean(col):.3f}" for col in cols))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("expected a positive number of timed repeats")
    for filename in args.files:
        summarize(filename, args.repeats)
