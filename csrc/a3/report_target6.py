"""Export measured K=5 decode trials only after checking all greedy IDs."""
import csv
import statistics
import sys
from pathlib import Path
from compare_target6 import outputs


def trials(path, ref):
    generated = {}
    for prompt, r, ids in outputs(path):
        assert (prompt, r) not in generated and -1 <= r <= 3
        assert ids == ref[prompt], (path, prompt, r)
        generated[prompt, r] = ids
    assert len(generated) == 15
    seen = set()
    with open(path) as f:
        for line in f:
            if line.startswith('case '):
                _, rep, prompt = line.strip().split(' ', 2)
                rep = int(rep)
                tpot = steps = accepted = None
            elif line.startswith('decode ms/token '):
                tpot = float(line.split()[2])
            elif line.startswith('DSpark K=5 '):
                fields = line.split()
                steps, accepted = int(fields[3]), int(fields[5])
            elif line.startswith('verified ') and rep > 0:
                assert tpot and steps and steps + accepted == 47
                assert line.split()[1:3] == [str(rep), '48']
                assert 1 <= rep <= 3 and (prompt, rep) not in seen
                assert generated[prompt, rep] == ref[prompt]
                seen.add((prompt, rep))
                yield (Path(path).stem, prompt, rep, tpot, steps, accepted, 47 / steps)
    assert len(seen) == 9


def main(paths):
    ref = {p: ids for p, r, ids in outputs(paths[0]) if r == -1}
    assert len(ref) == 3
    results = [list(trials(path, ref)) for path in paths]
    writer = csv.writer(sys.stdout)
    writer.writerow(['run','prompt','repeat','ms_per_token','steps','accepted','tokens_per_step'])
    for rows in results:
        writer.writerows(rows)
        print(rows[0][0], round(statistics.mean(r[3] for r in rows), 3), file=sys.stderr)


if __name__ == '__main__':
    main(sys.argv[1:])
