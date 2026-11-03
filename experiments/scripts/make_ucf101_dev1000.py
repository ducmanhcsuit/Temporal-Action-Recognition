"""Build the UCF101 dev set (1,000 videos from official trainlist01, class-stratified, seed 0).

Output format matches TC-CLIP's datasets_splits/ucf_splits/val1.txt: `<basename.avi> <class_id>`,
class_id 0-indexed = classInd.txt id - 1 (checked against val1.txt on every run).

Usage:
    python make_ucf101_dev1000.py --splits-dir ucfTrainTestlist --val1 tc-clip/datasets_splits/ucf_splits/val1.txt \
        --out experiments/configs/ucf101_dev1000.txt
    python make_ucf101_dev1000.py --selftest
"""
import argparse
import os
import random
import tempfile
from collections import defaultdict

N_DEV, SEED = 1000, 0


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]


def build(splits_dir, val1_path, n=N_DEV, seed=SEED):
    class_ind = {name: int(i) - 1 for i, name in (l.split() for l in read_lines(os.path.join(splits_dir, "classInd.txt")))}

    # Mapping check: TC-CLIP val1 labels must equal classInd-1 of the testlist01 folder.
    val1 = dict(l.split() for l in read_lines(val1_path))
    test1 = {os.path.basename(l): class_ind[l.split("/")[0]] for l in read_lines(os.path.join(splits_dir, "testlist01.txt"))}
    assert set(val1) == set(test1), "val1.txt and testlist01.txt list different videos"
    bad = [v for v in test1 if int(val1[v]) != test1[v]]
    assert not bad, f"class_id mapping differs from classInd-1 for {len(bad)} videos, e.g. {bad[:3]}"

    by_class = defaultdict(list)
    for l in read_lines(os.path.join(splits_dir, "trainlist01.txt")):
        rel = l.split()[0]
        by_class[class_ind[rel.split("/")[0]]].append(os.path.basename(rel))

    rng = random.Random(seed)
    classes = sorted(by_class)
    base, extra = divmod(n, len(classes))  # 1000 / 101 -> 9 each + 91 classes get one more
    plus_one = set(rng.sample(classes, extra))
    out = []
    for c in classes:
        k = base + (c in plus_one)
        out += [(v, c) for v in rng.sample(sorted(by_class[c]), k)]

    assert len(out) == n and len({v for v, _ in out}) == n
    assert {c for _, c in out} == set(classes)
    assert not {v for v, _ in out} & set(test1), "dev set overlaps testlist01"
    return out


def write(rows, path):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"{v} {c}\n" for v, c in rows)


def selftest():
    """Fake 101-class split tree: counts, per-class 9-10, no test overlap, deterministic."""
    with tempfile.TemporaryDirectory() as d:
        names = [f"Cls{i:03d}" for i in range(101)]
        with open(os.path.join(d, "classInd.txt"), "w") as f:
            f.writelines(f"{i + 1} {n}\r\n" for i, n in enumerate(names))  # CRLF like the official files
        with open(os.path.join(d, "trainlist01.txt"), "w") as f:
            f.writelines(f"{n}/v_{n}_g{g:02d}_c01.avi {i + 1}\r\n" for i, n in enumerate(names) for g in range(8, 26))
        with open(os.path.join(d, "testlist01.txt"), "w") as f:
            f.writelines(f"{n}/v_{n}_g{g:02d}_c01.avi\r\n" for n in names for g in range(1, 8))
        with open(os.path.join(d, "val1.txt"), "w") as f:
            f.writelines(f"v_{n}_g{g:02d}_c01.avi {i}\n" for i, n in enumerate(names) for g in range(1, 8))
        a = build(d, os.path.join(d, "val1.txt"))
        assert a == build(d, os.path.join(d, "val1.txt")), "not deterministic"
        assert a != build(d, os.path.join(d, "val1.txt"), seed=1)
        counts = defaultdict(int)
        for _, c in a:
            counts[c] += 1
        assert len(counts) == 101 and set(counts.values()) == {9, 10}
    print("selftest OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--splits-dir")
    p.add_argument("--val1")
    p.add_argument("--out")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.selftest:
        selftest()
    else:
        rows = build(a.splits_dir, a.val1)
        write(rows, a.out)
        print(f"wrote {len(rows)} lines, {len({c for _, c in rows})} classes -> {a.out}")
