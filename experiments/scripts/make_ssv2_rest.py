"""E035 data (CPU): write the SSv2 validation videos of the 150 classes that are NOT in make_ssv2_subset.SSV2_PAIRS.

    python make_ssv2_rest.py --json data/ssv2_labels/labels/validation.json --parts "<dir>/20bn-something-something-v2-??" --out data/ssv2_e035

Streams the archive; one part alone (-00) is enough: the stream then ends early and the videos found so far are kept
(a random subset only if the archive order is unrelated to the class: the manifest reports counts per class). Resumable.
"""
import argparse
import glob
import io
import json
import os
import shutil
import sys
import tarfile
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_ssv2_subset import SSV2_PAIRS, Concat, norm  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    for q in ('--json', '--parts', '--out'):
        ap.add_argument(q, required=True)
    ap.add_argument('--also', help='list "<id>.webm <label>" of extra videos to write (the 1440 videos of E033, for gate X0)')
    ap.add_argument('--min-free-gb', type=float, default=2.0)
    a = ap.parse_args(argv)
    seen = {norm(n) for p in SSV2_PAIRS for n in p.split('|')}
    need = {str(e['id']): norm(e['template']) for e in json.load(open(a.json, encoding='utf-8')) if norm(e['template']) not in seen}
    n_cls = len(set(need.values()))
    print(len(need), 'videos in', n_cls, 'classes')
    extra = {ln.split()[0][:-5] for ln in open(a.also) if ln.strip()} if a.also else set()
    assert not extra & set(need)
    vdir = os.path.join(a.out, 'videos')
    os.makedirs(vdir, exist_ok=True)
    got = {f[:-5] for f in os.listdir(vdir) if f.endswith('.webm')}
    parts = sorted(glob.glob(a.parts))
    assert parts, f'no file matches {a.parts}'
    end = 'complete'
    try:
        with tarfile.open(fileobj=io.BufferedReader(Concat(parts), 1 << 20), mode='r|*') as tf:
            for m in tf:
                stem, ext = os.path.splitext(os.path.basename(m.name))
                if m.isfile() and ext == '.webm' and (stem in need or stem in extra) and stem not in got:
                    assert shutil.disk_usage(a.out).free > a.min_free_gb * 2 ** 30, 'disk almost full'
                    data = tf.extractfile(m).read()
                    if len(data) != m.size:
                        raise EOFError('truncated member')
                    tmp = os.path.join(vdir, stem + '.part')
                    with open(tmp, 'wb') as f:
                        f.write(data)
                    os.replace(tmp, os.path.join(vdir, stem + '.webm'))
                    got.add(stem)
                    if len(got) % 1000 == 0:
                        print(len(got), '/', len(need) + len(extra), flush=True)
    except (EOFError, tarfile.ReadError, zlib.error) as e:
        end = f'stopped early: {type(e).__name__}: {e}'
    per = {c: [sum(v == c for v in need.values()), sum(need.get(i) == c for i in got)] for c in sorted(set(need.values()))}
    json.dump({'n_needed': len(need), 'n_written': len(got & set(need)), 'n_extra': len(extra), 'n_extra_written': len(got & extra), 'archive_end': end, 'parts': [os.path.basename(p) for p in parts],
               'per_class_[val, written]': per}, open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
    print(end, '| written', len(got & set(need)), '+ extra', len(got & extra), '/', len(extra), '| classes with >= 1 video', sum(v[1] > 0 for v in per.values()), '| smallest class', min(v[1] for v in per.values()))


if __name__ == '__main__':
    main()
