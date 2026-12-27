"""E029 data (CPU, run locally): cut the SSv2 validation videos of the reversible-pair classes into a small folder
to upload as a PRIVATE Kaggle dataset (SSv2 license: research use; do not make the dataset public).

    # A) straight from the official archive parts (streamed, nothing else is extracted to disk)
    python make_ssv2_subset.py --json <labels>/validation.json --parts "<dl>/20bn-something-something-v2-??" --out ssv2_e029
    # B) from an already extracted video folder
    python make_ssv2_subset.py --json <labels>/validation.json --video-dir <dl>/20bn-something-something-v2 --out ssv2_e029

Output (layout the E029 notebook cell expects: json under a sub-folder, .webm under its parent):
    <out>/labels/something-something-v2-validation.json   (full validation json, copied unchanged)
    <out>/videos/<id>.webm                                 (EVERY validation video of the 24 pair classes)
    <out>/subset_manifest.json                             (per-class counts, missing ids)
All validation videos of these classes are kept (not only 60), so the notebook's own sampling (sorted ids,
random.Random(0).shuffle, first SSV2_PER_CLASS decodable) picks the same videos as with the full dataset.
SSV2_PAIRS must stay identical to the list in build_notebook_e027_e029.py.
"""
import argparse
import glob
import io
import json
import os
import shutil
import sys
import tarfile

SSV2_PAIRS = ['Opening something|Closing something',
              'Folding something|Unfolding something',
              'Covering something with something|Uncovering something',
              'Putting something into something|Taking something out of something',
              'Moving something up|Moving something down',
              'Pushing something from left to right|Pushing something from right to left',
              'Pulling something from left to right|Pulling something from right to left',
              'Moving something closer to something|Moving something away from something',
              'Moving something and something closer to each other|Moving something and something away from each other',
              'Approaching something with your camera|Moving away from something with your camera',
              'Turning the camera left while filming something|Turning the camera right while filming something',
              'Turning the camera upwards while filming something|Turning the camera downwards while filming something']


def norm(template):
    """Same normalisation as the notebook: drop square brackets, strip, lower case."""
    return template.replace('[', '').replace(']', '').strip().lower()


class Concat(io.RawIOBase):
    """Read several files back to back as one stream (archive split with `split`, joined like `cat`)."""

    def __init__(self, paths):
        self.paths, self.i, self.f = list(paths), 0, None

    def readable(self):
        return True

    def readinto(self, b):
        while self.i < len(self.paths):
            if self.f is None:
                self.f = open(self.paths[self.i], 'rb')
            n = self.f.readinto(b)
            if n:
                return n
            self.f.close()
            self.f, self.i = None, self.i + 1
        return 0


def wanted_ids(entries):
    names = [n for p in SSV2_PAIRS for n in p.split('|')]
    key = {n.lower(): n for n in names}
    by = {n: [] for n in names}
    for e in entries:
        t = norm(e['template'])
        if t in key:
            by[key[t]].append(str(e['id']))
    return by


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', required=True, help='official SSv2 validation json (list of {id, label, template, ...})')
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--parts', help='glob of the archive parts, joined in sorted order (e.g. ".../20bn-something-something-v2-??")')
    src.add_argument('--video-dir', help='folder that already holds <id>.webm')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)

    entries = json.load(open(a.json, encoding='utf-8'))
    assert isinstance(entries, list) and entries and {'id', 'template'} <= set(entries[0]), \
        'expected the SSv2 validation json: a list of objects with "id" and "template"'
    by = wanted_ids(entries)
    empty = [n for n, v in by.items() if not v]
    if empty:
        sys.exit(f'classes with no validation entry (check names): {empty}')
    need = {v for ids in by.values() for v in ids}
    print(f'{len(entries)} validation entries, {len(need)} videos in {len(by)} pair classes')

    os.makedirs(os.path.join(a.out, 'labels'), exist_ok=True)
    vdir = os.path.join(a.out, 'videos')
    os.makedirs(vdir, exist_ok=True)
    shutil.copyfile(a.json, os.path.join(a.out, 'labels', 'something-something-v2-validation.json'))

    got = {os.path.splitext(f)[0] for f in os.listdir(vdir) if f.endswith('.webm')}
    if a.video_dir:
        for v in sorted(need - got):
            p = os.path.join(a.video_dir, f'{v}.webm')
            if os.path.exists(p):
                shutil.copyfile(p, os.path.join(vdir, f'{v}.webm'))
                got.add(v)
    else:
        parts = sorted(glob.glob(a.parts))
        if not parts:
            sys.exit(f'no file matches {a.parts}')
        print('streaming', len(parts), 'parts:', os.path.basename(parts[0]), '...', os.path.basename(parts[-1]))
        with tarfile.open(fileobj=io.BufferedReader(Concat(parts), 1 << 20), mode='r|*') as tf:
            for m in tf:
                stem, ext = os.path.splitext(os.path.basename(m.name))
                if m.isfile() and ext == '.webm' and stem in need and stem not in got:
                    with tf.extractfile(m) as fi, open(os.path.join(vdir, f'{stem}.webm'), 'wb') as fo:
                        shutil.copyfileobj(fi, fo)
                    got.add(stem)
                    if len(got) % 500 == 0:
                        print(len(got), '/', len(need))

    manifest = {'json': os.path.abspath(a.json), 'n_needed': len(need), 'n_written': len(need & got),
                'per_class': {n: {'n_val': len(v), 'n_written': len(set(v) & got)} for n, v in by.items()},
                'missing_ids': sorted(need - got, key=int)}
    json.dump(manifest, open(os.path.join(a.out, 'subset_manifest.json'), 'w'), indent=1)
    size = sum(os.path.getsize(os.path.join(vdir, f)) for f in os.listdir(vdir))
    print(f'written {len(need & got)}/{len(need)} videos, {size / 2**20:.0f} MiB -> {a.out}')
    if need - got:
        print('MISSING', len(need - got), 'videos: see subset_manifest.json')


if __name__ == '__main__':
    main()
