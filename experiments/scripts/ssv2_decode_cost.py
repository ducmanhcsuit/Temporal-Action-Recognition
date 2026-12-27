"""E033 (post-hoc): CPU time to decode + resize only the frames a fixed subset needs, vs all 16 frames that px needs.
python ssv2_decode_cost.py <videos dir> <E031/table.npz> <out.json>   (run alone)
200 random test videos, decord num_threads=1, one process, files pre-read into the OS cache, configs interleaved, 3 repeats;
per video the median over repeats, then mean over videos. Resize = order_probe rule (PIL bilinear, short side 224 + crop)."""
import json
import os
import sys
import time

import decord
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import order_probe as op  # noqa: E402

SETS = {'fixed_K2': (3, 5), 'fixed_K3': (2, 4, 6), 'fixed_K4': (0, 2, 4, 6), 'all_16f': tuple(range(8))}
VID, r, out = sys.argv[1], np.load(sys.argv[2]), sys.argv[3]
vids = np.random.default_rng(0).choice(r['video'][r['is_test']], 200, replace=False)
dec, rs = ({c: np.zeros((3, 200)) for c in SETS} for _ in range(2))
for j, v in enumerate(vids):
    path = os.path.join(VID, v)
    open(path, 'rb').read()
    for q in range(3):
        for c, s in SETS.items():
            t0 = time.perf_counter()
            vr = decord.VideoReader(path, num_threads=1)
            ix = op.segment_centres(len(vr), 16)
            fr = vr.get_batch([int(ix[2 * a + b]) for a in s for b in (0, 1)]).asnumpy()
            t1 = time.perf_counter()
            for f in fr:
                op.preprocess_frame(f)
            dec[c][q, j], rs[c][q, j] = t1 - t0, time.perf_counter() - t1
res = {c: {'decode_ms': round(1000 * float(np.median(dec[c], 0).mean()), 2), 'resize_ms': round(1000 * float(np.median(rs[c], 0).mean()), 2)} for c in SETS}
res['protocol'] = __doc__
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps(res, indent=1))
