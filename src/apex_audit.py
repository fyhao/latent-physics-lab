"""Post hoc 0053 reflection and visibility audit. No model rerun or MP4 transcoding.
From the output folder use python apex_audit.py . .. new_audit
Arguments are the run directory, the original 0053 directory and an empty output path.
Needs pandas, numpy, opencv-python. All frame indices are zero-based.
"""
import sys
import hashlib
import json
import itertools
from pathlib import Path
import cv2
import numpy as np
import pandas as pd


def longest(seq):
    return max([len(list(items)) for yes, items in itertools.groupby(seq) if yes] or [0])


def audit(run, parent, out):
    assert out != run
    out.mkdir(exist_ok=False, parents=True)
    ref = parent / 'task_0018_episode_0001.mp4'
    assert hashlib.sha256(ref.read_bytes()).hexdigest() == '3952b6c20d9c1c45ec5b124041448983230e856d05fa9954502bdc11fdeb5d60'
    tracks = pd.read_csv(run / 'trajectories.csv')
    rec = cv2.VideoCapture(str(ref))
    real = {}
    for frame in range(98):
        ok, bgr = rec.read()
        assert ok
        if 95 <= frame <= 97:
            raw = cv2.resize(bgr, (960, 540), interpolation=cv2.INTER_AREA)[80:464,160:800,::-1].copy()
            real[frame] = cv2.resize(raw, (480, 288), interpolation=cv2.INTER_AREA)
    rec.release()
    yy, xx = np.mgrid[-18:19, -18:19]
    disk = xx**2 + yy**2 < 18**2

    def patch(rgb, x, y):
        # r=18 stays inside the apparent sphere and away from the upright.
        im = cv2.resize(rgb, (640, 384), interpolation=cv2.INTER_CUBIC)
        iy, ix = int(y) + yy[disk], int(x) + xx[disk]
        assert (np.abs(ix - (499 - .052 * iy)) >= 9).all()
        return cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)[iy,ix].astype(float)

    apex = tracks.query("ball=='outer' and 95<=frame<=97")
    origin = apex.query("tag=='real'").set_index('frame')
    assert origin.matched.all()
    vals, summaries = [], []
    for tag, part in tracks.groupby('tag', sort=False):
        group = tag.split('_')[0]
        video = None if tag == 'real' else np.load(run / (tag + '.npy'), allow_pickle=False)
        rows = []
        for r in apex[apex.tag == tag].itertuples():
            f = r.frame
            o = origin.loc[f]
            record = dict(tag=tag, group=group, frame=f, matched=r.matched, x=r.x, y=r.y,
                          dx_vs_label=r.x - r.ref_x, dy_vs_label=r.y - r.ref_y)
            if r.matched:
                a = patch(real[f], o.x, o.y)
                b = patch(real[f] if video is None else video[f-90], r.x, r.y)
                record.update(aligned_highlight_mae=np.abs(np.maximum(b-170,0) - np.maximum(a-170,0)).mean(),
                              bright_pct=100 * np.mean(b>170), q99=np.percentile(b,99),
                              bright_error_pp=100 * abs(np.mean(b>170)-np.mean(a>170)),
                              luma_mae=np.abs(b-a).mean())
            rows.append(record)
        vals.extend(rows)
        m = pd.DataFrame(rows).reindex(columns=['dx_vs_label','dy_vs_label','aligned_highlight_mae',
                                               'bright_pct','bright_error_pp','q99','luma_mae']).mean()
        pair = part.pivot(index='frame',columns='ball',values='matched').sort_index().all(axis=1)
        assert len(pair)==12
        summaries.append(dict(tag=tag, group=group, outer_matches=sum(r['matched'] for r in rows),
                              longest_pair_run=longest(pair), apex_pair_hits=int(pair.loc[95:97].sum()),
                              **m.to_dict()))
    per = pd.DataFrame(summaries)
    stats = per.groupby('group',sort=False).mean(numeric_only=True)
    stats['runs'] = per.groupby('group').size()
    stats['scored_runs'] = per.groupby('group').aligned_highlight_mae.count()
    for name, table in [('apex_frames',pd.DataFrame(vals)),('apex_per_run',per),('apex_summary',stats.reset_index())]:
        table.to_csv(out/(name+'.csv'), index=False, float_format='%.8g')
    print(stats.round(3).to_string())
    checks = {}
    for k, s in json.loads((run / 'video_checks.json').read_text()).items():
        f = run/(k+'.mp4')
        assert hashlib.sha256(f.read_bytes()).hexdigest() == s['sha256']
        cap = cv2.VideoCapture(str(f))
        assert cap.get(5)==s['fps']
        n = 0
        while True:
            ok, im = cap.read()
            if not ok:
                break
            n += 1
            assert im.shape[:2]==(s['height'],s['width'])
        cap.release()
        assert n==s['frames']
        checks[f.name] = dict(sha256_match=True, decoded_frames=n, fps=s['fps'])
    (out/'drive_readback.json').write_text(json.dumps(checks,indent=2))


if __name__ == '__main__':
    audit(*(Path(arg) for arg in sys.argv[1:]))
