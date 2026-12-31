"""Same-input Physics-IQ 0053 audit. Call score0053(parent, run, videos) after freezing RGB."""
from pathlib import Path
import hashlib
import json

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from skimage.metrics import structural_similarity


def score0053(parent, run, videos):
    parent, run = Path(parent), Path(run)
    run.mkdir(parents=True, exist_ok=True)
    assert 'off' in videos and 'real' not in videos
    assert all(v.shape == (17,288,480,3) and v.dtype == np.uint8 for v in videos.values())
    file = parent / 'task_0018_episode_0001.mp4'
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    assert digest == '3952b6c20d9c1c45ec5b124041448983230e856d05fa9954502bdc11fdeb5d60'
    cap = cv2.VideoCapture(str(file))
    assert cap.get(5) == 30
    frames = []
    for i in range(107):
        ok, bgr = cap.read()
        assert ok
        frames.append(cv2.resize(bgr,(960,540),interpolation=cv2.INTER_AREA)[80:464,160:800,::-1].copy())
    cap.release()
    ref = np.stack([cv2.resize(f,(480,288),interpolation=cv2.INTER_AREA) for f in frames[90:107]])
    streams = {'real':ref, **videos}
    def gray(x):
        return cv2.cvtColor(x,cv2.COLOR_RGB2GRAY).astype('float32')
    def expand(seq):
        return np.stack([cv2.resize(f,(640,384),interpolation=cv2.INTER_CUBIC) for f in seq])
    real = expand(ref)
    # Frozen manual image-plane readings in the previous experiment. No model access.
    labels = np.array([[209,127,308,127],[276,118,376,117],[335,105,435,105],
              [382,92,483,90],[413,80,515,77],[430,75,531,72],[426,78,528,74],
              [405,84,507,82],[365,96,468,95],[313,110,415,109],[250,120,352,120],
              [182,127,283,127]],float).reshape(-1,2,2)*.5+[272,220]
    y,x = np.mgrid[:288,:480]
    flat = np.max(np.ptp(ref.astype('int16'),axis=0),axis=2)<=14
    def erode(mask):
        return cv2.erode(mask.astype('uint8'),np.ones((5,5),'uint8')).astype(bool)
    roi = (y>=156)&(y<245)&(x>=227)&(x<446)
    bg = erode(flat & ((y<140)|(x>438)|(x<45)))
    nearby = erode(flat & roi)
    assert bg.sum()>1000 and nearby.any()
    Y,X = np.mgrid[:384,:640]
    right = (X>440)&(X<586)&(Y>222)&(Y<313)
    pole = np.abs(X-(499-.052*Y))<9
    post = pole & (Y>=222)&(Y<=313)
    base = (X>=300)&(X<456)&(Y>=336)&(Y<384)
    templ = gray(frames[75])[260:307,289:336]
    templates = [cv2.blur(templ,(s,1)) for s in [1,11,21,29]]
    def detect(rgb):
        # Match the old suppression order, rounding, crop and bounds exactly.
        g = gray(rgb)[208:328,299:614]
        corr = np.max([cv2.matchTemplate(g,t,cv2.TM_CCOEFF_NORMED) for t in templates],axis=0)
        picks = []
        while corr.max()>.24:
            v,u = np.unravel_index(corr.argmax(),corr.shape)
            a,b = int(u+322),int(v+231)
            if a>=333 and 241<=b<=295:
                picks.append((a,b,round(float(corr[v,u]),3)))
            corr[:,max(u-36,0):u+37] = -1
        return sorted(picks)
    def centroid(f,b,thr):
        w = np.clip(np.abs(f.astype(float)-b).mean(2)-thr,0,65)*right
        area = w.sum()
        return np.array([(X*w).sum()/max(area,1),(Y*w).sum()/max(area,1),area])
    metrics, tracks, byframe, motion, counts, sites = [], [], [], [], [], []
    detected = {}
    for tag,seq in streams.items():
        group,_,seed = tag.partition('_')
        key = dict(tag=tag,group=group,seed=seed)
        large = expand(seq)
        detected[tag] = ds = [detect(f) for f in large]
        for thr in [.32,.38,.44]:
            ns = [sum(a>440 and c>=thr for a,b,c in det) for det in ds[4:9]]
            counts.append(dict(**key,threshold=thr,frames_94_98=ns,median=int(np.median(ns))))
        row = dict(**key,exit_count=counts[-2]['median'])
        errs = np.abs(seq.astype('float32')-ref)
        for i,d in enumerate(errs):
            e = np.abs(large[i].astype(float)-real[i])
            byframe.append(dict(**key,frame=i+90,full_mae=d.mean(),bg_mae=d[bg].mean(),
                local_bg_mae=d[nearby].mean(),right_mae=d[roi].mean(),post_mae=e[post].mean(),
                base_mae=e[base].mean(),full_ssim=structural_similarity(seq[i],ref[i],data_range=255,channel_axis=2)))
        row.update(pd.DataFrame(byframe[-17:]).mean(numeric_only=True).drop('frame').to_dict())
        fp = 0
        for i,pair in enumerate(labels,1):
            cand = np.array([(a,b,c) for a,b,c in ds[i] if c>=.38],float).reshape(-1,3)
            dist = cdist(pair,cand[:,:2])
            aa,bb = linear_sum_assignment(dist)
            assign = {a:b for a,b in zip(aa,bb) if dist[a,b]<=24.25}
            fp += len(cand)-len(assign)
            refgray, predgray = gray(real[i]), gray(large[i])
            for k,(gx,gy) in enumerate(pair):
                px,py,ncc = cand[assign[k]] if k in assign else (np.nan,)*3
                disk = ((X-gx)**2+(Y-gy)**2<22**2)&~pole
                p,r = predgray[disk],refgray[disk]
                over = abs(gx-(499-.052*gy)) < 24.25+9
                tracks.append(dict(**key,frame=i+90,ball=['inner','outer'][k],ref_x=gx,ref_y=gy,
                    behind_post=over,matched=k in assign,x=px,y=py,ncc=ncc,error=np.hypot(gx-px,gy-py),
                    visible_pixels=len(p),ball_luma_mae=np.abs(p-r).mean(),
                    highlight_mae=np.abs(np.maximum(p-170,0)-np.maximum(r-170,0)).mean(),
                    p95_error=abs(np.percentile(p,95)-np.percentile(r,95)),
                    bright_area_error=abs((p>170).mean()-(r>170).mean())))
            for site,u in enumerate([312,361,409],3):
                s = np.s_[267:300,u-16:u+17]
                ratio = predgray[s].std()/max(gray(large[0])[s].std(),1.)
                sites.append(dict(**key,frame=i+90,site=site,contrast_ratio=ratio))
            for thr in [12,24,36]:
                xx,yy,m = centroid(large[i],large[0].astype(float),thr)
                rx,ry,rm = centroid(real[i],real[0].astype(float),thr)
                motion.append(dict(**key,frame=i+90,threshold=thr,x=xx,y=yy,mass=m,ref_x=rx,ref_y=ry,
                                   ref_mass=rm,error=np.hypot(xx-rx,yy-ry),signal_ratio=m/max(rm,1)))
        loc = pd.DataFrame(tracks[-24:])
        pairhit = loc.groupby('frame').matched.all().to_numpy()
        pairbehind = loc.groupby('frame').behind_post.any().to_numpy()
        row.update(matched=int(loc.matched.sum()),unmatched_detections=fp,ade=loc.error.mean(),
                   ade_miss_penalty=loc.error.fillna(48.5).mean(),pair_frames=int(pairhit.sum()),
                   pair_frames_behind=int((pairhit & pairbehind).sum()),pair_frames_clear=int((pairhit & ~pairbehind).sum()),
                   pair_adjacent=int((pairhit[1:] & pairhit[:-1]).sum()))
        for field in ['highlight_mae','ball_luma_mae','p95_error','bright_area_error']:
            row[field] = loc[field].mean()
        for part,subset in [('occluded',loc[loc.behind_post]),('clear',loc[~loc.behind_post])]:
            row[part+'_hits'] = int(subset.matched.sum())
            row[part+'_total'] = len(subset)
            row[part+'_coverage'] = subset.matched.mean()
            row[part+'_penalty_px'] = subset.error.fillna(48.5).mean()
        apex = pd.DataFrame(sites[-36:]).query('94<=frame<=98').groupby('site').contrast_ratio.median()
        for thr in [.35,.50,.65]:
            row['vacated_%02d'%round(thr*100)] = int((apex<thr).sum())
        mov = pd.DataFrame(motion[-36:]).query('93<=frame<=100')
        for thr in [12,24,36]:
            row['motion_px_%d'%thr] = mov[mov.threshold==thr].error.mean()
        row['motion_px'] = row['motion_px_24']
        row['signal_ratio'] = mov[mov.threshold==24].signal_ratio.mean()
        metrics.append(row)
    # Compute a common-observation diagnostic separately from the full miss-penalized score.
    trackdf = pd.DataFrame(tracks)
    common = trackdf.pivot(index=['frame','ball'],columns='tag',values='error').dropna()
    table = pd.DataFrame(metrics)
    table['common_ade'] = table.tag.map(common.mean())
    table['n_common'] = len(common)
    groups = table.groupby('group',sort=False).mean(numeric_only=True)
    groups['runs'] = table.groupby('group').size()
    ranges = table.groupby('group',sort=False)[list(table.select_dtypes('number'))].agg(['min','max'])
    ranges.columns = ['_'.join(c) for c in ranges.columns]
    for name,part in [('per_run',table),('summary',groups.reset_index()),('ranges',ranges.reset_index()),
                      ('trajectories',trackdf),('frame_metrics',byframe),('motion_centroid',motion),
                      ('count_sensitivity',counts),('stationary_sites',sites)]:
        pd.DataFrame(part).to_csv(run/(name+'.csv'),index=False,float_format='%.8g')
    (run/'detections.json').write_text(json.dumps(detected,indent=2))
    (run/'score_notes.md').write_text(f"""# Physics-IQ Verified 0053 · center take 1

One recorded impact, 30 fps. SHA-256 `{digest}`. Conditioning ends at frame 89.
Frames 90–106 supply the 480 × 288 RGB reference, from a 640 × 384 crop after resizing to 960 × 540.
All pixel errors use the 0–255 scale. The frozen static masks contain {bg.sum()} remote and {nearby.sum()} local pixels.
Group means and ranges describe seed variability on this one clip. They do not estimate generalization.

* Motion uses the original right-side change centroid relative to each stream's own frame 90. The primary score is mean Euclidean distance over 93–100 at threshold 24, in 640 × 384 pixels. Sensitivity columns use 12 and 36. This is an aggregate motion proxy.
* Manual approximate inner and outer centers from 91–102 are positional references. Correlation peaks at 0.38 are assigned per frame by minimum total distance with a 24.25 px acceptance radius. Misses cost 48.5 px in the penalized score. Real-frame matches and false candidates show detector limitations. Paired frames and adjacent pairs count simultaneous visibility of two distinct slots, without tracking true identity through collisions.
* Occlusion means the reference disk overlaps the right post at x = 499 − 0.052 y, half-width 9 px. Both the labels and post geometry are approximate. Post MAE covers y = 222–313. Base MAE samples x = 300–455, y = 336–383. These fixed regions include static content.
* The specular measure is mean absolute error of excess grayscale brightness above 170 in reference-centered 22 px disks excluding the foreground post. All disks count even on detector misses. The measure combines alignment and appearance. The 95th percentile and bright-area fraction errors complement it.
* Exit count is a correlation-peak proxy beyond x = 440. Vacated positions count original stationary sites with median contrast ratio below 0.50 over 94–98. Count sensitivity and alternate cutoffs show ambiguity. Neither measure proves how many physical balls moved.
""",encoding='utf-8')
    print(groups[['runs','motion_px','right_mae','bg_mae','highlight_mae','base_mae','post_mae',
                  'matched','occluded_hits','occluded_total','clear_hits','clear_total','pair_frames',
                  'pair_adjacent','vacated_50','ade_miss_penalty']].T.round(4).to_string())
    return table,groups


if __name__ == '__main__' and all(k in globals() for k in ('parent','run','videos')):
    metrics,groups = score0053(parent,run,videos)
