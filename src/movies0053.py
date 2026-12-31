"""Silent, synchronized Physics-IQ 0053 comparisons.

In Colab use exec(open('movies0053.py').read()) with parent, run and videos set.
From a shell use python movies0053.py /path/to/source /path/to/run
where the latter directory contains the ten uncompressed <tag>.npy predictions.
"""
from pathlib import Path
from functools import lru_cache
import hashlib
import json
import shutil
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_SEEDS = (53, 54, 55)
_LABELS = ('Recording', 'No denoising', 'Small model', 'H3 DiT   0.28', 'H3 DiT   0.10')
_COLORS = ('#65DBC1', '#E8EEF7', '#FFC57F', '#85B8FF', '#CAB3FF')
_INK, _TEXT, _DIM = '#101722', '#F1F5FF', '#B5C4DA'
_CREDIT = 'Physics-IQ  /  Motamed et al.    •    Verified by Raedsch et al.    •    CC BY 4.0'
_ROI = (209, 148, 441, 264)  # x0, y0, x1, y1 on the 480 x 288 prediction grid


def _tags(seed):
    return ['real', 'off', f'on_{seed}', f'dit28_{seed}', f'dit10_{seed}']


def _footage(path):
    import cv2
    assert hashlib.sha256(path.read_bytes()).hexdigest() == '3952b6c20d9c1c45ec5b124041448983230e856d05fa9954502bdc11fdeb5d60'
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        assert cap.isOpened() and cap.get(cv2.CAP_PROP_FPS) == 30
        for idx in range(107):
            assert cap.grab(), idx
            if idx < 68:
                continue
            ok, bgr = cap.retrieve()
            assert ok
            # Preserve both INTER_AREA resizes and the crop used by rescore.py.
            rgb = cv2.resize(bgr, (960, 540), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
            frames.append(cv2.resize(rgb[80:464, 160:800], (480, 288), interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    return np.stack(frames)


@lru_cache(None)
def _font(size, bold=False):
    name = 'DejaVuSans' + ('-Bold' if bold else '') + '.ttf'
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        try:
            from matplotlib import get_data_path
            return ImageFont.truetype(str(Path(get_data_path()) / 'fonts' / 'ttf' / name), size)
        except (ImportError, OSError):
            return ImageFont.truetype('arialbd.ttf' if bold else 'arial.ttf', size)


def _text(d, x, y, s, size=20, color=_TEXT, bold=False, anchor='lm'):
    d.text((x, y), s, font=_font(size, bold), fill=color, anchor=anchor)


def _panel(seqs, frame, seed=53, both=False):
    keys = _tags(seed)[:5 if both else 4]
    w = 384 if both else 480
    h = 230 if both else 288
    zoom = w // 2
    gap = 12
    W = (w + gap) * len(keys) + gap
    y0, y1 = 122, 122 + h + 12
    H = y1 + zoom + 90
    canvas = Image.new('RGB', (W, H), _INK)
    d = ImageDraw.Draw(canvas)
    _text(d, 18, 31, 'PHYSICS-IQ   /   0053      Newton’s cradle', 28, bold=True)
    phase = 'Shared footage' if frame < 90 else f'Forecast   {frame - 89:02d} / 17'
    accent = _COLORS[0 if frame < 90 else 2]
    _text(d, W // 2, 31, f'Frame {frame:03d}     /     {phase}', 21, accent, True, 'mm')
    _text(d, W - 18, 31, f'5× slower     /     Seed {seed}', 21, _DIM, True, 'rm')
    for j, key in enumerate(keys):
        x = gap + j * (w + gap)
        d.rectangle((x, 65, x + w - 1, 68), fill=_COLORS[j])
        _text(d, x + 6, 94, _LABELS[j], 24, _COLORS[j], True)
        im = Image.fromarray(seqs[key][frame - 68])
        canvas.paste(im.resize((w, h), Image.Resampling.LANCZOS), (x, y0))
        canvas.paste(im.crop(_ROI).resize((w, zoom), Image.Resampling.BICUBIC), (x, y1))
    _text(d, 16, H - 62, 'Detail above    /    Right upright, chrome reflections and ball separation', 19, _DIM)
    _text(d, W - 16, H - 62, 'Input ends at f089    /    Evaluation f090–106', 19, _DIM, anchor='rm')
    _text(d, 16, H - 29, _CREDIT, 15, _DIM)
    left, right = W // 2, W - 16
    d.rectangle((left, H - 32, right, H - 27), fill='#33465D')
    d.rectangle((left, H - 32, left + round((right - left) * (frame - 67) / 39), H - 27), fill=accent)
    tick = left + round((right - left) * 22 / 39)
    d.line((tick, H - 37, tick, H - 22), fill=_TEXT, width=2)
    return np.asarray(canvas)


def _contact(seqs, seed):
    times = [89, 90, 91, 93, 95, 96, 98, 100, 102, 106]
    w, h, gap = 336, 168, 10
    W, H = 106 + 5 * (w + gap), 168 + len(times) * (h + gap)
    canvas = Image.new('RGB', (W, H), _INK)
    d = ImageDraw.Draw(canvas)
    _text(d, 18, 32, '0053    /    Right upright and ball detail', 28, bold=True)
    _text(d, W - 16, 32, f'Seed {seed}    /    Last input f089    /    Forecast from f090', 20, _DIM, anchor='rm')
    for j, key in enumerate(_tags(seed)):
        x = 106 + j * (w + gap)
        d.rectangle((x, 64, x + w - 1, 67), fill=_COLORS[j])
        _text(d, x + 3, 92, _LABELS[j], 22, _COLORS[j], True)
        for i, f in enumerate(times):
            y = 117 + i * (h + gap)
            if j == 0:
                _text(d, 18, y + h // 2, f'f{f:03d}', 22, _COLORS[0 if i == 0 else 1], True)
            im = Image.fromarray(seqs[key][f - 68])
            canvas.paste(im.crop(_ROI).resize((w, h), Image.Resampling.BICUBIC), (x, y))
    _text(d, 18, H - 28, _CREDIT, 16, _DIM)
    return canvas


def _write(path, images, fps, count):
    import cv2
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which('ffmpeg')
    it = iter(images)
    first = next(it)
    h, w = first.shape[:2]
    cmd = [exe, '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
           '-s', f'{w}x{h}', '-r', str(fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
           '-threads', '4', '-crf', '15', '-preset', 'veryfast', '-pix_fmt', 'yuv420p',
           '-movflags', '+faststart', str(path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        try:
            encoder.stdin.write(first.tobytes())
            for fr in it:
                assert fr.shape == first.shape and fr.dtype == np.uint8
                encoder.stdin.write(fr.tobytes())
        finally:
            encoder.stdin.close()
    assert encoder.returncode == 0, path
    probe = cv2.VideoCapture(str(path))
    try:
        assert probe.isOpened()
        rate = probe.get(cv2.CAP_PROP_FPS)
        n = 0
        while True:
            ok, decoded = probe.read()
            if not ok:
                break
            assert decoded.shape == first.shape
            n += 1
    finally:
        probe.release()
    assert n == count and abs(rate - fps) < .01, (path, n, rate)
    data = path.read_bytes()
    assert 0 < data.find(b'moov') < data.find(b'mdat')
    return dict(frames=n, fps=rate, width=w, height=h, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def make_movies(parent, run, videos):
    parent, run = Path(parent), Path(run)
    assert parent.resolve() != run.resolve(), 'Use a new run directory'
    run.mkdir(exist_ok=True, parents=True)
    recorded = _footage(parent / 'task_0018_episode_0001.mp4')
    seqs = {'real': recorded}
    for seed in _SEEDS:
        for tag in _tags(seed)[1:]:
            arr = videos[tag]
            assert arr.dtype == np.uint8 and arr.shape == (17, 288, 480, 3), tag
            seqs[tag] = np.concatenate((recorded[:22], arr))
    checked = {}
    def save(name, frames, fps, count):
        checked[name] = _write(run / (name + '.mp4'), frames, fps, count)
        (run / 'video_checks.json').write_text(json.dumps(checked, indent=2))
        print('Verified', name, count, 'frames at', fps, 'fps', flush=True)
    for seed in _SEEDS:
        _contact(seqs, seed).save(run / f'contact_{seed}.png')
    Image.fromarray(_panel(seqs, 96, 53, True)).save(run / 'frame_096.png')
    save('0053_main_comparison', (_panel(seqs, f) for f in range(68, 107)), 6, 39)
    save('0053_3seeds_2strengths', (_panel(seqs, f, s, True) for s in _SEEDS for f in range(68, 107)), 6, 117)
    for tag, arr in seqs.items():
        save(tag, arr, 30, 39)
    (run / 'video_sources.json').write_text(json.dumps(dict(
        source='Physics-IQ Verified 0053 center take 1. Motamed et al. and Raedsch et al.',
        licence='https://creativecommons.org/licenses/by/4.0/',
        transformations='Silent RGB crop and resize, annotated side-by-side comparison at 1/5 speed, model outputs after f089.',
        source_file='task_0018_episode_0001.mp4', shared_frames=[68, 89], test_frames=[90, 106],
        detail_roi_xyxy=_ROI, seeds=_SEEDS, main_seed=53, main_strength=.28, secondary_strength=.10
    ), indent=2))
    return checked


if all(k in globals() for k in ('parent', 'run', 'videos')):
    video_checks = make_movies(parent, run, videos)
elif __name__ == '__main__':
    import sys
    src_dir, dest_dir = map(Path, sys.argv[1:3])
    preds = {k: np.load(dest_dir / (k + '.npy')) for s in _SEEDS for k in _tags(s)[1:]}
    video_checks = make_movies(src_dir, dest_dir, preds)
