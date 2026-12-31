from pathlib import Path
import tempfile,hashlib
import numpy as np
import pandas as pd
from score0053 import score0053

root=Path(__file__).resolve().parents[1]
for line in (root/'SHA256SUMS').read_text().splitlines():
    digest,name=line.split('  ',1)
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
data=root/'results'
tags=pd.read_csv(data/'per_run.csv').tag
videos={k:np.load(data/(k+'.npy'),allow_pickle=False) for k in tags if k!='real'}
with tempfile.TemporaryDirectory() as tmp:
    score0053(root/'inputs',Path(tmp),videos)
    for name in ['summary.csv','per_run.csv','trajectories.csv','count_sensitivity.csv','motion_centroid.csv']:
        pd.testing.assert_frame_equal(pd.read_csv(data/name),pd.read_csv(Path(tmp)/name),rtol=1e-5,atol=1e-4)
print('Checksums and five score tables passed.')
