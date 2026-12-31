# Latent Physics Lab

[Watch the experiment](https://fyhao.github.io/latent-physics-lab/) · [Open in Colab](https://colab.research.google.com/github/fyhao/latent-physics-lab/blob/v0.1.0/notebooks/cradle.ipynb) · [Download v0.1.0](https://github.com/fyhao/latent-physics-lab/releases/tag/v0.1.0)

## Can local denoising preserve two moving balls?

We tested one Newton’s cradle impact with a fixed latent motion guide inspired by [Latent Space Programming](https://latent-space-programming.github.io/). MiniMax-H3 improved the average motion centroid by 0.17 pixels at the stronger setting. It also made individual balls harder to locate. At frame 96 the outside ball still falls about 11 pixels short of the annotated position.

![Frame 96. Recording, guide, small model and two H3 settings](docs/frame_096.png)

| Method | Motion error px ↓ | Per-ball error including misses px ↓ | Both detected /12 | Occluded hits /11 | Background MAE ↓ |
|---|---:|---:|---:|---:|---:|
| Fixed guide | 8.50 | 13.37 | 10 | 9 | 2.74 |
| Small denoiser | 12.51 | 23.26 | 6.33 | 5.33 | 2.73 |
| H3 0.28 | 8.34 | 15.82 | 8 | 7.33 | 3.26 |
| H3 0.10 | 8.49 | 13.76 | 9.33 | 8.67 | 2.88 |

The guide already encodes the outgoing paths. This independent case study tests refinement. It cannot establish spontaneous physics prediction, energy conservation or identity through occlusion. The detector finds both balls in only 8 of 12 recorded frames. One scene and three seeds give no estimate of generalization. [Scoring protocol](results/score_notes.md) · [Individual runs](results/per_run.csv) · [Threshold sensitivity](results/count_sensitivity.csv)

## Reproduce

For CPU verification, download and extract the tagged source archive. In a clean Python environment run

    python -m pip install -r requirements.txt
    python src/check.py

This checks file integrity and rescores the ten uncompressed RGB outputs against the recording. The two presentation files live in docs. For optional aligned highlight analysis, copy docs/0053_3seeds_2strengths.mp4 into results and run `python src/apex_audit.py results inputs rerun-apex`. The outer ball comparison uses detected centers at frames 95–97. Small-model seed 55 missed all three and is excluded from aligned averages.

For GPU inference use the public notebook above. It starts from the supplied guide, mask and small checkpoint. The recorded Colab run used an L4 with 22.03 GiB VRAM and 52.96 GiB host RAM, PyTorch 2.14.1+cu130 and diffusers 0.44.0. Budget roughly 122 GiB of model downloads. The public packaging has been syntax-checked. It has not had a second end-to-end GPU run.

All 50 official transformer blocks ran. Eleven stayed on GPU and 39 were offloaded. Selected matrices in blocks 32–49 used INT8 storage with BF16 restoration. Peak PyTorch allocation was 17.79 GiB through sampling. We used a custom eight-step Euler loop, zero audio conditioning and a shared H3 decoder. The noise-to-signal ratios were 0.28 and 0.10. Frames 68–89 are shared context, 90–106 are evaluated at 30 fps with H3 internal 24 fps coordinates. See [dispatch counts](results/dispatch.json) and [weight placement](results/weights.json).

## Attribution

Source video from [Physics-IQ](https://github.com/google-deepmind/physics-IQ-benchmark) by Motamed et al., via [Physics-IQ Verified](https://huggingface.co/datasets/Anates-Labs-Research/Physics-IQ-Verified) by Raedsch et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Case 0053, center camera, take 1. The original silent clip is included. Comparisons crop, resize, slow down and annotate footage with generated predictions. Model components remain subject to the [MiniMax-H3 terms](https://huggingface.co/MiniMaxAI/MiniMax-H3). No separate code license has been granted.
