# Physics-IQ Verified 0053 · center take 1

One recorded impact, 30 fps. SHA-256 `3952b6c20d9c1c45ec5b124041448983230e856d05fa9954502bdc11fdeb5d60`. Conditioning ends at frame 89.
Frames 90–106 supply the 480 × 288 RGB reference, from a 640 × 384 crop after resizing to 960 × 540.
All pixel errors use the 0–255 scale. The frozen static masks contain 63169 remote and 8918 local pixels.
Group means and ranges describe seed variability on this one clip. They do not estimate generalization.

* Motion uses the original right-side change centroid relative to each stream's own frame 90. The primary score is mean Euclidean distance over 93–100 at threshold 24, in 640 × 384 pixels. Sensitivity columns use 12 and 36. This is an aggregate motion proxy.
* Manual approximate inner and outer centers from 91–102 are positional references. Correlation peaks at 0.38 are assigned per frame by minimum total distance with a 24.25 px acceptance radius. Misses cost 48.5 px in the penalized score. Real-frame matches and false candidates show detector limitations. Paired frames and adjacent pairs count simultaneous visibility of two distinct slots, without tracking true identity through collisions.
* Occlusion means the reference disk overlaps the right post at x = 499 − 0.052 y, half-width 9 px. Both the labels and post geometry are approximate. Post MAE covers y = 222–313. Base MAE samples x = 300–455, y = 336–383. These fixed regions include static content.
* The specular measure is mean absolute error of excess grayscale brightness above 170 in reference-centered 22 px disks excluding the foreground post. All disks count even on detector misses. The measure combines alignment and appearance. The 95th percentile and bright-area fraction errors complement it.
* Exit count is a correlation-peak proxy beyond x = 440. Vacated positions count original stationary sites with median contrast ratio below 0.50 over 94–98. Count sensitivity and alternate cutoffs show ambiguity. Neither measure proves how many physical balls moved.
