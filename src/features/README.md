# src/features — paper §IV-A, §IV-B

| Paper | Name | Code |
|---|---|---|
| x1 | Brightness = mean(I_g) | `brightness` |
| x2 | Contrast = std(I_g) | `contrast` |
| x3 | Sharpness = Var(Laplacian) | `sharpness` |
| x4 | Blur = 1/(x3+ε) | `blur_score` |
| x5 | Noise = std(I_g − G5×5 * I_g) | `noise_level` |
| x6 | SNR = x1/(x5+ε) | `snr` |
| x7 | Edge density, Canny 50/150 | `edge_density` |
| x8 | Mean Sobel magnitude, k=3 | `gradient` |
| x9 | Histogram entropy (256 bins) | `entropy` |
| x10 | Edge mass in 8-connected components ≥ 5 px | `coherence` |
| x11 | 10·log10(low/high spectrum), r = min(H,W)/6 | `fft_snr` |
| z1 | x7·x2·ln(1+x3)/(x4+ε) | `visual_clarity` |
| z2 | x5/(x8+ε) | `noise_dominance` |
| z3 | x7·x10 | `edge_quality` |
| z4 | \|x1−128\|/128 | `brightness_dev` |
| z5 | x2·x7·x10/(x5+ε) | `detection_score` |

ε = 1e-6. Features are computed at native resolution. Values are rounded as in the released CSV
(4 decimals; blur score 6).
