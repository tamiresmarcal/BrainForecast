# Brain-state series diagnostic

Earlier dFC states (v3/v4) and Project 1 states (v5/v6). No model is fitted.

## Earlier dFC states `ThresholdCluster_pca3_8` (per interval, mean step 149 s)

### Time grid

| index | steps (value: count) | rows per session (min / median / max) | duplicated (uid, time) | sessions |
|---|---|---|---|---|
| grid | 100: 1823; 200: 1776 | 35 / 44 / 58 | 0 | 85 |

### Occupancy

| index | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 |
|---|---|---|---|---|---|---|---|---|
| overall share | 0.129 | 0.137 | 0.108 | 0.126 | 0.123 | 0.112 | 0.140 | 0.126 |

| index | share of most-occupied state per viewer (mean) | (min / max) | states covering 80 % of a viewer's time (mean) | states never visited per viewer (mean) |
|---|---|---|---|---|
| viewers | 0.553 | 0.25 / 1.00 | 2.612 | 3.141 |

### Dwell times (one row = 149.347 s)

| index | runs | mean (rows) | p10 | median | p90 | share of 1-row runs | mean (s) |
|---|---|---|---|---|---|---|---|
| all states | 1481 | 2.488 | 1.000 | 2.000 | 5.000 | 0.452 | 371.502 |

| index | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 |
|---|---|---|---|---|---|---|---|---|
| count | 186.0 | 202.0 | 184.0 | 188.0 | 172.0 | 161.0 | 204.0 | 184.0 |
| mean | 2.6 | 2.5 | 2.2 | 2.5 | 2.6 | 2.6 | 2.5 | 2.5 |
| median | 2.0 | 2.0 | 2.0 | 2.0 | 2.0 | 2.0 | 2.0 | 2.0 |
| max | 43.0 | 16.0 | 18.0 | 17.0 | 35.0 | 24.0 | 22.0 | 26.0 |

### Persistence: s(t + k) vs s(t)

`agreement` = P(s(t+k) = s(t)); `copy_f1` = macro-F1 of forecasting s(t); `chance_f1` = within-viewer chance (same occupancy, no timing), as in the forecasts.

| lag | seconds | agreement | copy_f1 | chance_f1 | n |
|---|---|---|---|---|---|
| 1 | 149.347 | 0.612 | 0.611 | 0.434 | 3599 |
| 2 | 298.694 | 0.461 | 0.460 | 0.435 | 3514 |
| 3 | 448.041 | 0.454 | 0.453 | 0.436 | 3429 |
| 4 | 597.388 | 0.449 | 0.447 | 0.436 | 3344 |
| 5 | 746.735 | 0.448 | 0.447 | 0.437 | 3259 |
| 6 | 896.082 | 0.442 | 0.441 | 0.437 | 3174 |
| 7 | 1045.429 | 0.427 | 0.427 | 0.438 | 3089 |
| 8 | 1194.776 | 0.427 | 0.426 | 0.438 | 3004 |
| 9 | 1344.123 | 0.433 | 0.433 | 0.436 | 2919 |
| 10 | 1493.470 | 0.423 | 0.423 | 0.434 | 2834 |
| 11 | 1642.817 | 0.425 | 0.423 | 0.433 | 2749 |
| 12 | 1792.164 | 0.426 | 0.425 | 0.432 | 2664 |
| 13 | 1941.512 | 0.418 | 0.417 | 0.430 | 2579 |
| 14 | 2090.859 | 0.396 | 0.395 | 0.425 | 2494 |
| 15 | 2240.206 | 0.405 | 0.404 | 0.421 | 2409 |
| 16 | 2389.553 | 0.409 | 0.408 | 0.418 | 2324 |
| 17 | 2538.900 | 0.408 | 0.407 | 0.414 | 2239 |
| 18 | 2688.247 | 0.409 | 0.408 | 0.411 | 2154 |

### Agreement P(s(t+k) = s(t)) per film

| index | 149.347 s | 448.041 s | 896.082 s | 1792.16 s |
|---|---|---|---|---|
| 12yearsaslave | 0.582 | 0.404 | 0.356 | 0.325 |
| 500daysofsummer | 0.584 | 0.417 | 0.381 | 0.393 |
| backtothefuture | 0.667 | 0.537 | 0.563 | 0.495 |
| citizenfour | 0.593 | 0.451 | 0.437 | 0.443 |
| littlemisssunshine | 0.613 | 0.429 | 0.464 | 0.410 |
| pulpfiction | 0.670 | 0.578 | 0.554 | 0.561 |
| split | 0.504 | 0.276 | 0.272 | 0.240 |
| theprestige | 0.705 | 0.554 | 0.516 | 0.459 |
| theshawshankredemption | 0.622 | 0.440 | 0.475 | 0.435 |
| theusualsuspects | 0.658 | 0.509 | 0.500 | 0.512 |

## Project 1 states `ThresholdCluster_umap3_8` (per TR, 1 s)

### Time grid

| index | steps (value: count) | rows per session (min / median / max) | duplicated (uid, time) | sessions |
|---|---|---|---|---|
| grid | 1: 578034 | 5470 / 6739 / 8882 | 0 | 86 |

### Occupancy

| index | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 |
|---|---|---|---|---|---|---|---|---|
| overall share | 0.096 | 0.051 | 0.284 | 0.068 | 0.066 | 0.286 | 0.054 | 0.096 |

| index | share of most-occupied state per viewer (mean) | (min / max) | states covering 80 % of a viewer's time (mean) | states never visited per viewer (mean) |
|---|---|---|---|---|
| viewers | 0.291 | 0.23 / 0.35 | 4.953 | 0.000 |

### Dwell times (one row = 1 s)

| index | runs | mean (rows) | p10 | median | p90 | share of 1-row runs | mean (s) |
|---|---|---|---|---|---|---|---|
| all states | 141487 | 4.086 | 1.000 | 3.000 | 9.000 | 0.282 | 4.086 |

| index | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 |
|---|---|---|---|---|---|---|---|---|
| count | 19099.0 | 12652.0 | 24396.0 | 14377.0 | 15757.0 | 24520.0 | 13248.0 | 17438.0 |
| mean | 2.9 | 2.3 | 6.7 | 2.7 | 2.4 | 6.7 | 2.3 | 3.2 |
| median | 2.0 | 2.0 | 6.0 | 2.0 | 2.0 | 6.0 | 2.0 | 2.0 |
| max | 23.0 | 19.0 | 39.0 | 21.0 | 21.0 | 37.0 | 17.0 | 21.0 |

### Persistence: s(t + k) vs s(t)

`agreement` = P(s(t+k) = s(t)); `copy_f1` = macro-F1 of forecasting s(t); `chance_f1` = within-viewer chance (same occupancy, no timing), as in the forecasts.

| lag | seconds | agreement | copy_f1 | chance_f1 | n |
|---|---|---|---|---|---|
| 1 | 1.000 | 0.755 | 0.676 | 0.127 | 578034 |
| 2 | 2.000 | 0.589 | 0.478 | 0.127 | 577948 |
| 3 | 3.000 | 0.465 | 0.348 | 0.127 | 577862 |
| 5 | 5.000 | 0.303 | 0.204 | 0.127 | 577690 |
| 10 | 10.000 | 0.191 | 0.119 | 0.127 | 577260 |
| 15 | 15.000 | 0.161 | 0.103 | 0.127 | 576830 |
| 20 | 20.000 | 0.129 | 0.084 | 0.127 | 576400 |
| 30 | 30.000 | 0.147 | 0.096 | 0.127 | 575540 |
| 40 | 40.000 | 0.176 | 0.113 | 0.127 | 574680 |
| 45 | 45.000 | 0.192 | 0.123 | 0.127 | 574250 |
| 50 | 50.000 | 0.204 | 0.131 | 0.127 | 573820 |
| 55 | 55.000 | 0.215 | 0.138 | 0.127 | 573390 |
| 60 | 60.000 | 0.221 | 0.142 | 0.127 | 572960 |
| 90 | 90.000 | 0.199 | 0.129 | 0.127 | 570380 |
| 120 | 120.000 | 0.188 | 0.120 | 0.127 | 567800 |
| 150 | 150.000 | 0.204 | 0.130 | 0.127 | 565220 |
| 200 | 200.000 | 0.197 | 0.126 | 0.127 | 560920 |
| 300 | 300.000 | 0.196 | 0.125 | 0.127 | 552320 |
| 600 | 600.000 | 0.198 | 0.126 | 0.127 | 526520 |
| 900 | 900.000 | 0.198 | 0.126 | 0.127 | 500720 |
| 1800 | 1800.000 | 0.196 | 0.125 | 0.127 | 423320 |
| 2700 | 2700.000 | 0.197 | 0.126 | 0.127 | 345920 |

Lowest agreement within the first minute: lag 20 s (0.129); local maxima between 2 and 59 s (agreement rising again = periodic or noisy labels): none

### Smoothed target: dominant state over W s, future window [t+k, t+k+W-1] vs past [t-W+1, t]

Columns = horizon k in seconds (the v6 target with `TARGET_WINDOW = W`).

| ('W', '') | (5, 'chance_f1') | (5, 'copy_f1') | (15, 'chance_f1') | (15, 'copy_f1') | (30, 'chance_f1') | (30, 'copy_f1') | (60, 'chance_f1') | (60, 'copy_f1') | (150, 'chance_f1') | (150, 'copy_f1') | (300, 'chance_f1') | (300, 'copy_f1') | (600, 'chance_f1') | (600, 'copy_f1') | (900, 'chance_f1') | (900, 'copy_f1') | (1800, 'chance_f1') | (1800, 'copy_f1') | (2700, 'chance_f1') | (2700, 'copy_f1') |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 0.128 | 0.107 | 0.128 | 0.088 | 0.128 | 0.111 | 0.128 | 0.146 | 0.128 | 0.132 | 0.128 | 0.126 | 0.128 | 0.128 | 0.128 | 0.127 | 0.128 | 0.128 | 0.128 | 0.127 |
| 30 | 0.131 | 0.072 | 0.131 | 0.107 | 0.131 | 0.152 | 0.131 | 0.135 | 0.131 | 0.132 | 0.131 | 0.127 | 0.131 | 0.129 | 0.131 | 0.128 | 0.130 | 0.133 | 0.129 | 0.130 |
| 60 | 0.133 | 0.123 | 0.133 | 0.144 | 0.133 | 0.151 | 0.133 | 0.116 | 0.133 | 0.124 | 0.133 | 0.135 | 0.133 | 0.132 | 0.133 | 0.132 | 0.133 | 0.129 | 0.131 | 0.133 |

### Latent autocorrelation (within session, demeaned)

| index | 1 s | 2 s | 5 s | 10 s | 15 s | 30 s | 60 s | 150 s | 300 s |
|---|---|---|---|---|---|---|---|---|---|
| umap0/3 | 0.956 | 0.850 | 0.361 | 0.007 | -0.151 | -0.223 | 0.093 | 0.022 | -0.007 |
| umap1/3 | 0.941 | 0.811 | 0.259 | -0.076 | -0.124 | -0.152 | 0.059 | 0.018 | -0.006 |
| umap2/3 | 0.943 | 0.823 | 0.316 | -0.047 | -0.141 | -0.168 | 0.066 | 0.017 | -0.009 |

### Stimulus locking: viewers of a film in the same state at the same second

| movie | viewers | seconds | same-state share (real) | circularly shifted (mean of 20) | excess |
|---|---|---|---|---|---|
| 12yearsaslave | 6 | 7715 | 0.487 | 0.437 | 0.049 |
| 500daysofsummer | 20 | 5470 | 0.437 | 0.354 | 0.083 |
| backtothefuture | 6 | 6674 | 0.480 | 0.431 | 0.049 |
| citizenfour | 18 | 6804 | 0.401 | 0.353 | 0.048 |
| littlemisssunshine | 6 | 5900 | 0.484 | 0.441 | 0.043 |
| pulpfiction | 6 | 8882 | 0.484 | 0.431 | 0.053 |
| split | 6 | 6739 | 0.511 | 0.432 | 0.079 |
| theprestige | 6 | 7515 | 0.486 | 0.437 | 0.049 |
| theshawshankredemption | 6 | 8181 | 0.495 | 0.432 | 0.063 |
| theusualsuspects | 6 | 6102 | 0.480 | 0.436 | 0.044 |

### Agreement P(s(t+k) = s(t)) per film

| index | 1 s | 5 s | 15 s | 30 s | 60 s |
|---|---|---|---|---|---|
| 12yearsaslave | 0.751 | 0.296 | 0.171 | 0.152 | 0.226 |
| 500daysofsummer | 0.756 | 0.301 | 0.156 | 0.147 | 0.216 |
| backtothefuture | 0.742 | 0.274 | 0.160 | 0.154 | 0.214 |
| citizenfour | 0.758 | 0.308 | 0.164 | 0.140 | 0.217 |
| littlemisssunshine | 0.755 | 0.308 | 0.176 | 0.156 | 0.230 |
| pulpfiction | 0.764 | 0.320 | 0.165 | 0.129 | 0.231 |
| split | 0.746 | 0.287 | 0.152 | 0.152 | 0.210 |
| theprestige | 0.758 | 0.312 | 0.156 | 0.155 | 0.226 |
| theshawshankredemption | 0.759 | 0.308 | 0.156 | 0.151 | 0.226 |
| theusualsuspects | 0.756 | 0.307 | 0.164 | 0.150 | 0.225 |

