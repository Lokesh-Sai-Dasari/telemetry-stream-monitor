# Results

Run on 2026-12-11 on a laptop: Intel Core i7-11800H, Windows 11, Rust 1.100.1 (`stable-x86_64-pc-windows-gnu`),
`cargo run --release -- --data data`. One thread. Data: NASA SMAP/MSL test arrays (column 0 = telemetry value) and
`labeled_anomalies.csv` from the original authors; P-2 appears twice in that file and its first row is kept, which
leaves 81 channels, 509,555 samples and 104 labeled anomalies.

```
81 channels, 509555 samples, 104 labeled anomalies
predictor        TP   FP   FN   prec recall   F0.5 | SMAP F.5  MSL F.5 |    samples/s   p50 ns   p99 ns
last-value       47   19   57  0.712  0.452  0.639 |    0.691    0.391 |       430231        0   104300
ewma-0.3         43    8   61  0.843  0.413  0.698 |    0.746    0.500 |       591730        0    73700
ar8-rls          41    5   63  0.891  0.394  0.712 |    0.797    0.357 |       576453      100    74200
```

A second run of the same build gave identical detection counts and 541,406 / 565,306 / 504,999 samples/s with
p99 of 83,200 / 81,300 / 83,900 ns, so speed varies by about 20% with laptop load. The median shows as 0–200 ns
because the Windows timer ticks every 100 ns: a normal sample takes less than one tick.

**Settings were fixed before the first run and not tuned on these labels:** window 2,100, stride 70, warm-up 250,
error smoothing 0.05, pruning 0.13 (the paper's values), z from 2.5 to 12 in steps of 0.5; predictor settings
EWMA 0.3 and AR(8) with forgetting 0.999.

## In context

The same data was used for a trained LSTM forecaster with the same thresholding
(github.com/Lokesh-Sai-Dasari/spacecraft-telemetry-anomaly-detection): F0.5 0.81 (74 hits, 14 false alarms) after
8 m 47 s of GPU training. The streaming monitor finds fewer anomalies (41 vs 74) but needs no training, raises
fewer false alarms (5 vs 14), runs on one CPU core at about half a million samples per second, and its predictor
for a channel is 8 numbers. It is weakest on the rover (MSL) channels, whose anomalies are often slow changes in
level that an adaptive predictor follows instead of flagging.

`cargo test --release`: 8 passed (npy reader, label parser, predictors, injected-spike detection, pruning, event
scoring, F0.5).
