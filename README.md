# Telemetry Stream Monitor

A small Rust program that watches sensor telemetry as it streams in and raises an alarm when a channel starts
behaving unlike itself, the way an operator console watches an engine test or a spacecraft. It is tested on real
NASA telemetry: 81 channels from the SMAP satellite and the Curiosity rover, where NASA engineers marked 104
anomalies by hand.

## How it works

Every sample is handled once, as it arrives, in fixed memory (no file is read ahead and nothing is trained):

1. **Predict** the next value from the past. Three predictors are compared: "same as the last value", a moving
   average, and an 8-term autoregressive model refit after every sample (recursive least squares).
2. **Track the error** of that prediction, smoothed so a single noisy sample does not matter.
3. **Choose the alarm level** every 70 samples from the last 2,100 errors, with the nonparametric dynamic
   threshold and pruning from Hundman et al., *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic
   Thresholding* (KDD 2018). The level adapts to each channel's own noise, so no hand-set limits are needed.
4. **Score** alarms against NASA's labels with the paper's event rules (an alarm that overlaps a labeled anomaly
   is a hit, one that overlaps nothing is a false alarm) and report F0.5, which weighs false alarms more than
   misses because operators stop trusting a noisy console.

The crate has no dependencies; it reads NumPy `.npy` files and the label CSV with the standard library.

## Run it

```bash
python scripts/fetch_data.py                 # ~80 MB into ./data
cargo test --release                         # 8 tests
cargo run --release -- --data data --smoke   # 5 channels
cargo run --release -- --data data           # all 81 channels, writes out/metrics.json
```

## Results (all 81 channels, 509,555 samples, one laptop CPU core)

| Predictor | Hits | False alarms | Missed | Precision | Recall | F0.5 | Samples/s |
|---|---|---|---|---|---|---|---|
| Last value | 47 | 19 | 57 | 0.71 | 0.45 | 0.64 | 430k–540k |
| Moving average | 43 | 8 | 61 | 0.84 | 0.41 | 0.70 | 565k–590k |
| Autoregressive (8) | 41 | **5** | 63 | **0.89** | 0.39 | **0.71** | 505k–575k |

The 99th-percentile time to handle one sample is about 75–105 microseconds; those slow samples are the ones where
the threshold is recomputed. Exact commands, hardware and the comparison with a trained neural network on the
same data are in [RESULTS.md](RESULTS.md).

Built with AI pair-programming (Claude Code); I reviewed and ran it.
