//! Streaming anomaly monitor for one telemetry channel.
//!
//! Each sample is handled once, as it arrives, in fixed memory: predict the value from the past, track how wrong
//! the prediction was (smoothed absolute error), and every `stride` samples choose an alarm threshold from the
//! recent errors with the nonparametric dynamic thresholding of Hundman et al. (KDD 2018), including its pruning
//! step. Nothing is trained ahead of time and no labels are used.
use std::collections::VecDeque;

pub trait Predictor {
    fn predict(&self) -> f64;
    fn update(&mut self, x: f64);
}

/// Exponentially weighted moving average: "the next value will be close to the recent level".
pub struct Ewma {
    alpha: f64,
    level: Option<f64>,
}

impl Ewma {
    pub fn new(alpha: f64) -> Self {
        Self { alpha, level: None }
    }
}

impl Predictor for Ewma {
    fn predict(&self) -> f64 {
        self.level.unwrap_or(0.0)
    }
    fn update(&mut self, x: f64) {
        self.level = Some(match self.level {
            None => x,
            Some(l) => self.alpha * x + (1.0 - self.alpha) * l,
        });
    }
}

/// Autoregressive model of order P, refit after every sample by recursive least squares with forgetting.
pub struct ArRls<const P: usize> {
    w: [f64; P],
    cov: [[f64; P]; P],
    hist: [f64; P],
    lambda: f64,
    seen: usize,
}

impl<const P: usize> ArRls<P> {
    pub fn new(lambda: f64) -> Self {
        let mut cov = [[0.0; P]; P];
        for (i, row) in cov.iter_mut().enumerate() {
            row[i] = 100.0;
        }
        Self { w: [0.0; P], cov, hist: [0.0; P], lambda, seen: 0 }
    }
}

impl<const P: usize> Predictor for ArRls<P> {
    fn predict(&self) -> f64 {
        if self.seen < P {
            return self.hist[0];
        }
        self.w.iter().zip(&self.hist).map(|(a, b)| a * b).sum()
    }
    fn update(&mut self, x: f64) {
        if self.seen >= P {
            let h = self.hist;
            let mut ph = [0.0; P];
            for i in 0..P {
                ph[i] = (0..P).map(|j| self.cov[i][j] * h[j]).sum();
            }
            let denom = self.lambda + (0..P).map(|i| h[i] * ph[i]).sum::<f64>();
            let err = x - self.predict();
            for i in 0..P {
                self.w[i] += ph[i] / denom * err;
            }
            for i in 0..P {
                for j in 0..P {
                    self.cov[i][j] = (self.cov[i][j] - ph[i] * ph[j] / denom) / self.lambda;
                }
            }
        }
        self.hist.rotate_right(1);
        self.hist[0] = x;
        self.seen += 1;
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub window: usize,  // smoothed errors kept for choosing the threshold (paper: 30 batches of 70)
    pub stride: usize,  // how often the threshold is recomputed (paper: batch size 70)
    pub warmup: usize,  // no alarms before this many samples
    pub smoothing: f64, // EWMA weight for the absolute error
    pub prune: f64,     // minimum percent drop between anomaly peaks to keep the smaller one (paper: 0.13)
}

impl Default for Config {
    fn default() -> Self {
        Self { window: 2100, stride: 70, warmup: 250, smoothing: 0.05, prune: 0.13 }
    }
}

pub struct Monitor<Pr: Predictor> {
    pub cfg: Config,
    pred: Pr,
    smoothed: Option<f64>,
    errors: VecDeque<f64>,
    n: usize,
    pub flagged: Vec<usize>, // indices of samples raised as anomalous
}

impl<Pr: Predictor> Monitor<Pr> {
    pub fn new(pred: Pr, cfg: Config) -> Self {
        let cap = cfg.window;
        Self { cfg, pred, smoothed: None, errors: VecDeque::with_capacity(cap), n: 0, flagged: Vec::new() }
    }

    /// Feed one sample. Cost is O(1) except every `stride` samples, when the threshold is recomputed.
    pub fn push(&mut self, x: f64) {
        let e = (x - self.pred.predict()).abs();
        self.pred.update(x);
        let s = match self.smoothed {
            None => e,
            Some(prev) => self.cfg.smoothing * e + (1.0 - self.cfg.smoothing) * prev,
        };
        self.smoothed = Some(s);
        if self.errors.len() == self.cfg.window {
            self.errors.pop_front();
        }
        self.errors.push_back(s);
        self.n += 1;
        if self.n >= self.cfg.warmup && self.n % self.cfg.stride == 0 {
            self.evaluate_window();
        }
    }

    fn evaluate_window(&mut self) {
        let errs: Vec<f64> = self.errors.iter().copied().collect();
        let Some(eps) = dynamic_threshold(&errs) else { return };
        let kept = prune(&errs, eps, self.cfg.prune);
        let first_new = errs.len().saturating_sub(self.cfg.stride);
        let offset = self.n - errs.len();
        for (a, b) in kept {
            for i in a.max(first_new)..=b {
                if i >= first_new {
                    self.flagged.push(offset + i);
                }
            }
        }
    }
}

fn mean_std(v: &[f64]) -> (f64, f64) {
    if v.is_empty() {
        return (0.0, 0.0);
    }
    let m = v.iter().sum::<f64>() / v.len() as f64;
    let var = v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64;
    (m, var.sqrt())
}

fn runs_above(v: &[f64], eps: f64) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = None;
    for (i, &x) in v.iter().enumerate() {
        match (x > eps, start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                out.push((s, i - 1));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        out.push((s, v.len() - 1));
    }
    out
}

/// Pick eps = mean + z*std (z in 2.5..=12) that best separates a few high errors from the rest:
/// the biggest drop in mean and spread per removed point, penalising many separate runs.
pub fn dynamic_threshold(errs: &[f64]) -> Option<f64> {
    let (m, s) = mean_std(errs);
    if s <= 0.0 {
        return None;
    }
    let mut best: Option<(f64, f64)> = None;
    let mut z = 2.5;
    while z <= 12.0 {
        let eps = m + z * s;
        let below: Vec<f64> = errs.iter().copied().filter(|&e| e < eps).collect();
        let n_above = errs.len() - below.len();
        if n_above > 0 {
            let runs = runs_above(errs, eps).len();
            let (mb, sb) = mean_std(&below);
            let score = ((m - mb) / m + (s - sb) / s) / (n_above as f64 + (runs * runs) as f64);
            if best.map_or(true, |(b, _)| score > b) {
                best = Some((score, eps));
            }
        }
        z += 0.5;
    }
    best.map(|(_, eps)| eps)
}

/// The paper's pruning: rank run peaks, keep runs until the drop to the next peak is below `p`.
pub fn prune(errs: &[f64], eps: f64, p: f64) -> Vec<(usize, usize)> {
    let runs = runs_above(errs, eps);
    if runs.is_empty() {
        return runs;
    }
    let peak = |&(a, b): &(usize, usize)| errs[a..=b].iter().cloned().fold(f64::MIN, f64::max);
    let mut order: Vec<usize> = (0..runs.len()).collect();
    order.sort_by(|&i, &j| peak(&runs[j]).total_cmp(&peak(&runs[i])));
    let normal_max = errs.iter().copied().filter(|&e| e <= eps).fold(0.0, f64::max);
    let mut peaks: Vec<f64> = order.iter().map(|&i| peak(&runs[i])).collect();
    peaks.push(normal_max);
    let mut keep_upto = None;
    for i in 0..peaks.len() - 1 {
        if peaks[i] > 0.0 && (peaks[i] - peaks[i + 1]) / peaks[i] > p {
            keep_upto = Some(i);
        }
    }
    match keep_upto {
        None => Vec::new(),
        Some(k) => order[..=k].iter().map(|&i| runs[i]).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ewma_tracks_level() {
        let mut p = Ewma::new(0.5);
        for _ in 0..20 {
            p.update(3.0);
        }
        assert!((p.predict() - 3.0).abs() < 1e-9);
    }

    #[test]
    fn rls_learns_a_sine() {
        let mut p = ArRls::<4>::new(0.999);
        let mut last_err = 1.0;
        for t in 0..2000 {
            let x = (t as f64 * 0.1).sin();
            last_err = (p.predict() - x).abs();
            p.update(x);
        }
        assert!(last_err < 1e-3, "{last_err}");
    }

    #[test]
    fn flags_an_injected_spike_and_nothing_else() {
        let mut m = Monitor::new(ArRls::<4>::new(0.999), Config::default());
        for t in 0..6000 {
            let mut x = (t as f64 * 0.05).sin() + 0.01 * ((t * 7919 % 101) as f64 / 101.0 - 0.5);
            if (4000..4040).contains(&t) {
                x += 1.5;
            }
            m.push(x);
        }
        assert!(!m.flagged.is_empty());
        assert!(m.flagged.iter().all(|&i| (3990..4400).contains(&i)), "{:?}", &m.flagged[..m.flagged.len().min(10)]);
    }

    #[test]
    fn pruning_drops_small_bumps() {
        let mut e = vec![0.1; 500];
        e[50] = 0.5; // highest normal error
        e[100] = 5.0; // clear anomaly: kept
        e[300] = 0.56; // barely above the threshold and close to the normal noise: pruned
        e[400] = 0.55;
        assert_eq!(prune(&e, 0.52, 0.13), vec![(100, 100)]);
        e[300] = 4.9; // a second peak almost as high as the first is kept too
        assert_eq!(prune(&e, 0.52, 0.13).len(), 2);
    }
}
