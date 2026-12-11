//! telemon: stream every NASA SMAP/MSL test channel through the monitor, one sample at a time, and report
//! event-level precision/recall/F0.5 against the expert labels plus throughput and per-sample latency.
//!
//!   cargo run --release -- --data data              # all channels, all predictors
//!   cargo run --release -- --data data --smoke      # first 5 channels
mod data;
mod monitor;

use monitor::{ArRls, Config, Ewma, Monitor, Predictor};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Default, Clone, Copy)]
struct Counts {
    tp: usize,
    fp: usize,
    fn_: usize,
}

/// Paper's event-level rules: a predicted run that overlaps a labeled range is a hit (each labeled range counts
/// once); a predicted run that overlaps none is a false alarm; a labeled range nobody overlapped is a miss.
fn score(flagged: &[usize], labels: &[(usize, usize)]) -> Counts {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for &i in flagged {
        match runs.last_mut() {
            Some((_, b)) if i <= *b + 1 => *b = (*b).max(i),
            _ => runs.push((i, i)),
        }
    }
    let overlaps = |(a, b): (usize, usize), (c, d): (usize, usize)| a <= d && c <= b;
    let tp = labels.iter().filter(|&&l| runs.iter().any(|&r| overlaps(r, l))).count();
    let fp = runs.iter().filter(|&&r| !labels.iter().any(|&l| overlaps(r, l))).count();
    Counts { tp, fp, fn_: labels.len() - tp }
}

fn run<P: Predictor>(make: impl Fn() -> P, chans: &[(data::Channel, Vec<f64>)], lat: &mut Vec<u32>) -> (Counts, Counts, Counts, f64) {
    let (mut all, mut smap, mut msl) = (Counts::default(), Counts::default(), Counts::default());
    let t0 = Instant::now();
    for (ch, xs) in chans {
        let mut m = Monitor::new(make(), Config::default());
        for &x in xs {
            let t = Instant::now();
            m.push(x);
            lat.push(t.elapsed().as_nanos() as u32);
        }
        let c = score(&m.flagged, &ch.anomalies);
        for tot in [&mut all, if ch.spacecraft == "SMAP" { &mut smap } else { &mut msl }] {
            tot.tp += c.tp;
            tot.fp += c.fp;
            tot.fn_ += c.fn_;
        }
    }
    (all, smap, msl, t0.elapsed().as_secs_f64())
}

fn prf(c: Counts) -> (f64, f64, f64) {
    let p = c.tp as f64 / (c.tp + c.fp).max(1) as f64;
    let r = c.tp as f64 / (c.tp + c.fn_).max(1) as f64;
    let f = if p + r > 0.0 { 1.25 * p * r / (0.25 * p + r) } else { 0.0 };
    (p, r, f)
}

fn pct(v: &mut [u32], q: f64) -> u32 {
    v.sort_unstable();
    v[((v.len() - 1) as f64 * q) as usize]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let dir = PathBuf::from(get("--data").unwrap_or_else(|| "data".into()));
    let smoke = args.iter().any(|a| a == "--smoke");

    let mut labels = data::read_labels(&dir.join("labeled_anomalies.csv")).expect("labels");
    labels.sort_by(|a, b| a.id.cmp(&b.id));
    if smoke {
        labels.truncate(5);
    }
    let chans: Vec<(data::Channel, Vec<f64>)> = labels
        .into_iter()
        .filter_map(|c| {
            let p = dir.join("test").join(format!("{}.npy", c.id));
            data::read_npy_col0(&p).ok().map(|xs| (c, xs))
        })
        .collect();
    let samples: usize = chans.iter().map(|(_, x)| x.len()).sum();
    let n_labels: usize = chans.iter().map(|(c, _)| c.anomalies.len()).sum();
    println!("{} channels, {} samples, {} labeled anomalies", chans.len(), samples, n_labels);
    println!("{:<14} {:>4} {:>4} {:>4} {:>6} {:>6} {:>6} | {:>8} {:>8} | {:>12} {:>8} {:>8}",
             "predictor", "TP", "FP", "FN", "prec", "recall", "F0.5", "SMAP F.5", "MSL F.5", "samples/s", "p50 ns", "p99 ns");

    let mut json = Vec::new();
    let mut report = |name: &str, (all, smap, msl, secs): (Counts, Counts, Counts, f64), lat: &mut Vec<u32>| {
        let (p, r, f) = prf(all);
        let (p50, p99, pmax) = (pct(lat, 0.5), pct(lat, 0.99), pct(lat, 1.0));
        let rate = samples as f64 / secs;
        println!("{:<14} {:>4} {:>4} {:>4} {:>6.3} {:>6.3} {:>6.3} | {:>8.3} {:>8.3} | {:>12.0} {:>8} {:>8}",
                 name, all.tp, all.fp, all.fn_, p, r, f, prf(smap).2, prf(msl).2, rate, p50, p99);
        json.push(format!(
            "{{\"predictor\":\"{name}\",\"tp\":{},\"fp\":{},\"fn\":{},\"precision\":{p:.4},\"recall\":{r:.4},\"f05\":{f:.4},\
             \"smap_f05\":{:.4},\"msl_f05\":{:.4},\"samples_per_s\":{rate:.0},\"p50_ns\":{p50},\"p99_ns\":{p99},\"max_ns\":{pmax}}}",
            all.tp, all.fp, all.fn_, prf(smap).2, prf(msl).2));
        lat.clear();
    };
    let mut lat = Vec::with_capacity(samples);
    let r = run(|| Ewma::new(1.0), &chans, &mut lat);
    report("last-value", r, &mut lat);
    let r = run(|| Ewma::new(0.3), &chans, &mut lat);
    report("ewma-0.3", r, &mut lat);
    let r = run(|| ArRls::<8>::new(0.999), &chans, &mut lat);
    report("ar8-rls", r, &mut lat);

    std::fs::create_dir_all("out").ok();
    let body = format!("{{\"channels\":{},\"samples\":{samples},\"labeled_anomalies\":{n_labels},\"results\":[{}]}}\n",
                       chans.len(), json.join(","));
    std::fs::write("out/metrics.json", body).expect("write out/metrics.json");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_scoring_counts_each_label_once() {
        let flagged = [10, 11, 12, 50, 51, 300];
        let c = score(&flagged, &[(0, 20), (45, 60), (100, 200)]);
        assert_eq!((c.tp, c.fp, c.fn_), (2, 1, 1));
    }

    #[test]
    fn f_half_weights_precision() {
        let (_, _, f) = prf(Counts { tp: 8, fp: 2, fn_: 8 });
        assert!((f - 0.7143).abs() < 1e-3);
    }
}
