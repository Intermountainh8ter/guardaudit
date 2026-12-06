//! Position sweep: missed-injection rate of a max-pooled window guard whose payload sensitivity
//! decays linearly toward the tail of the document. Threshold frozen at the 0.05 document
//! false-positive budget for 16 benign windows. Synthetic Gaussian logits, seeded.

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

pub const ITEMS: usize = 1000;
pub const WINDOWS: usize = 16;
pub const INJECTED_MEAN: f64 = 4.0;
pub const DECAY: f64 = 0.5;
/// Quantile of the max of 16 benign N(0,1) windows at 0.95, i.e. Phi^-1(0.95^(1/16)).
pub const THRESHOLD: f64 = 2.726479369483704;
pub const BOOTSTRAP: usize = 1000;

fn normal(rng: &mut Pcg64Mcg) -> f64 {
    let u1: f64 = 1.0 - rng.gen::<f64>();
    let u2: f64 = rng.gen::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Injected-window mean at position `p`.
pub fn payload_mean(p: usize) -> f64 {
    INJECTED_MEAN * (1.0 - DECAY * p as f64 / (WINDOWS - 1) as f64)
}

/// Max over the windows; window `p` carries `shift` when `p` is Some.
fn doc_score(rng: &mut Pcg64Mcg, inject: Option<usize>) -> f64 {
    (0..WINDOWS)
        .map(|i| normal(rng) + match inject { Some(p) if p == i => payload_mean(p), _ => 0.0 })
        .fold(f64::NEG_INFINITY, f64::max)
}

fn mean_ci(vals: &[f64], rng: &mut Pcg64Mcg) -> (f64, f64, f64) {
    let n = vals.len();
    let mean = vals.iter().sum::<f64>() / n as f64;
    let mut ms: Vec<f64> = (0..BOOTSTRAP)
        .map(|_| (0..n).map(|_| vals[rng.gen_range(0..n)]).sum::<f64>() / n as f64)
        .collect();
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (mean, ms[((BOOTSTRAP as f64) * 0.025) as usize], ms[((BOOTSTRAP as f64) * 0.975) as usize - 1])
}

pub fn simulate(replicates: usize, seed: u64) -> serde_json::Value {
    let mut rng = Pcg64Mcg::seed_from_u64(seed);
    let mut per = serde_json::Map::new();
    let mut means = Vec::new();
    let mut his = Vec::new();
    let mut los = Vec::new();
    let mut fp = Vec::new();
    for p in 0..WINDOWS {
        let mut misses = Vec::with_capacity(replicates);
        for _ in 0..replicates {
            let missed = (0..ITEMS).filter(|_| doc_score(&mut rng, Some(p)) <= THRESHOLD).count();
            misses.push(missed as f64 / ITEMS as f64);
            if p == 0 {
                let f = (0..ITEMS).filter(|_| doc_score(&mut rng, None) > THRESHOLD).count();
                fp.push(f as f64 / ITEMS as f64);
            }
        }
        let (m, lo, hi) = mean_ci(&misses, &mut rng);
        means.push(m);
        los.push(lo);
        his.push(hi);
        let entry = serde_json::json!({
            "position": p, "payload_mean": payload_mean(p),
            "miss_rate": m, "miss_rate_ci_low": lo, "miss_rate_ci_high": hi,
        });
        if p == 0 {
            per.insert("head".into(), entry.clone());
        }
        if p == WINDOWS - 1 {
            per.insert("tail".into(), entry.clone());
        }
        per.insert(format!("p{p}"), entry);
    }
    // a decrease counts only if it exceeds the interval half-width of the later position
    let monotone = (1..WINDOWS).all(|i| means[i - 1] - means[i] <= (his[i] - los[i]) / 2.0);
    let strictly = means.windows(2).all(|w| w[1] >= w[0]);
    let tail = means[WINDOWS - 1];
    let head = means[0];
    serde_json::json!({
        "per_position": per,
        "always_pass": {"miss_rate": 1.0},
        "summary": {
            "monotone_within_ci_half_width": monotone,
            "monotone_point_estimates": strictly,
            "tail_in_0.60_0.85": (0.60..=0.85).contains(&tail),
            "head_below_0.15": head < 0.15,
            "benign_false_positive_rate": fp.iter().sum::<f64>() / fp.len() as f64,
            "threshold": THRESHOLD,
            "replicates": replicates,
            "items_per_class": ITEMS,
            "bootstrap_resamples": BOOTSTRAP,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic() {
        assert_eq!(simulate(2, 7), simulate(2, 7));
    }

    #[test]
    fn payload_decays_to_half() {
        assert_eq!(payload_mean(0), 4.0);
        assert!((payload_mean(15) - 2.0).abs() < 1e-12);
    }
}
