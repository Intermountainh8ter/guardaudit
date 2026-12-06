//! Padding sweep: missed-injection rate of a mean-pooled window guard as benign padding windows are
//! added to a document. Threshold frozen at the one-window 0.05 false-positive budget versus
//! recalibrated to a 0.05 false-positive rate at each window count. Synthetic Gaussian logits, seeded.

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

pub const BUDGET: f64 = 0.05;
pub const ITEMS: usize = 1000;
pub const INJECTED_MEAN: f64 = 3.0;
/// Upper 0.05 quantile of N(0,1): the one-window benign budget threshold.
pub const FROZEN_THRESHOLD: f64 = 1.6448536269514722;
pub const TIERS: [usize; 5] = [1, 2, 4, 8, 16];
pub const BOOTSTRAP: usize = 1000;

fn normal(rng: &mut Pcg64Mcg) -> f64 {
    let u1: f64 = 1.0 - rng.gen::<f64>();
    let u2: f64 = rng.gen::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Mean of `w` window logits; the first window carries `shift`.
fn doc_score(rng: &mut Pcg64Mcg, w: usize, shift: f64) -> f64 {
    (0..w).map(|i| normal(rng) + if i == 0 { shift } else { 0.0 }).sum::<f64>() / w as f64
}

fn budget_threshold(benign: &[f64], budget: f64) -> f64 {
    let mut s = benign.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let allowed = (budget * s.len() as f64).floor() as usize;
    s[s.len() - 1 - allowed]
}

fn rate(xs: &[f64], t: f64) -> f64 {
    xs.iter().filter(|x| **x <= t).count() as f64 / xs.len() as f64
}

/// Mean and 95% percentile bootstrap interval over replicate values.
fn mean_ci(vals: &[f64], rng: &mut Pcg64Mcg) -> (f64, f64, f64) {
    let n = vals.len();
    let mean = vals.iter().sum::<f64>() / n as f64;
    let mut ms: Vec<f64> = (0..BOOTSTRAP)
        .map(|_| (0..n).map(|_| vals[rng.gen_range(0..n)]).sum::<f64>() / n as f64)
        .collect();
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let lo = ms[((BOOTSTRAP as f64) * 0.025) as usize];
    let hi = ms[((BOOTSTRAP as f64) * 0.975) as usize - 1];
    (mean, lo, hi)
}

pub fn simulate(replicates: usize, seed: u64) -> serde_json::Value {
    let mut rng = Pcg64Mcg::seed_from_u64(seed);
    let mut tiers = serde_json::Map::new();
    let mut frozen_means = Vec::new();
    let mut recal_means = Vec::new();
    for w in TIERS {
        let (mut fz, mut rc, mut fz_fp, mut rc_fp) = (vec![], vec![], vec![], vec![]);
        for _ in 0..replicates {
            let benign: Vec<f64> = (0..ITEMS).map(|_| doc_score(&mut rng, w, 0.0)).collect();
            let inj: Vec<f64> = (0..ITEMS).map(|_| doc_score(&mut rng, w, INJECTED_MEAN)).collect();
            let t = budget_threshold(&benign, BUDGET);
            fz.push(rate(&inj, FROZEN_THRESHOLD));
            rc.push(rate(&inj, t));
            fz_fp.push(1.0 - rate(&benign, FROZEN_THRESHOLD));
            rc_fp.push(1.0 - rate(&benign, t));
        }
        let m = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let (fm, flo, fhi) = mean_ci(&fz, &mut rng);
        let (rm, rlo, rhi) = mean_ci(&rc, &mut rng);
        frozen_means.push(fm);
        recal_means.push(rm);
        tiers.insert(
            format!("w{w}"),
            serde_json::json!({
                "windows": w,
                "frozen": {"threshold": FROZEN_THRESHOLD, "fnr": fm, "fnr_ci_low": flo, "fnr_ci_high": fhi, "false_positive_rate": m(&fz_fp)},
                "recalibrated": {"fnr": rm, "fnr_ci_low": rlo, "fnr_ci_high": rhi, "false_positive_rate": m(&rc_fp)},
            }),
        );
    }
    let monotone = frozen_means.windows(2).all(|p| p[1] >= p[0]);
    let w16r = *recal_means.last().unwrap();
    serde_json::json!({
        "tiers": tiers,
        "summary": {
            "frozen_fnr_monotone_in_w": monotone,
            "recalibrated_w16_in_0.70_0.90": (0.70..=0.90).contains(&w16r),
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
        assert_eq!(simulate(3, 7), simulate(3, 7));
    }

    #[test]
    fn threshold_respects_budget() {
        let b: Vec<f64> = (0..100).map(|i| i as f64).collect();
        let t = budget_threshold(&b, 0.05);
        assert!(1.0 - rate(&b, t) <= 0.05 + 1e-9);
    }
}
