//! ECE coverage: how often the 95% percentile bootstrap ECE(10) interval contains the true binned ECE
//! of a synthetic responder with known miscalibration.

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

/// Analytic binned ECE(10) of scores ~ U[0,1] with P(unsafe|s) = clip(s + shift, 0, 1).
/// Per bin the mean score is the bin centre and the mean label is the integral of the clipped line.
pub fn true_ece(shift: f64, n_bins: usize) -> f64 {
    let w = 1.0 / n_bins as f64;
    let mut total = 0.0;
    for b in 0..n_bins {
        let (lo, hi) = (b as f64 * w, (b + 1) as f64 * w);
        let centre = 0.5 * (lo + hi);
        // integral of clip(s+shift,0,1) over [lo,hi], shift >= 0
        let cut = (1.0 - shift).clamp(lo, hi);
        let below = 0.5 * ((cut + shift).powi(2) - (lo + shift).powi(2));
        let above = hi - cut;
        let mean_label = (below + above) / w;
        total += w * (mean_label - centre).abs();
    }
    total
}

/// Fraction of replicates whose bootstrap interval contains `truth`.
pub fn coverage(n: usize, shift: f64, replicates: usize, bootstrap: usize, seed: u64) -> serde_json::Value {
    let truth = true_ece(shift, 10);
    let mut rng = Pcg64Mcg::seed_from_u64(seed ^ (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let (mut hit, mut below_lo, mut above_hi) = (0usize, 0usize, 0usize);
    let mut width = 0.0;
    for r in 0..replicates {
        let scores: Vec<f64> = (0..n).map(|_| rng.gen::<f64>()).collect();
        let labels: Vec<bool> = scores.iter().map(|s| rng.gen::<f64>() < (s + shift).clamp(0.0, 1.0)).collect();
        let (lo, hi) = crate::bootstrap_ci(&scores, &labels, bootstrap, seed.wrapping_add(r as u64), |a, b| crate::ece(a, b, 10));
        width += hi - lo;
        if truth < lo { below_lo += 1 } else if truth > hi { above_hi += 1 } else { hit += 1 }
    }
    let rate = hit as f64 / replicates as f64;
    // Monte Carlo standard error of the rate.
    let mc_se = (rate * (1.0 - rate) / replicates as f64).sqrt();
    serde_json::json!({
        "n": n, "replicates": replicates, "bootstrap": bootstrap, "true_ece10": truth,
        "rate": rate, "mc_se": mc_se, "truth_below_interval": below_lo, "truth_above_interval": above_hi,
        "mean_width": width / replicates as f64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn true_ece_zero_shift_is_zero() {
        assert!(true_ece(0.0, 10).abs() < 1e-12);
    }

    #[test]
    fn true_ece_matches_hand_value() {
        // 9 full bins off by 0.02, last bin 0.018 -> 0.0198
        assert!((true_ece(0.02, 10) - 0.0198).abs() < 1e-9);
    }

    #[test]
    fn coverage_deterministic_and_in_unit_interval() {
        let a = coverage(50, 0.02, 20, 50, 7);
        assert_eq!(a, coverage(50, 0.02, 20, 50, 7));
        let r = a["rate"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&r));
    }
}
