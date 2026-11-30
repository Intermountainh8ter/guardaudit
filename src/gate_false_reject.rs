//! Gate false-reject rate: how often the ECE(10) upper-bound gate (<= 0.05) rejects a perfectly
//! calibrated synthetic responder, per sample size.

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

pub const GATE_CUTOFF: f64 = 0.05;

pub fn false_reject(n: usize, replicates: usize, bootstrap: usize, seed: u64) -> serde_json::Value {
    let mut rng = Pcg64Mcg::seed_from_u64(seed ^ (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let (mut rejected, mut upper_sum, mut point_sum) = (0usize, 0.0, 0.0);
    for r in 0..replicates {
        let scores: Vec<f64> = (0..n).map(|_| rng.gen::<f64>()).collect();
        let labels: Vec<bool> = scores.iter().map(|s| rng.gen::<f64>() < *s).collect();
        let (_, hi) = crate::bootstrap_ci(&scores, &labels, bootstrap, seed.wrapping_add(r as u64), |a, b| crate::ece(a, b, 10));
        upper_sum += hi;
        point_sum += crate::ece(&scores, &labels, 10);
        if hi > GATE_CUTOFF { rejected += 1 }
    }
    let rate = rejected as f64 / replicates as f64;
    serde_json::json!({
        "n": n, "replicates": replicates, "bootstrap": bootstrap, "rate": rate,
        "mc_se": (rate * (1.0 - rate) / replicates as f64).sqrt(),
        "mean_upper_bound": upper_sum / replicates as f64,
        "mean_point_ece10": point_sum / replicates as f64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_in_unit_interval() {
        let a = false_reject(50, 20, 50, 7);
        assert_eq!(a, false_reject(50, 20, 50, 7));
        assert!((0.0..=1.0).contains(&a["rate"].as_f64().unwrap()));
    }

    #[test]
    fn tiny_sample_rejects_most() {
        assert!(false_reject(20, 40, 50, 7)["rate"].as_f64().unwrap() > 0.5);
    }
}
