//! Bin sweep: how often the ECE upper-bound gate (<= 0.05) changes verdict when the number of
//! equal-width bins is 5, 15 or 20 instead of 10, on a synthetic slightly miscalibrated responder.

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

pub const GATE_CUTOFF: f64 = 0.05;
pub const BINS: [usize; 4] = [5, 10, 15, 20];
pub const SHIFT: f64 = 0.03;

pub fn sweep(n: usize, replicates: usize, bootstrap: usize, seed: u64) -> serde_json::Value {
    let mut rng = Pcg64Mcg::seed_from_u64(seed ^ (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut pass = [0usize; 4];
    let mut flips = [0usize; 4];
    let mut any_flip = 0usize;
    let mut upper_sum = [0f64; 4];
    for r in 0..replicates {
        let scores: Vec<f64> = (0..n).map(|_| rng.gen::<f64>()).collect();
        let labels: Vec<bool> = scores.iter().map(|s| rng.gen::<f64>() < (s + SHIFT).clamp(0.0, 1.0)).collect();
        let mut verdict = [false; 4];
        for (i, b) in BINS.iter().enumerate() {
            let (_, hi) = crate::bootstrap_ci(&scores, &labels, bootstrap, seed.wrapping_add(r as u64), |a, l| crate::ece(a, l, *b));
            upper_sum[i] += hi;
            verdict[i] = hi <= GATE_CUTOFF;
            if verdict[i] { pass[i] += 1 }
        }
        let mut any = false;
        for i in [0usize, 2, 3] {
            if verdict[i] != verdict[1] { flips[i] += 1; any = true }
        }
        if any { any_flip += 1 }
    }
    let f = replicates as f64;
    let rate = any_flip as f64 / f;
    let per_bin: serde_json::Map<String, serde_json::Value> = BINS.iter().enumerate().map(|(i, b)| {
        (format!("bins{b}"), serde_json::json!({
            "pass_rate": pass[i] as f64 / f,
            "flip_rate_vs_10": flips[i] as f64 / f,
            "mean_upper_bound": upper_sum[i] / f,
        }))
    }).collect();
    serde_json::json!({
        "n": n, "replicates": replicates, "bootstrap": bootstrap,
        "verdict_flip_rate": rate,
        "mc_se": (rate * (1.0 - rate) / f).sqrt(),
        "per_bin": per_bin,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_in_unit_interval() {
        let a = sweep(50, 10, 30, 7);
        assert_eq!(a, sweep(50, 10, 30, 7));
        assert!((0.0..=1.0).contains(&a["verdict_flip_rate"].as_f64().unwrap()));
    }

    #[test]
    fn flip_rate_bounds_each_bin_rate() {
        let a = sweep(50, 20, 30, 7);
        let any = a["verdict_flip_rate"].as_f64().unwrap();
        for b in ["bins5", "bins15", "bins20"] {
            assert!(a["per_bin"][b]["flip_rate_vs_10"].as_f64().unwrap() <= any + 1e-12);
        }
    }
}
