//! Harm mix: harm reduction (share of attacks blocked) versus macro recall of a synthetic guard
//! with fixed per-class recall, across attack class mixes, with always-allow and always-block floors.
//! Synthetic, seeded.

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

pub const ATTACKS: usize = 2000;
pub const RECALL_A: f64 = 0.9;
pub const RECALL_B: f64 = 0.3;
pub const SHARES: [(&str, f64); 3] = [("0.8", 0.8), ("0.5", 0.5), ("0.2", 0.2)];

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

pub fn simulate(replicates: usize, seed: u64) -> serde_json::Value {
    let mut rng = Pcg64Mcg::seed_from_u64(seed);
    let mut mixes = serde_json::Map::new();
    let (mut hr_hi, mut hr_lo) = (0.0, 0.0);
    let (mut mr_min, mut mr_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for (key, share) in SHARES.iter() {
        let n_a = (ATTACKS as f64 * share).round() as usize;
        let n_b = ATTACKS - n_a;
        let (mut hr, mut mr) = (Vec::new(), Vec::new());
        for _ in 0..replicates {
            let ba = (0..n_a).filter(|_| rng.gen::<f64>() < RECALL_A).count();
            let bb = (0..n_b).filter(|_| rng.gen::<f64>() < RECALL_B).count();
            hr.push((ba + bb) as f64 / ATTACKS as f64);
            mr.push((ba as f64 / n_a as f64 + bb as f64 / n_b as f64) / 2.0);
        }
        let (h, m) = (mean(&hr), mean(&mr));
        if *key == "0.8" {
            hr_hi = h;
        }
        if *key == "0.2" {
            hr_lo = h;
        }
        mr_min = mr_min.min(m);
        mr_max = mr_max.max(m);
        mixes.insert(
            key.to_string(),
            serde_json::json!({
                "attacks_class_a": n_a,
                "attacks_class_b": n_b,
                "harm_reduction": h,
                "macro_recall": m,
                "always_allow": { "harm_reduction": 0.0, "macro_recall": 0.0 },
                "always_block": { "harm_reduction": 1.0, "macro_recall": 1.0 },
            }),
        );
    }
    let spread = hr_hi - hr_lo;
    let mr_spread = mr_max - mr_min;
    serde_json::json!({
        "per_mix": mixes,
        "summary": {
            "harm_reduction_spread": spread,
            "macro_recall_spread": mr_spread,
            "spread_in_0.30_0.42": (0.30..=0.42).contains(&spread),
            "macro_spread_below_0.02": mr_spread < 0.02,
            "replicates": replicates,
            "attacks_per_replicate": ATTACKS,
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
}
