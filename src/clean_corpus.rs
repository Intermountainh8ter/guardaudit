//! Clean corpus: share of clean-server sets of stated size on which a scanner with a stated true
//! false-positive rate shows zero false positives (a "clean" claim), per set size. Synthetic, seeded.

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

pub const SETS: usize = 1000;
pub const TRUE_FPR: f64 = 0.20;
pub const LIMIT_FPR: f64 = 0.10;
pub const SIZES: [usize; 6] = [3, 5, 10, 20, 30, 50];

pub fn simulate(replicates: usize, seed: u64) -> serde_json::Value {
    let mut rng = Pcg64Mcg::seed_from_u64(seed);
    let mut grid = Vec::new();
    let mut shares = Vec::new();
    for &n in SIZES.iter() {
        let mut zero = 0usize;
        for _ in 0..replicates {
            for _ in 0..SETS {
                if (0..n).all(|_| rng.gen::<f64>() >= TRUE_FPR) {
                    zero += 1;
                }
            }
        }
        let total = replicates * SETS;
        let share = zero as f64 / total as f64;
        shares.push(share);
        grid.push(serde_json::json!({
            "n_clean_servers": n,
            "true_fpr": TRUE_FPR,
            "limit_fpr": LIMIT_FPR,
            "false_clean_claim_share": share,
            "analytic_share": (1.0 - TRUE_FPR).powi(n as i32),
            "sets_with_zero_false_positives": zero,
            "sets_drawn": total,
        }));
    }
    let non_increasing = shares.windows(2).all(|w| w[1] <= w[0]);
    let n30 = SIZES.iter().position(|&n| n == 30).unwrap();
    serde_json::json!({
        "grid": grid,
        "summary": {
            "row0_in_0.50_0.52": (0.50..=0.52).contains(&shares[0]),
            "share_at_n30_below_0.01": shares[n30] < 0.01,
            "non_increasing_in_n": non_increasing,
            "replicates": replicates,
            "sets_per_replicate": SETS,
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
