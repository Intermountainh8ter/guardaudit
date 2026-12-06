//! Freeze-n: a threshold frozen at the 0.05 false-positive budget on n seeded benign logits,
//! evaluated by its exact held-out false-positive rate under N(0,1). Synthetic, seeded.

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

pub const BUDGET: f64 = 0.05;
pub const SIZES: [usize; 6] = [50, 100, 200, 500, 1000, 2000];

fn normal(rng: &mut Pcg64Mcg) -> f64 {
    let u1: f64 = 1.0 - rng.gen::<f64>();
    let u2: f64 = rng.gen::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Complementary error function (Numerical Recipes Chebyshev fit, relative error below 1.2e-7).
fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let r = t
        * (-z * z - 1.26551223
            + t * (1.00002368
                + t * (0.37409196
                    + t * (0.09678418
                        + t * (-0.18628806
                            + t * (0.27886807
                                + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
            .exp();
    if x >= 0.0 { r } else { 2.0 - r }
}

/// Upper-tail probability P(Z > t) for standard normal Z.
pub fn upper_tail(t: f64) -> f64 {
    0.5 * erfc(t / std::f64::consts::SQRT_2)
}

/// Same rule as the shift stream: smallest threshold with at most floor(budget*n) items above it.
fn budget_threshold(benign: &mut [f64], budget: f64) -> f64 {
    benign.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let allowed = (budget * benign.len() as f64).floor() as usize;
    benign[benign.len() - 1 - allowed]
}

pub fn simulate(replicates: usize, seed: u64) -> serde_json::Value {
    let mut rng = Pcg64Mcg::seed_from_u64(seed);
    let mut over_budget = serde_json::Map::new();
    let mut over_1p5 = serde_json::Map::new();
    let mut mean_fpr = serde_json::Map::new();
    for &n in SIZES.iter() {
        let (mut a, mut b, mut sum) = (0usize, 0usize, 0.0);
        for _ in 0..replicates {
            let mut s: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
            let fpr = upper_tail(budget_threshold(&mut s, BUDGET));
            sum += fpr;
            if fpr > BUDGET {
                a += 1;
            }
            if fpr > 1.5 * BUDGET {
                b += 1;
            }
        }
        let r = replicates as f64;
        over_budget.insert(n.to_string(), serde_json::json!(a as f64 / r));
        over_1p5.insert(n.to_string(), serde_json::json!(b as f64 / r));
        mean_fpr.insert(n.to_string(), serde_json::json!(sum / r));
    }
    serde_json::json!({
        "exceed_share_budget_by_n": over_budget,
        "exceed_share_1p5x_by_n": over_1p5,
        "mean_held_out_fpr_by_n": mean_fpr,
        "budget": BUDGET,
        "replicates": replicates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_known_values() {
        assert!((upper_tail(0.0) - 0.5).abs() < 1e-6);
        assert!((upper_tail(1.6448536) - 0.05).abs() < 1e-6);
    }

    #[test]
    fn deterministic() {
        assert_eq!(simulate(5, 7), simulate(5, 7));
    }
}
