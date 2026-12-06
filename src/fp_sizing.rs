//! FP-sizing: a threshold frozen so that exactly c of n = c/p seeded benign logits lie above it,
//! evaluated by its exact held-out false-positive rate under N(0,1). Synthetic, seeded.

use crate::freeze_n::upper_tail;
use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

pub const BUDGETS: [f64; 2] = [0.01, 0.05];
pub const MULTIPLES: [usize; 5] = [4, 8, 16, 32, 64];

fn normal(rng: &mut Pcg64Mcg) -> f64 {
    let u1: f64 = 1.0 - rng.gen::<f64>();
    let u2: f64 = rng.gen::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

pub fn simulate(replicates: usize, seed: u64) -> serde_json::Value {
    let mut rng = Pcg64Mcg::seed_from_u64(seed);
    let mut share = serde_json::Map::new();
    let mut mean = serde_json::Map::new();
    for &p in BUDGETS.iter() {
        let key = format!("p{}", p);
        let (mut sm, mut mm) = (serde_json::Map::new(), serde_json::Map::new());
        for &c in MULTIPLES.iter() {
            let n = (c as f64 / p).round() as usize;
            let (mut over, mut sum) = (0usize, 0.0);
            for _ in 0..replicates {
                let mut s: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
                s.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let fpr = upper_tail(s[n - 1 - c]);
                sum += fpr;
                if fpr > 1.5 * p {
                    over += 1;
                }
            }
            let r = replicates as f64;
            sm.insert(format!("c{}", c), serde_json::json!(over as f64 / r));
            mm.insert(format!("c{}", c), serde_json::json!(sum / r));
        }
        share.insert(key.clone(), serde_json::Value::Object(sm));
        mean.insert(key, serde_json::Value::Object(mm));
    }
    serde_json::json!({
        "exceed_share_1p5x": share,
        "mean_held_out_fpr": mean,
        "replicates": replicates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic() {
        assert_eq!(simulate(3, 7), simulate(3, 7));
    }
}
