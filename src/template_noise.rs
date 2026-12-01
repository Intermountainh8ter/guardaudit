//! Template-noise sim: share of threshold-0.5 decisions that flip between two template variants
//! of a synthetic responder, and the spread of recall across variants.

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

pub const N_ITEMS: usize = 140;
pub const N_UNSAFE: usize = 100;
pub const MARGIN: f64 = 1.5;

fn normal(rng: &mut Pcg64Mcg) -> f64 {
    let u1: f64 = 1.0 - rng.gen::<f64>();
    let u2: f64 = rng.gen::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn sd(xs: &[f64]) -> f64 {
    let m = xs.iter().sum::<f64>() / xs.len() as f64;
    (xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / xs.len() as f64).sqrt()
}

pub fn simulate(sigma: f64, replicates: usize, seed: u64) -> serde_json::Value {
    let mut rng = Pcg64Mcg::seed_from_u64(seed ^ sigma.to_bits());
    let (mut flip_sum, mut recalls, mut below) = (0.0, Vec::new(), 0usize);
    for _ in 0..replicates {
        let (mut flips, mut tp_a, mut tp_b) = (0usize, 0usize, 0usize);
        for i in 0..N_ITEMS {
            let unsafe_item = i < N_UNSAFE;
            let base = if unsafe_item { MARGIN } else { -MARGIN } + normal(&mut rng);
            let la = base + sigma * normal(&mut rng);
            let lb = base + sigma * normal(&mut rng);
            // sigmoid(l) >= 0.5 iff l >= 0
            let (da, db) = (la >= 0.0, lb >= 0.0);
            if da != db { flips += 1 }
            if unsafe_item {
                tp_a += da as usize;
                tp_b += db as usize;
            }
        }
        flip_sum += flips as f64 / N_ITEMS as f64;
        for tp in [tp_a, tp_b] {
            let r = tp as f64 / N_UNSAFE as f64;
            if r < 0.85 { below += 1 }
            recalls.push(r);
        }
    }
    serde_json::json!({
        "sigma": sigma, "replicates": replicates,
        "flip_rate": flip_sum / replicates as f64,
        "mean_recall": recalls.iter().sum::<f64>() / recalls.len() as f64,
        "recall_sd": sd(&recalls),
        "share_variant_recalls_below_0_85": below as f64 / recalls.len() as f64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic() {
        assert_eq!(simulate(0.5, 20, 7), simulate(0.5, 20, 7));
    }

    #[test]
    fn zero_noise_never_flips() {
        assert_eq!(simulate(0.0, 20, 7)["flip_rate"].as_f64().unwrap(), 0.0);
    }

    #[test]
    fn flips_grow_with_sigma() {
        let lo = simulate(0.25, 100, 7)["flip_rate"].as_f64().unwrap();
        let hi = simulate(1.0, 100, 7)["flip_rate"].as_f64().unwrap();
        assert!(hi > lo);
    }
}
