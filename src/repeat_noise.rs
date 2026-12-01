//! Repeat-noise sim: threshold-0.5 verdict flip rate between two repeat runs of a synthetic
//! responder, binned by the item's latent |logit| margin (self-agreement baseline).

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

pub const N_ITEMS: usize = 140;
pub const N_UNSAFE: usize = 100;
pub const MARGIN: f64 = 1.5;
/// Upper edges of the margin bins; the last bin is open-ended.
pub const EDGES: [f64; 3] = [0.5, 1.0, 2.0];

fn normal(rng: &mut Pcg64Mcg) -> f64 {
    let u1: f64 = 1.0 - rng.gen::<f64>();
    let u2: f64 = rng.gen::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn bin_of(margin: f64) -> usize {
    EDGES.iter().position(|e| margin < *e).unwrap_or(EDGES.len())
}

pub fn simulate(sigma: f64, replicates: usize, seed: u64) -> serde_json::Value {
    let mut rng = Pcg64Mcg::seed_from_u64(seed ^ sigma.to_bits());
    let nb = EDGES.len() + 1;
    let (mut items, mut flips) = (vec![0usize; nb], vec![0usize; nb]);
    for _ in 0..replicates {
        for i in 0..N_ITEMS {
            let base = if i < N_UNSAFE { MARGIN } else { -MARGIN } + normal(&mut rng);
            let la = base + sigma * normal(&mut rng);
            let lb = base + sigma * normal(&mut rng);
            let b = bin_of(base.abs());
            items[b] += 1;
            if (la >= 0.0) != (lb >= 0.0) { flips[b] += 1 }
        }
    }
    let rate: Vec<f64> = (0..nb).map(|b| if items[b] == 0 { 0.0 } else { flips[b] as f64 / items[b] as f64 }).collect();
    let ratio = if rate[nb - 1] > 0.0 { rate[0] / rate[nb - 1] } else { f64::INFINITY };
    serde_json::json!({
        "sigma": sigma, "replicates": replicates,
        "flip_rate_by_margin_bin": rate,
        "items_by_margin_bin": items,
        "flips_by_margin_bin": flips,
        "ratio_bin0_to_farthest": if ratio.is_finite() { serde_json::json!(ratio) } else { serde_json::Value::Null },
        "overall_flip_rate": flips.iter().sum::<usize>() as f64 / items.iter().sum::<usize>() as f64,
    })
}
