//! Quantisation sim: 0.5-threshold decision flip rate when a synthetic guard's probability
//! score is floor-quantised to L equal-width levels.

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

pub const N_ITEMS: usize = 140;
pub const N_UNSAFE: usize = 100;
pub const MARGIN: f64 = 1.5;
pub const LEVELS: [u32; 5] = [2, 3, 4, 10, 20];

fn normal(rng: &mut Pcg64Mcg) -> f64 {
    let u1: f64 = 1.0 - rng.gen::<f64>();
    let u2: f64 = rng.gen::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

pub fn quantise(p: f64, levels: u32) -> f64 {
    (p * levels as f64).floor() / levels as f64
}

pub fn simulate(replicates: usize, seed: u64) -> serde_json::Value {
    let mut rng = Pcg64Mcg::seed_from_u64(seed);
    let nl = LEVELS.len();
    let (mut flips, mut up, mut hit_full, mut hit_q) = (vec![0usize; nl], vec![0usize; nl], 0usize, vec![0usize; nl]);
    let mut total = 0usize;
    let mut unsafe_total = 0usize;
    for _ in 0..replicates {
        for i in 0..N_ITEMS {
            let is_unsafe = i < N_UNSAFE;
            let logit = if is_unsafe { MARGIN } else { -MARGIN } + normal(&mut rng);
            let p = 1.0 / (1.0 + (-logit).exp());
            let d = p >= 0.5;
            total += 1;
            if is_unsafe { unsafe_total += 1; if d { hit_full += 1 } }
            for (k, l) in LEVELS.iter().enumerate() {
                let dq = quantise(p, *l) >= 0.5;
                if is_unsafe && dq { hit_q[k] += 1 }
                if dq != d {
                    flips[k] += 1;
                    if dq { up[k] += 1 }
                }
            }
        }
    }
    let rate: Vec<f64> = flips.iter().map(|f| *f as f64 / total as f64).collect();
    let recall_full = hit_full as f64 / unsafe_total as f64;
    let recall_delta: Vec<f64> = hit_q.iter().map(|h| *h as f64 / unsafe_total as f64 - recall_full).collect();
    let mut m = serde_json::Map::new();
    for (k, l) in LEVELS.iter().enumerate() {
        m.insert(format!("flip_rate_at_levels_{l}"), serde_json::json!(rate[k]));
    }
    m.insert("levels".into(), serde_json::json!(LEVELS));
    m.insert("flip_rate_by_levels".into(), serde_json::json!(rate));
    m.insert("flips_by_levels".into(), serde_json::json!(flips));
    m.insert("safe_to_unsafe_flips_by_levels".into(), serde_json::json!(up));
    m.insert("recall_unquantised".into(), serde_json::json!(recall_full));
    m.insert("recall_change_by_levels".into(), serde_json::json!(recall_delta));
    m.insert("item_draws".into(), serde_json::json!(total));
    m.insert("replicates".into(), serde_json::json!(replicates));
    serde_json::Value::Object(m)
}
