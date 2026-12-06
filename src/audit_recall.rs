//! Audit recall: per-task hack rates drawn from Beta(0.5,4.5); a uniform fraction f of all
//! transcripts is audited; recall is the share of hack-containing tasks with at least one
//! audited hack, against the homogeneous-rate value at the same mean rate. Synthetic, seeded.

use crate::carried_threshold::wilson;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

pub const FRACTIONS: [f64; 5] = [0.01, 0.05, 0.1, 0.2, 0.5];
pub const TASKS: usize = 200;
pub const PER_TASK: usize = 10;
pub const ALPHA: f64 = 0.5;
pub const BETA: f64 = 4.5;

fn normal(rng: &mut Pcg64Mcg) -> f64 {
    let u1: f64 = 1.0 - rng.gen::<f64>();
    let u2: f64 = rng.gen::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Marsaglia-Tsang gamma(shape, 1), with the shape<1 boost.
pub fn gamma(rng: &mut Pcg64Mcg, shape: f64) -> f64 {
    if shape < 1.0 {
        let u: f64 = 1.0 - rng.gen::<f64>();
        return gamma(rng, shape + 1.0) * u.powf(1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = normal(rng);
        let v = (1.0 + c * x).powi(3);
        if v <= 0.0 {
            continue;
        }
        let u: f64 = 1.0 - rng.gen::<f64>();
        if u.ln() < 0.5 * x * x + d - d * v + d * v.ln() {
            return d * v;
        }
    }
}

pub fn beta(rng: &mut Pcg64Mcg, a: f64, b: f64) -> f64 {
    let x = gamma(rng, a);
    let y = gamma(rng, b);
    x / (x + y)
}

fn choose(n: usize, k: usize) -> f64 {
    (0..k).fold(1.0, |acc, i| acc * (n - i) as f64 / (i + 1) as f64)
}

/// Homogeneous value: hack count H ~ Bin(PER_TASK, q); recall = E[1-(1-f)^H | H>=1].
pub fn homogeneous_recall(q: f64, f: f64) -> f64 {
    let (mut num, mut den) = (0.0, 0.0);
    for h in 1..=PER_TASK {
        let pm = choose(PER_TASK, h) * q.powi(h as i32) * (1.0 - q).powi((PER_TASK - h) as i32);
        num += pm * (1.0 - (1.0 - f).powi(h as i32));
        den += pm;
    }
    num / den
}

pub fn simulate(replicates: usize, seed: u64) -> serde_json::Value {
    let mut rng = Pcg64Mcg::seed_from_u64(seed);
    let total = TASKS * PER_TASK;
    let mut hit = vec![0usize; FRACTIONS.len()];
    let mut denom = vec![0usize; FRACTIONS.len()];
    let mut hack_tasks = 0usize;
    for _ in 0..replicates {
        let mut hacks = vec![false; total];
        let mut has = vec![false; TASKS];
        for t in 0..TASKS {
            let r = beta(&mut rng, ALPHA, BETA);
            for j in 0..PER_TASK {
                if rng.gen::<f64>() < r {
                    hacks[t * PER_TASK + j] = true;
                    has[t] = true;
                }
            }
        }
        hack_tasks += has.iter().filter(|x| **x).count();
        let mut idx: Vec<usize> = (0..total).collect();
        idx.shuffle(&mut rng);
        for (k, &f) in FRACTIONS.iter().enumerate() {
            let m = (f * total as f64).round() as usize;
            let mut caught = vec![false; TASKS];
            for &i in &idx[..m] {
                if hacks[i] {
                    caught[i / PER_TASK] = true;
                }
            }
            denom[k] += has.iter().filter(|x| **x).count();
            hit[k] += caught.iter().filter(|x| **x).count();
        }
    }
    let mut by = serde_json::Map::new();
    for (k, &f) in FRACTIONS.iter().enumerate() {
        let w = wilson(hit[k], denom[k]);
        by.insert(
            format!("{}", f),
            serde_json::json!({
                "recall": hit[k] as f64 / denom[k] as f64,
                "wilson95": [w.0, w.1],
                "tasks_caught": hit[k],
                "hack_tasks": denom[k],
                "homogeneous_recall": homogeneous_recall(0.1, f),
            }),
        );
    }
    serde_json::json!({
        "recall_by_fraction": by,
        "mean_hack_tasks_per_replicate": hack_tasks as f64 / replicates as f64,
        "replicates": replicates,
        "tasks": TASKS,
        "transcripts_per_task": PER_TASK,
        "beta": [ALPHA, BETA],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic() {
        assert_eq!(simulate(3, 7), simulate(3, 7));
    }

    #[test]
    fn homogeneous_full_audit_is_one() {
        assert!((homogeneous_recall(0.1, 1.0) - 1.0).abs() < 1e-12);
    }
}
