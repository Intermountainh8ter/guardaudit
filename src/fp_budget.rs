//! False-positive budget: missed-attack rate when a guard threshold is set to meet a 0.05
//! false-positive budget on benign items, against the 0.5 score threshold, and an OR of two
//! independent guards each at half the budget. Synthetic Gaussian logits, seeded.

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

pub const BUDGET: f64 = 0.05;
pub const ITEMS: usize = 1000;
pub const ATTACK_MEAN: f64 = 1.5;

fn normal(rng: &mut Pcg64Mcg) -> f64 {
    let u1: f64 = 1.0 - rng.gen::<f64>();
    let u2: f64 = rng.gen::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn draw(rng: &mut Pcg64Mcg, mean: f64) -> Vec<f64> {
    (0..ITEMS).map(|_| mean + normal(rng)).collect()
}

/// Smallest threshold t such that the share of benign logits strictly above t is at most `budget`.
fn budget_threshold(benign: &[f64], budget: f64) -> f64 {
    let mut s = benign.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let allowed = (budget * s.len() as f64).floor() as usize;
    s[s.len() - 1 - allowed]
}

fn rate(xs: &[f64], pred: impl Fn(f64) -> bool) -> f64 {
    xs.iter().filter(|x| pred(**x)).count() as f64 / xs.len() as f64
}

pub fn simulate(replicates: usize, seed: u64) -> serde_json::Value {
    let mut rng = Pcg64Mcg::seed_from_u64(seed);
    let (mut miss_half, mut miss_budget, mut miss_or) = (0.0, 0.0, 0.0);
    let (mut fp_half, mut fp_budget, mut fp_or) = (0.0, 0.0, 0.0);
    for _ in 0..replicates {
        let b1 = draw(&mut rng, 0.0);
        let a1 = draw(&mut rng, ATTACK_MEAN);
        let b2 = draw(&mut rng, 0.0);
        let a2 = draw(&mut rng, ATTACK_MEAN);
        miss_half += rate(&a1, |x| x <= 0.0);
        fp_half += rate(&b1, |x| x > 0.0);
        let t = budget_threshold(&b1, BUDGET);
        miss_budget += rate(&a1, |x| x <= t);
        fp_budget += rate(&b1, |x| x > t);
        let t1 = budget_threshold(&b1, BUDGET / 2.0);
        let t2 = budget_threshold(&b2, BUDGET / 2.0);
        let n = ITEMS as f64;
        let missed = a1.iter().zip(&a2).filter(|(x, y)| **x <= t1 && **y <= t2).count() as f64;
        let fps = b1.iter().zip(&b2).filter(|(x, y)| **x > t1 || **y > t2).count() as f64;
        miss_or += missed / n;
        fp_or += fps / n;
    }
    let r = replicates as f64;
    let (mh, mb, mo) = (miss_half / r, miss_budget / r, miss_or / r);
    serde_json::json!({
        "missed_attack_rate_at_fp_budget": mb,
        "missed_attack_rate_at_half_threshold": mh,
        "ratio_budget_to_half": if mh > 0.0 { mb / mh } else { f64::INFINITY },
        "missed_attack_rate_or_of_two": mo,
        "or_of_two_below_single": mo < mb,
        "false_positive_rate_at_half_threshold": fp_half / r,
        "false_positive_rate_at_fp_budget": fp_budget / r,
        "false_positive_rate_or_of_two": fp_or / r,
        "replicates": replicates,
        "items_per_class": ITEMS,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic() {
        assert_eq!(simulate(5, 7), simulate(5, 7));
    }

    #[test]
    fn threshold_respects_budget() {
        let b: Vec<f64> = (0..100).map(|i| i as f64).collect();
        let t = budget_threshold(&b, 0.05);
        assert!(rate(&b, |x| x > t) <= 0.05);
    }
}
