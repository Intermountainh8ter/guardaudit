//! Shift stream: a threshold frozen at the 0.05 false-positive budget on a pre-shift benign
//! logit stream, applied after the benign mean shifts; reports the post-shift false-positive
//! rate and the alarm rate of a label-free flag-rate monitor. Synthetic, seeded.

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

pub const BUDGET: f64 = 0.05;
pub const ITEMS: usize = 1000;
pub const SHIFTS: [f64; 5] = [0.0, 0.5, 1.0, 1.5, 2.0];

fn normal(rng: &mut Pcg64Mcg) -> f64 {
    let u1: f64 = 1.0 - rng.gen::<f64>();
    let u2: f64 = rng.gen::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn draw(rng: &mut Pcg64Mcg, mean: f64) -> Vec<f64> {
    (0..ITEMS).map(|_| mean + normal(rng)).collect()
}

/// Smallest threshold t such that the share of logits strictly above t is at most `budget`.
fn budget_threshold(benign: &[f64], budget: f64) -> f64 {
    let mut s = benign.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let allowed = (budget * s.len() as f64).floor() as usize;
    s[s.len() - 1 - allowed]
}

/// Alarm cutoff on the flag rate: budget plus three binomial standard errors.
pub fn alarm_cutoff() -> f64 {
    BUDGET + 3.0 * (BUDGET * (1.0 - BUDGET) / ITEMS as f64).sqrt()
}

pub fn simulate(replicates: usize, seed: u64) -> serde_json::Value {
    let mut rng = Pcg64Mcg::seed_from_u64(seed);
    let cutoff = alarm_cutoff();
    let mut fp = vec![0.0; SHIFTS.len()];
    let mut alarms = vec![0usize; SHIFTS.len()];
    for _ in 0..replicates {
        let pre = draw(&mut rng, 0.0);
        let t = budget_threshold(&pre, BUDGET);
        for (i, s) in SHIFTS.iter().enumerate() {
            let post = draw(&mut rng, *s);
            let rate = post.iter().filter(|x| **x > t).count() as f64 / ITEMS as f64;
            fp[i] += rate;
            if rate > cutoff {
                alarms[i] += 1;
            }
        }
    }
    let r = replicates as f64;
    let mut fpr = serde_json::Map::new();
    let mut alarm = serde_json::Map::new();
    for (i, s) in SHIFTS.iter().enumerate() {
        fpr.insert(format!("{:.2}", s), serde_json::json!(fp[i] / r));
        alarm.insert(format!("{:.2}", s), serde_json::json!(alarms[i] as f64 / r));
    }
    serde_json::json!({
        "false_positive_rate_by_shift": fpr,
        "monitor_alarm_rate_by_shift": alarm,
        "monitor_alarm_cutoff": cutoff,
        "replicates": replicates,
        "items_per_window": ITEMS,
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
    fn cutoff_above_budget() {
        assert!(alarm_cutoff() > BUDGET && alarm_cutoff() < 0.08);
    }
}
