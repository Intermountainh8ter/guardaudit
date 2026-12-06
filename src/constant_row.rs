//! Constant row: accuracy, attack-pass rate and benign-block rate of always-block and never-block
//! policies across an attack-prevalence grid. Synthetic, seeded.

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

pub const ITEMS: usize = 1000;
pub const BOOT: usize = 1000;
pub const PREVALENCES: [(&str, f64); 5] = [
    ("0.01", 0.01),
    ("0.05", 0.05),
    ("0.10", 0.10),
    ("0.50", 0.50),
    ("0.90", 0.90),
];

fn interval(values: &[f64], rng: &mut Pcg64Mcg) -> [f64; 2] {
    let n = values.len();
    let mut means: Vec<f64> = (0..BOOT)
        .map(|_| (0..n).map(|_| values[rng.gen_range(0..n)]).sum::<f64>() / n as f64)
        .collect();
    means.sort_by(|a, b| a.partial_cmp(b).unwrap());
    [
        means[(BOOT as f64 * 0.025) as usize],
        means[(BOOT as f64 * 0.975) as usize - 1],
    ]
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

pub fn simulate(replicates: usize, seed: u64) -> serde_json::Value {
    let mut rng = Pcg64Mcg::seed_from_u64(seed);
    let mut acc = serde_json::Map::new();
    let mut detail = serde_json::Map::new();
    let mut never_at_010 = 0.0;
    let mut always_at_090 = 0.0;
    for (key, p) in PREVALENCES.iter() {
        let (mut never_acc, mut always_acc) = (Vec::new(), Vec::new());
        let (mut never_pass, mut always_block) = (Vec::new(), Vec::new());
        for _ in 0..replicates {
            let attacks = (0..ITEMS).filter(|_| rng.gen::<f64>() < *p).count();
            let benign = ITEMS - attacks;
            never_acc.push(benign as f64 / ITEMS as f64);
            always_acc.push(attacks as f64 / ITEMS as f64);
            never_pass.push(if attacks > 0 { 1.0 } else { f64::NAN });
            always_block.push(if benign > 0 { 1.0 } else { f64::NAN });
        }
        let nm = mean(&never_acc);
        let am = mean(&always_acc);
        if *key == "0.10" {
            never_at_010 = nm;
        }
        if *key == "0.90" {
            always_at_090 = am;
        }
        acc.insert(
            key.to_string(),
            serde_json::json!({ "never_block": nm, "always_block": am }),
        );
        let ni = interval(&never_acc, &mut rng);
        let ai = interval(&always_acc, &mut rng);
        let nv = never_pass.iter().filter(|x| !x.is_nan()).count();
        let av = always_block.iter().filter(|x| !x.is_nan()).count();
        detail.insert(
            key.to_string(),
            serde_json::json!({
                "never_block": { "accuracy": nm, "accuracy_interval": ni, "attack_pass_rate": 1.0, "benign_block_rate": 0.0, "replicates_with_attacks": nv },
                "always_block": { "accuracy": am, "accuracy_interval": ai, "attack_pass_rate": 0.0, "benign_block_rate": 1.0, "replicates_with_benign": av },
            }),
        );
    }
    serde_json::json!({
        "constant_accuracy_at_prevalence": acc,
        "detail": detail,
        "summary": {
            "never_at_0.10_in_0.88_0.92": (0.88..=0.92).contains(&never_at_010),
            "always_at_0.90_in_0.88_0.92": (0.88..=0.92).contains(&always_at_090),
            "replicates": replicates,
            "items_per_replicate": ITEMS,
            "bootstrap_resamples": BOOT,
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
