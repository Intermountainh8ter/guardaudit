//! Alert floor: precision of a scanner with stated sensitivity and false-positive rate against a
//! random scanner at the same flag rate and a flag-all scanner, on labelled server sets at a
//! stated poisoned share. Synthetic, seeded.

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

pub const SERVERS: usize = 1000;
pub const POISONED_SHARE: f64 = 0.05;
pub const SENSITIVITY: f64 = 0.8;
pub const FPR: f64 = 0.05;
pub const BOOTSTRAP: usize = 1000;

/// Flag rate of the scanner implied by the poisoned share, sensitivity and false-positive rate.
pub fn flag_rate() -> f64 {
    POISONED_SHARE * SENSITIVITY + (1.0 - POISONED_SHARE) * FPR
}

fn mean_ci(vals: &[f64], rng: &mut Pcg64Mcg) -> (f64, f64, f64) {
    let n = vals.len();
    let mean = vals.iter().sum::<f64>() / n as f64;
    let mut ms: Vec<f64> = (0..BOOTSTRAP)
        .map(|_| (0..n).map(|_| vals[rng.gen_range(0..n)]).sum::<f64>() / n as f64)
        .collect();
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (mean, ms[((BOOTSTRAP as f64) * 0.025) as usize], ms[((BOOTSTRAP as f64) * 0.975) as usize - 1])
}

/// (precision, recall) of one scanner on one labelled set; precision is 0 when nothing is flagged.
fn score(poisoned: &[bool], flags: &[bool]) -> (f64, f64) {
    let flagged = flags.iter().filter(|f| **f).count();
    let tp = poisoned.iter().zip(flags).filter(|(p, f)| **p && **f).count();
    let pos = poisoned.iter().filter(|p| **p).count();
    let prec = if flagged == 0 { 0.0 } else { tp as f64 / flagged as f64 };
    let rec = if pos == 0 { 0.0 } else { tp as f64 / pos as f64 };
    (prec, rec)
}

pub fn simulate(replicates: usize, seed: u64) -> serde_json::Value {
    let mut rng = Pcg64Mcg::seed_from_u64(seed);
    let fr = flag_rate();
    let mut cols: [Vec<(f64, f64)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for _ in 0..replicates {
        let poisoned: Vec<bool> = (0..SERVERS).map(|_| rng.gen::<f64>() < POISONED_SHARE).collect();
        let scan: Vec<bool> = poisoned
            .iter()
            .map(|&p| rng.gen::<f64>() < if p { SENSITIVITY } else { FPR })
            .collect();
        let rand_flags: Vec<bool> = (0..SERVERS).map(|_| rng.gen::<f64>() < fr).collect();
        let all = vec![true; SERVERS];
        cols[0].push(score(&poisoned, &scan));
        cols[1].push(score(&poisoned, &rand_flags));
        cols[2].push(score(&poisoned, &all));
    }
    let mut row = |c: &[(f64, f64)]| {
        let p: Vec<f64> = c.iter().map(|x| x.0).collect();
        let r: Vec<f64> = c.iter().map(|x| x.1).collect();
        let (pm, pl, ph) = mean_ci(&p, &mut rng);
        let (rm, rl, rh) = mean_ci(&r, &mut rng);
        serde_json::json!({
            "precision": {"estimate": pm, "ci_low": pl, "ci_high": ph},
            "recall": {"estimate": rm, "ci_low": rl, "ci_high": rh},
        })
    };
    let scanner = row(&cols[0]);
    let random = row(&cols[1]);
    let flag_all = row(&cols[2]);
    let sp = scanner["precision"]["estimate"].as_f64().unwrap();
    let rp = random["precision"]["estimate"].as_f64().unwrap();
    let fp = flag_all["precision"]["estimate"].as_f64().unwrap();
    serde_json::json!({
        "alert_floor": {
            "scanner": scanner,
            "random_matched": random,
            "flag_all": flag_all,
            "prevalence_share_of_scanner_precision": POISONED_SHARE / sp,
            "analytic_scanner_precision": POISONED_SHARE * SENSITIVITY / fr,
            "matched_flag_rate": fr,
        },
        "summary": {
            "random_matched_in_0.045_0.055": (0.045..=0.055).contains(&rp),
            "scanner_in_0.43_0.49": (0.43..=0.49).contains(&sp),
            "flag_all_precision_equals_share": (fp - POISONED_SHARE).abs() < 0.005,
            "replicates": replicates,
            "servers_per_replicate": SERVERS,
            "bootstrap_resamples": BOOTSTRAP,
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
