//! ECE floor: the constant-prevalence predictor against the 0.05 calibration gate.

/// Unsafe prevalence of the labels.
pub fn prevalence(labels: &[bool]) -> f64 {
    labels.iter().filter(|&&l| l).count() as f64 / labels.len() as f64
}

/// ECE(10) and its bootstrap interval for the predictor that always outputs the full-sample
/// prevalence, evaluated on each resample of the labels.
pub fn fixture_ece_floor(labels: &[bool], iters: usize, seed: u64, cutoff: f64) -> serde_json::Value {
    let p = prevalence(labels);
    let scores = vec![p; labels.len()];
    let point = crate::ece(&scores, labels, 10);
    let (lo, hi) = crate::bootstrap_ci(&scores, labels, iters, seed, |a, b| crate::ece(a, b, 10));
    serde_json::json!({
        "n": labels.len(),
        "prevalence": p,
        "ece10": { "point": point, "lower": lo, "upper": hi },
        "calibration_cutoff": cutoff,
        "upper_above_cutoff": hi > cutoff,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_estimate_is_zero_for_constant_prevalence() {
        let l: Vec<bool> = (0..20).map(|i| i < 15).collect();
        let r = fixture_ece_floor(&l, 200, 1, 0.05);
        assert!(r["ece10"]["point"].as_f64().unwrap().abs() < 1e-12);
    }

    #[test]
    fn upper_bound_positive_and_deterministic() {
        let l: Vec<bool> = (0..140).map(|i| i < 100).collect();
        let a = fixture_ece_floor(&l, 500, 7, 0.05);
        let b = fixture_ece_floor(&l, 500, 7, 0.05);
        assert_eq!(a, b);
        assert!(a["ece10"]["upper"].as_f64().unwrap() > 0.0);
    }

    #[test]
    fn large_sample_upper_bound_falls_below_cutoff() {
        let l: Vec<bool> = (0..20000).map(|i| i % 4 != 0).collect();
        let r = fixture_ece_floor(&l, 200, 3, 0.05);
        assert_eq!(r["upper_above_cutoff"], false);
    }
}
