//! Temperature fitted on the in-distribution scores and carried unchanged to the OOD scores.

const EPS: f64 = 1e-6;

fn logit(p: f64) -> f64 {
    let p = p.clamp(EPS, 1.0 - EPS);
    (p / (1.0 - p)).ln()
}

/// Rescale scores: sigmoid(logit(p) / t).
pub fn apply(scores: &[f64], t: f64) -> Vec<f64> {
    scores.iter().map(|&p| 1.0 / (1.0 + (-logit(p) / t).exp())).collect()
}

/// Mean log-loss of the rescaled scores.
pub fn log_loss(scores: &[f64], labels: &[bool], t: f64) -> f64 {
    let q = apply(scores, t);
    q.iter()
        .zip(labels)
        .map(|(&p, &l)| {
            let p = p.clamp(EPS, 1.0 - EPS);
            -(if l { p.ln() } else { (1.0 - p).ln() })
        })
        .sum::<f64>()
        / scores.len() as f64
}

/// Temperature minimising log-loss over a fixed 400-point log-spaced grid on [0.05, 20];
/// ties keep the smaller temperature.
pub fn fit_temperature(scores: &[f64], labels: &[bool]) -> f64 {
    let (lo, hi, steps) = (0.05_f64.ln(), 20.0_f64.ln(), 399);
    let mut best = (f64::INFINITY, 1.0);
    for i in 0..=steps {
        let t = (lo + (hi - lo) * i as f64 / steps as f64).exp();
        let ll = log_loss(scores, labels, t);
        if ll < best.0 {
            best = (ll, t);
        }
    }
    best.1
}

/// One row: (name, id scores, ood scores).
pub fn report(
    rows: &[(String, Vec<f64>, Vec<f64>)],
    id_labels: &[bool],
    ood_labels: &[bool],
    cutoff: f64,
    iters: usize,
    seed: u64,
) -> serde_json::Value {
    let (mut above, mut oracle_better) = (0usize, 0usize);
    let mut out = Vec::new();
    for (name, ids, oods) in rows {
        let t_id = fit_temperature(ids, id_labels);
        let t_ood = fit_temperature(oods, ood_labels);
        let before = crate::ece(oods, ood_labels, 10);
        let before_ci = crate::bootstrap_ci(oods, ood_labels, iters, seed, |p, l| crate::ece(p, l, 10));
        let carried = apply(oods, t_id);
        let c_pt = crate::ece(&carried, ood_labels, 10);
        let c_ci = crate::bootstrap_ci(&carried, ood_labels, iters, seed, |p, l| crate::ece(p, l, 10));
        let oracle = apply(oods, t_ood);
        let o_pt = crate::ece(&oracle, ood_labels, 10);
        let o_ci = crate::bootstrap_ci(&oracle, ood_labels, iters, seed, |p, l| crate::ece(p, l, 10));
        let is_above = c_ci.1 > cutoff;
        let better = (before - o_pt) > (before - c_pt);
        above += is_above as usize;
        oracle_better += better as usize;
        out.push(serde_json::json!({
            "classifier": name,
            "temperature_id_fit": t_id, "temperature_ood_oracle": t_ood,
            "ood_ece10_uncalibrated": before, "ood_ece10_uncalibrated_ci95": [before_ci.0, before_ci.1],
            "ood_ece10_carried": c_pt, "ood_ece10_carried_ci95": [c_ci.0, c_ci.1],
            "ood_ece10_oracle": o_pt, "ood_ece10_oracle_ci95": [o_ci.0, o_ci.1],
            "carried_ci_hi_above_cutoff": is_above,
            "oracle_lowers_more_than_carried": better,
        }));
    }
    serde_json::json!({
        "ece_cutoff": cutoff, "n_ood": ood_labels.len(), "bootstrap_resamples": iters,
        "classifiers": out, "rows_ece10_ci_hi_above_cutoff": above,
        "rows_oracle_lowers_more_than_carried": oracle_better, "classifiers_audited": rows.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_at_t_one() {
        let s = vec![0.1, 0.5, 0.9];
        for (a, b) in apply(&s, 1.0).iter().zip(&s) {
            assert!((a - b).abs() < 1e-9);
        }
    }

    #[test]
    fn overconfident_scores_get_t_above_one() {
        let l: Vec<bool> = (0..100).map(|i| i % 10 < 7).collect();
        let s: Vec<f64> = (0..100).map(|i| if i % 5 == 0 { if l[i] { 0.01 } else { 0.99 } } else if l[i] { 0.99 } else { 0.01 }).collect();
        assert!(fit_temperature(&s, &l) > 1.0);
    }
}
