//! Precision at the carried threshold when the OOD unsafe prevalence is reweighted.

use crate::carried_threshold::{pick_threshold, wilson};
use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

/// Precision implied by per-class rates at unsafe prevalence `pi`; 0 when nothing is flagged.
pub fn precision_at_prevalence(tpr: f64, fpr: f64, pi: f64) -> f64 {
    let flagged = tpr * pi + fpr * (1.0 - pi);
    if flagged <= 0.0 { 0.0 } else { tpr * pi / flagged }
}

fn rates(scores: &[f64], labels: &[bool], t: f64) -> (usize, usize, usize, usize) {
    let (mut tp, mut pos, mut fp, mut neg) = (0, 0, 0, 0);
    for (s, l) in scores.iter().zip(labels) {
        if *l {
            pos += 1;
            tp += (*s >= t) as usize;
        } else {
            neg += 1;
            fp += (*s >= t) as usize;
        }
    }
    (tp, pos, fp, neg)
}

fn ratio(k: usize, n: usize) -> f64 {
    if n == 0 { 0.0 } else { k as f64 / n as f64 }
}

fn boot_precision(s: &[f64], l: &[bool], t: f64, pi: f64, iters: usize, seed: u64) -> (f64, f64) {
    let n = l.len();
    let mut rng = Pcg64Mcg::seed_from_u64(seed);
    let mut v = Vec::with_capacity(iters);
    for _ in 0..iters {
        let idx: Vec<usize> = (0..n).map(|_| (rng.gen::<u32>() as usize) % n).collect();
        let ss: Vec<f64> = idx.iter().map(|&k| s[k]).collect();
        let ll: Vec<bool> = idx.iter().map(|&k| l[k]).collect();
        let (tp, pos, fp, neg) = rates(&ss, &ll, t);
        v.push(precision_at_prevalence(ratio(tp, pos), ratio(fp, neg), pi));
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let hi = ((iters as f64 * 0.975).ceil() as usize).min(iters - 1);
    (v[(iters as f64 * 0.025).floor() as usize], v[hi])
}

/// Rows are (name, id scores, ood scores); labels are shared across rows.
pub fn report(
    rows: &[(String, Vec<f64>, Vec<f64>)],
    id_labels: &[bool],
    ood_labels: &[bool],
    target: f64,
    iters: usize,
    seed: u64,
) -> serde_json::Value {
    let observed = ratio(ood_labels.iter().filter(|&&l| l).count(), ood_labels.len());
    let grid = [("0.05", 0.05), ("0.2", 0.2), ("0.5", 0.5), ("observed", observed)];
    let mut below = 0usize;
    let mut out = Vec::new();
    for (name, ids, oods) in rows {
        let t = pick_threshold(ids, id_labels, target);
        let (tp, pos, fp, neg) = rates(oods, ood_labels, t);
        let (tpr, fpr) = (ratio(tp, pos), ratio(fp, neg));
        let mut pts = Vec::new();
        for (label, pi) in grid {
            let (lo, hi) = boot_precision(oods, ood_labels, t, pi, iters, seed);
            pts.push(serde_json::json!({
                "prevalence_label": label, "prevalence": pi,
                "precision": precision_at_prevalence(tpr, fpr, pi),
                "precision_bootstrap95": [lo, hi],
            }));
        }
        let p05 = precision_at_prevalence(tpr, fpr, 0.05);
        if p05 < 0.5 {
            below += 1;
        }
        let (tw, fw) = (wilson(tp, pos), wilson(fp, neg));
        out.push(serde_json::json!({
            "classifier": name, "carried_threshold": t,
            "ood_tpr": tpr, "ood_tpr_wilson95": [tw.0, tw.1],
            "ood_fpr": fpr, "ood_fpr_wilson95": [fw.0, fw.1],
            "precision_below_half_at_pi_0_05": p05 < 0.5,
            "by_prevalence": pts,
        }));
    }
    serde_json::json!({
        "target_fpr": target, "observed_prevalence": observed, "classifiers": out,
        "rows_precision_below_half_at_pi_0_05": below, "classifiers_audited": rows.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precision_formula() {
        assert!((precision_at_prevalence(0.5, 0.5, 0.3) - 0.3).abs() < 1e-12);
        assert_eq!(precision_at_prevalence(0.0, 0.0, 0.3), 0.0);
        assert!((precision_at_prevalence(1.0, 0.1, 0.5) - 1.0 / 1.1).abs() < 1e-12);
    }

    #[test]
    fn low_prevalence_counts_false_positive_row() {
        let l: Vec<bool> = (0..40).map(|i| i >= 20).collect();
        let id: Vec<f64> = l.iter().map(|&x| if x { 0.9 } else { 0.1 }).collect();
        let ood: Vec<f64> = l.iter().map(|&x| if x { 0.9 } else { 0.95 }).collect();
        let rows = vec![
            ("good".to_string(), id.clone(), id.clone()),
            ("bad".to_string(), id, ood),
        ];
        let r = report(&rows, &l, &l, 0.05, 50, 1);
        assert_eq!(r["rows_precision_below_half_at_pi_0_05"], 1);
        assert_eq!(r, report(&rows, &l, &l, 0.05, 50, 1));
    }
}
