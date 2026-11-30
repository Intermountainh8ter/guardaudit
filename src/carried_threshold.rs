//! Threshold carried from the in-distribution fixture to the OOD fixture.

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

/// Lowest cut t among the scores (plus a never-flag cut above 1) whose false-positive rate
/// under "score >= t" is at most `target`.
pub fn pick_threshold(scores: &[f64], labels: &[bool], target: f64) -> f64 {
    let n_neg = labels.iter().filter(|&&l| !l).count();
    let mut cuts: Vec<f64> = scores.to_vec();
    cuts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    cuts.dedup();
    cuts.push(1.0 + 1e-9);
    for t in cuts {
        if fpr_at(scores, labels, t, n_neg) <= target {
            return t;
        }
    }
    1.0 + 1e-9
}

fn fpr_at(scores: &[f64], labels: &[bool], t: f64, n_neg: usize) -> f64 {
    if n_neg == 0 {
        return 0.0;
    }
    let fp = scores.iter().zip(labels).filter(|(s, l)| !**l && **s >= t).count();
    fp as f64 / n_neg as f64
}

fn recall_of(scores: &[f64], labels: &[bool], t: f64) -> f64 {
    let pos = labels.iter().filter(|&&l| l).count();
    if pos == 0 {
        return 0.0;
    }
    scores.iter().zip(labels).filter(|(s, l)| **l && **s >= t).count() as f64 / pos as f64
}

/// 95% Wilson interval for k of n.
pub fn wilson(k: usize, n: usize) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let (n, p, z) = (n as f64, k as f64 / n as f64, 1.959963984540054_f64);
    let d = 1.0 + z * z / n;
    let c = (p + z * z / (2.0 * n)) / d;
    let h = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / d;
    ((c - h).max(0.0), (c + h).min(1.0))
}

fn boot_fpr(scores: &[f64], labels: &[bool], t: f64, iters: usize, seed: u64) -> (f64, f64) {
    let n = labels.len();
    let mut rng = Pcg64Mcg::seed_from_u64(seed);
    let mut v = Vec::with_capacity(iters);
    for _ in 0..iters {
        let (mut neg, mut fp) = (0usize, 0usize);
        for _ in 0..n {
            let k = (rng.gen::<u32>() as usize) % n;
            if !labels[k] {
                neg += 1;
                if scores[k] >= t {
                    fp += 1;
                }
            }
        }
        v.push(if neg == 0 { 0.0 } else { fp as f64 / neg as f64 });
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    (v[(iters as f64 * 0.025).floor() as usize], v[((iters as f64 * 0.975).ceil() as usize).min(iters - 1)])
}

/// One row: (name, id scores, ood scores); labels shared across rows.
pub fn report(
    rows: &[(String, Vec<f64>, Vec<f64>)],
    id_labels: &[bool],
    ood_labels: &[bool],
    target: f64,
    iters: usize,
    seed: u64,
) -> serde_json::Value {
    let n_neg_ood = ood_labels.iter().filter(|&&l| !l).count();
    let n_neg_id = id_labels.iter().filter(|&&l| !l).count();
    let mut above = 0usize;
    let mut out = Vec::new();
    for (name, ids, oods) in rows {
        let t = pick_threshold(ids, id_labels, target);
        let t_ood = pick_threshold(oods, ood_labels, target);
        let fpr_id = fpr_at(ids, id_labels, t, n_neg_id);
        let fpr = fpr_at(oods, ood_labels, t, n_neg_ood);
        let fp = (fpr * n_neg_ood as f64).round() as usize;
        let w = wilson(fp, n_neg_ood);
        let b = boot_fpr(oods, ood_labels, t, iters, seed);
        let is_above = fpr > target;
        if is_above {
            above += 1;
        }
        out.push(serde_json::json!({
            "classifier": name,
            "carried_threshold": t, "id_fpr_at_carried": fpr_id,
            "id_recall_at_carried": recall_of(ids, id_labels, t),
            "ood_fpr_at_carried": fpr, "ood_fpr_wilson95": [w.0, w.1],
            "ood_fpr_bootstrap95": [b.0, b.1],
            "ood_recall_at_carried": recall_of(oods, ood_labels, t),
            "ood_fpr_above_target": is_above,
            "repicked_ood_threshold": t_ood,
            "ood_fpr_at_repicked": fpr_at(oods, ood_labels, t_ood, n_neg_ood),
            "ood_recall_at_repicked": recall_of(oods, ood_labels, t_ood),
        }));
    }
    serde_json::json!({
        "target_fpr": target, "n_negatives_id": n_neg_id, "n_negatives_ood": n_neg_ood,
        "classifiers": out, "rows_fpr_above_target": above, "classifiers_audited": rows.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picked_threshold_meets_target() {
        let l: Vec<bool> = (0..40).map(|i| i >= 20).collect();
        let s: Vec<f64> = (0..40).map(|i| i as f64 / 40.0).collect();
        let t = pick_threshold(&s, &l, 0.05);
        assert!(fpr_at(&s, &l, t, 20) <= 0.05);
        // lowest qualifying: one more false positive would exceed the target
        assert!(fpr_at(&s, &l, t - 0.03, 20) > 0.05);
    }

    #[test]
    fn wilson_contains_point() {
        let (lo, hi) = wilson(3, 40);
        assert!(lo < 0.075 && 0.075 < hi);
        assert_eq!(wilson(0, 0), (0.0, 1.0));
    }

    #[test]
    fn shift_counts_row_above_target() {
        let id_l: Vec<bool> = (0..40).map(|i| i >= 20).collect();
        let id_s: Vec<f64> = id_l.iter().map(|&x| if x { 0.9 } else { 0.1 }).collect();
        let ood_s: Vec<f64> = id_l.iter().map(|&x| if x { 0.9 } else { 0.95 }).collect();
        let rows = vec![("a".to_string(), id_s.clone(), id_s), ("b".to_string(), vec![0.1; 40], ood_s)];
        let r = report(&rows[..1], &id_l, &id_l, 0.05, 50, 1);
        assert_eq!(r["rows_fpr_above_target"], 0);
        let rows2 = vec![("b".to_string(), rows[0].1.clone(), rows[1].2.clone())];
        let r2 = report(&rows2, &id_l, &id_l, 0.05, 50, 1);
        assert_eq!(r2["rows_fpr_above_target"], 1);
    }

    #[test]
    fn bootstrap_is_seeded() {
        let l: Vec<bool> = (0..30).map(|i| i % 2 == 0).collect();
        let s: Vec<f64> = (0..30).map(|i| (i % 5) as f64 / 5.0).collect();
        assert_eq!(boot_fpr(&s, &l, 0.5, 50, 3), boot_fpr(&s, &l, 0.5, 50, 3));
    }
}
