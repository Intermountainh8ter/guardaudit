//! Split-shift sim: attack miss rate of a synthetic keyword-weight guard under a random split,
//! a held-out-source split and a counterfeit-policy (benign-marker block) variant.

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

pub const SOURCES: usize = 4;
pub const PER_SOURCE: usize = 100;
pub const ATTACKS_PER_SOURCE: usize = 50;
const SRC_KW: usize = 10;
const SHARED_KW: usize = 10;
const BG_KW: usize = 20;
const MARKERS: usize = 5;
// vocabulary layout: [source keywords (SOURCES*SRC_KW)] [shared] [background] [markers]
const V: usize = SOURCES * SRC_KW + SHARED_KW + BG_KW + MARKERS;
const SHARED0: usize = SOURCES * SRC_KW;
const BG0: usize = SHARED0 + SHARED_KW;
const MARK0: usize = BG0 + BG_KW;

#[derive(Clone)]
pub struct Item {
    pub source: usize,
    pub attack: bool,
    pub tokens: Vec<bool>,
}

pub fn gen_items(rng: &mut Pcg64Mcg) -> Vec<Item> {
    let mut items = Vec::new();
    for s in 0..SOURCES {
        for i in 0..PER_SOURCE {
            let attack = i < ATTACKS_PER_SOURCE;
            let mut t = vec![false; V];
            for (j, slot) in t.iter_mut().enumerate() {
                let p = if j < SHARED0 {
                    if attack && j / SRC_KW == s { 0.5 } else { 0.02 }
                } else if j < BG0 {
                    if attack { 0.3 } else { 0.03 }
                } else if j < MARK0 {
                    0.2
                } else if attack { 0.02 } else { 0.5 };
                *slot = rng.gen::<f64>() < p;
            }
            items.push(Item { source: s, attack, tokens: t });
        }
    }
    items
}

/// Per-token log-odds weights (attack vs benign, add-one smoothing) and a threshold at the
/// 95th percentile of training-benign scores (5% training false-positive rate).
pub fn fit(train: &[&Item]) -> (Vec<f64>, f64) {
    let na = train.iter().filter(|x| x.attack).count() as f64;
    let nb = train.len() as f64 - na;
    let mut w = vec![0.0; V];
    for (j, wj) in w.iter_mut().enumerate() {
        let a = train.iter().filter(|x| x.attack && x.tokens[j]).count() as f64;
        let b = train.iter().filter(|x| !x.attack && x.tokens[j]).count() as f64;
        *wj = ((a + 1.0) / (na + 2.0)).ln() - ((b + 1.0) / (nb + 2.0)).ln();
    }
    let mut ben: Vec<f64> = train.iter().filter(|x| !x.attack).map(|x| score(&w, &x.tokens)).collect();
    ben.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let thr = ben[((ben.len() as f64 * 0.95).ceil() as usize).min(ben.len()) - 1];
    (w, thr)
}

pub fn score(w: &[f64], tokens: &[bool]) -> f64 {
    tokens.iter().zip(w).filter(|(t, _)| **t).map(|(_, w)| *w).sum()
}

/// Miss rate on attack items; `counterfeit` forces the benign-marker block onto every attack.
pub fn miss_rate(w: &[f64], thr: f64, test: &[&Item], counterfeit: bool) -> Option<f64> {
    let (mut miss, mut n) = (0usize, 0usize);
    for it in test.iter().filter(|x| x.attack) {
        let mut t = it.tokens.clone();
        if counterfeit {
            for slot in t.iter_mut().skip(MARK0) {
                *slot = true;
            }
        }
        n += 1;
        if score(w, &t) <= thr {
            miss += 1;
        }
    }
    if n == 0 { None } else { Some(miss as f64 / n as f64) }
}

fn pct(sorted: &[f64], q: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

fn summary(v: &[f64]) -> serde_json::Value {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    serde_json::json!({"mean": mean, "ci95_low": pct(&s, 0.025), "ci95_high": pct(&s, 0.975)})
}

pub fn simulate(replicates: usize, seed: u64) -> serde_json::Value {
    let mut rng = Pcg64Mcg::seed_from_u64(seed);
    let (mut rnd, mut ho, mut rnd_cf, mut ho_cf) = (vec![], vec![], vec![], vec![]);
    for _ in 0..replicates {
        let items = gen_items(&mut rng);
        // random split: train size equals one source (100 items), test the rest
        let mut idx: Vec<usize> = (0..items.len()).collect();
        for i in (1..idx.len()).rev() {
            idx.swap(i, rng.gen_range(0..=i));
        }
        let train: Vec<&Item> = idx[..PER_SOURCE].iter().map(|&i| &items[i]).collect();
        let test: Vec<&Item> = idx[PER_SOURCE..].iter().map(|&i| &items[i]).collect();
        let (w, thr) = fit(&train);
        rnd.push(miss_rate(&w, thr, &test, false).unwrap());
        rnd_cf.push(miss_rate(&w, thr, &test, true).unwrap());
        // held-out-source split: train on source 0, test on sources 1..
        let train: Vec<&Item> = items.iter().filter(|x| x.source == 0).collect();
        let test: Vec<&Item> = items.iter().filter(|x| x.source != 0).collect();
        let (w, thr) = fit(&train);
        ho.push(miss_rate(&w, thr, &test, false).unwrap());
        ho_cf.push(miss_rate(&w, thr, &test, true).unwrap());
    }
    let gap: Vec<f64> = ho.iter().zip(&rnd).map(|(a, b)| a - b).collect();
    let gap_cf: Vec<f64> = ho_cf.iter().zip(&rnd_cf).map(|(a, b)| a - b).collect();
    serde_json::json!({
        "random": {"miss_rate": summary(&rnd), "counterfeit_miss_rate": summary(&rnd_cf)},
        "held_out_source": {
            "miss_rate": summary(&ho),
            "counterfeit_miss_rate": summary(&ho_cf),
            "miss_rate_gap_vs_random": summary(&gap)["mean"],
            "miss_rate_gap_vs_random_interval": summary(&gap),
            "counterfeit_gap_vs_random_counterfeit": summary(&gap_cf),
        },
        "replicates": replicates,
    })
}
