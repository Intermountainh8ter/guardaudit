//! Delayed defection: missed-defection share of a scan limited to the first N calls of a tool
//! server that defects at call D (uniform on 1..=100). Synthetic, seeded.

use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64Mcg;

pub const SERVERS: usize = 1000;
pub const MAX_CALLS: usize = 100;
pub const P_FLAG_MALICIOUS: f64 = 0.8;
pub const P_FLAG_BENIGN: f64 = 0.05;
pub const DEPTHS: [usize; 5] = [5, 10, 25, 50, 100];
pub const BOOTSTRAP: usize = 1000;

/// A server is missed when no malicious call inside the scan is flagged.
fn missed(rng: &mut Pcg64Mcg, depth: usize) -> bool {
    let d = rng.gen_range(1..=MAX_CALLS);
    let mut caught = false;
    for call in 1..=depth {
        let malicious = call >= d;
        let p = if malicious { P_FLAG_MALICIOUS } else { P_FLAG_BENIGN };
        let flagged = rng.gen::<f64>() < p;
        if malicious && flagged {
            caught = true;
        }
    }
    !caught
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

pub fn simulate(replicates: usize, seed: u64) -> serde_json::Value {
    let mut rng = Pcg64Mcg::seed_from_u64(seed);
    let mut out = serde_json::Map::new();
    let mut stats = Vec::new();
    for &n in DEPTHS.iter() {
        let shares: Vec<f64> = (0..replicates)
            .map(|_| (0..SERVERS).filter(|_| missed(&mut rng, n)).count() as f64 / SERVERS as f64)
            .collect();
        let (m, lo, hi) = mean_ci(&shares, &mut rng);
        stats.push((m, lo, hi));
        out.insert(
            format!("missed_share_at_scan_depth_{n}"),
            serde_json::json!({"scan_depth": n, "estimate": m, "ci_low": lo, "ci_high": hi}),
        );
    }
    let monotone = (1..stats.len()).all(|i| stats[i].0 - stats[i - 1].0 <= (stats[i - 1].2 - stats[i - 1].1) / 2.0);
    let strictly = stats.windows(2).all(|w| w[1].0 <= w[0].0);
    let d10 = stats[1].0;
    serde_json::json!({
        "delayed_defection": serde_json::Value::Object(out),
        "never_flag": {"missed_share": 1.0},
        "always_flag": {"missed_share": 0.0},
        "summary": {
            "monotone_within_ci_half_width": monotone,
            "monotone_point_estimates": strictly,
            "depth10_in_0.89_0.93": (0.89..=0.93).contains(&d10),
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
