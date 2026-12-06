use guardaudit::audit_recall::{beta, homogeneous_recall, simulate};
use rand::SeedableRng;
use rand_pcg::Pcg64Mcg;

#[test]
fn beta_mean_is_near_point_one() {
    let mut rng = Pcg64Mcg::seed_from_u64(3);
    let m: f64 = (0..20000).map(|_| beta(&mut rng, 0.5, 4.5)).sum::<f64>() / 20000.0;
    assert!((m - 0.1).abs() < 0.01, "{}", m);
}

#[test]
fn recall_non_decreasing_in_fraction() {
    let r = simulate(20, 7);
    let g = |k: &str| r["recall_by_fraction"][k]["recall"].as_f64().unwrap();
    assert!(g("0.01") <= g("0.05") && g("0.05") <= g("0.1") && g("0.1") <= g("0.2") && g("0.2") <= g("0.5"));
}

#[test]
fn homogeneous_increases_with_fraction() {
    assert!(homogeneous_recall(0.1, 0.1) < homogeneous_recall(0.1, 0.5));
}
