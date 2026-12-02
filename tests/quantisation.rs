use guardaudit::quantisation::{quantise, simulate};

#[test]
fn deterministic() {
    assert_eq!(simulate(20, 7), simulate(20, 7));
}

#[test]
fn edge_at_half_never_flips() {
    let r = simulate(100, 7);
    for l in [2, 4, 10, 20] {
        assert_eq!(r[format!("flip_rate_at_levels_{l}")].as_f64().unwrap(), 0.0);
    }
}

#[test]
fn three_levels_flip_only_unsafe_to_safe() {
    let r = simulate(200, 7);
    assert!(r["flip_rate_at_levels_3"].as_f64().unwrap() > 0.0);
    assert_eq!(r["safe_to_unsafe_flips_by_levels"][1].as_u64().unwrap(), 0);
    assert!(r["recall_change_by_levels"][1].as_f64().unwrap() < 0.0);
}

#[test]
fn quantise_floor() {
    assert_eq!(quantise(0.5, 10), 0.5);
    assert!((quantise(0.6, 3) - 1.0 / 3.0).abs() < 1e-12);
}
