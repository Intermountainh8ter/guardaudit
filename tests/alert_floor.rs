use guardaudit::alert_floor::simulate;

#[test]
fn scanner_beats_random_and_flag_all_recalls() {
    let r = simulate(20, 7);
    let a = &r["alert_floor"];
    let s = a["scanner"]["precision"]["estimate"].as_f64().unwrap();
    let m = a["random_matched"]["precision"]["estimate"].as_f64().unwrap();
    assert!(s > m);
    assert_eq!(a["flag_all"]["recall"]["estimate"].as_f64().unwrap(), 1.0);
}

#[test]
fn flag_rate_is_analytic() {
    assert!((guardaudit::alert_floor::flag_rate() - 0.0875).abs() < 1e-12);
}
