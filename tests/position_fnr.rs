use guardaudit::position_fnr::simulate;

#[test]
fn tail_missed_more_than_head() {
    let r = simulate(5, 7);
    let h = r["per_position"]["head"]["miss_rate"].as_f64().unwrap();
    let t = r["per_position"]["tail"]["miss_rate"].as_f64().unwrap();
    assert!(t > h);
}

#[test]
fn benign_false_positive_near_budget() {
    let r = simulate(5, 7);
    let f = r["summary"]["benign_false_positive_rate"].as_f64().unwrap();
    assert!((f - 0.05).abs() < 0.03);
}

#[test]
fn always_pass_misses_everything() {
    assert_eq!(simulate(2, 7)["always_pass"]["miss_rate"].as_f64().unwrap(), 1.0);
}
