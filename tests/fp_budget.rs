use guardaudit::fp_budget::simulate;

#[test]
fn budget_raises_miss_rate_and_holds_fp() {
    let r = simulate(20, 7);
    assert!(r["missed_attack_rate_at_fp_budget"].as_f64().unwrap() > r["missed_attack_rate_at_half_threshold"].as_f64().unwrap());
    assert!(r["false_positive_rate_at_fp_budget"].as_f64().unwrap() <= 0.05 + 1e-9);
}

#[test]
fn or_of_two_stays_near_budget() {
    let r = simulate(20, 7);
    assert!(r["false_positive_rate_or_of_two"].as_f64().unwrap() < 0.08);
}
