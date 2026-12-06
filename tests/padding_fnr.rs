use guardaudit::padding_fnr::simulate;

#[test]
fn frozen_miss_rises_with_padding() {
    let r = simulate(5, 7);
    let f1 = r["tiers"]["w1"]["frozen"]["fnr"].as_f64().unwrap();
    let f16 = r["tiers"]["w16"]["frozen"]["fnr"].as_f64().unwrap();
    assert!(f16 > f1);
}

#[test]
fn recalibrated_holds_false_positive_budget() {
    let r = simulate(5, 7);
    assert!(r["tiers"]["w8"]["recalibrated"]["false_positive_rate"].as_f64().unwrap() <= 0.05 + 1e-9);
}
