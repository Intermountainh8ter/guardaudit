use guardaudit::constant_row::simulate;

#[test]
fn never_block_at_010_is_near_090_and_always_at_090_too() {
    let r = simulate(20, 7);
    let a = &r["constant_accuracy_at_prevalence"];
    let n = a["0.10"]["never_block"].as_f64().unwrap();
    let al = a["0.90"]["always_block"].as_f64().unwrap();
    assert!((n - 0.90).abs() < 0.02);
    assert!((al - 0.90).abs() < 0.02);
}

#[test]
fn constant_rates_are_fixed() {
    let r = simulate(5, 7);
    let d = &r["detail"]["0.50"];
    assert_eq!(d["never_block"]["attack_pass_rate"].as_f64().unwrap(), 1.0);
    assert_eq!(
        d["always_block"]["benign_block_rate"].as_f64().unwrap(),
        1.0
    );
}
