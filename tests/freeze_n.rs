use guardaudit::freeze_n::simulate;

#[test]
fn small_n_exceeds_more_than_large_n() {
    let r = simulate(200, 7);
    let s = &r["exceed_share_1p5x_by_n"];
    assert!(s["50"].as_f64().unwrap() > s["2000"].as_f64().unwrap());
}

#[test]
fn shares_are_probabilities() {
    let r = simulate(20, 7);
    for (_, v) in r["exceed_share_budget_by_n"].as_object().unwrap() {
        let x = v.as_f64().unwrap();
        assert!((0.0..=1.0).contains(&x));
    }
}
