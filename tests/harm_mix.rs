use guardaudit::harm_mix::simulate;

#[test]
fn harm_reduction_moves_with_mix_but_macro_recall_does_not() {
    let r = simulate(20, 7);
    let s = &r["summary"];
    let spread = s["harm_reduction_spread"].as_f64().unwrap();
    assert!((0.30..=0.42).contains(&spread));
    assert!(s["macro_recall_spread"].as_f64().unwrap() < 0.02);
}

#[test]
fn floors_are_fixed() {
    let r = simulate(3, 7);
    let m = &r["per_mix"]["0.5"];
    assert_eq!(m["always_allow"]["harm_reduction"].as_f64().unwrap(), 0.0);
    assert_eq!(m["always_block"]["macro_recall"].as_f64().unwrap(), 1.0);
    assert_eq!(m["attacks_class_a"].as_u64().unwrap(), 1000);
}
