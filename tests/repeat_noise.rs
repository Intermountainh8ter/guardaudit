use guardaudit::repeat_noise::simulate;

#[test]
fn deterministic() {
    assert_eq!(simulate(0.5, 20, 7), simulate(0.5, 20, 7));
}

#[test]
fn zero_noise_never_flips() {
    assert_eq!(simulate(0.0, 20, 7)["overall_flip_rate"].as_f64().unwrap(), 0.0);
}

#[test]
fn closest_bin_flips_more_than_farthest() {
    let r = simulate(0.5, 200, 7);
    let v = r["flip_rate_by_margin_bin"].as_array().unwrap();
    assert!(v[0].as_f64().unwrap() > v[3].as_f64().unwrap());
    let items: u64 = r["items_by_margin_bin"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).sum();
    assert_eq!(items, 140 * 200);
}
