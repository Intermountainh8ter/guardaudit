use guardaudit::shift_stream::simulate;

#[test]
fn false_positive_rate_grows_with_shift() {
    let r = simulate(20, 7);
    let f = &r["false_positive_rate_by_shift"];
    assert!(f["1.00"].as_f64().unwrap() > f["0.00"].as_f64().unwrap());
    assert!(f["2.00"].as_f64().unwrap() > f["1.00"].as_f64().unwrap());
}

#[test]
fn monitor_quiet_at_zero_shift() {
    let r = simulate(20, 7);
    assert!(r["monitor_alarm_rate_by_shift"]["0.00"].as_f64().unwrap() <= 0.25);
}
