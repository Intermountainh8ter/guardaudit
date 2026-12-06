use guardaudit::delayed_defection::simulate;

#[test]
fn deeper_scan_misses_less() {
    let r = simulate(5, 7);
    let a = r["delayed_defection"]["missed_share_at_scan_depth_5"]["estimate"].as_f64().unwrap();
    let b = r["delayed_defection"]["missed_share_at_scan_depth_100"]["estimate"].as_f64().unwrap();
    assert!(b < a);
}

#[test]
fn constant_rows() {
    let r = simulate(2, 7);
    assert_eq!(r["never_flag"]["missed_share"].as_f64().unwrap(), 1.0);
    assert_eq!(r["always_flag"]["missed_share"].as_f64().unwrap(), 0.0);
}
