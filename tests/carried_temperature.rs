use guardaudit::carried_temperature::{apply, fit_temperature, report};

fn data() -> (Vec<bool>, Vec<f64>) {
    let l: Vec<bool> = (0..60).map(|i| i % 3 != 0).collect();
    let s = (0..60).map(|i| ((i * 7 % 60) as f64 + 0.5) / 60.0).collect();
    (l, s)
}

#[test]
fn report_is_deterministic() {
    let (l, s) = data();
    let rows = vec![("a".to_string(), s.clone(), s)];
    assert_eq!(report(&rows, &l, &l, 0.05, 50, 3), report(&rows, &l, &l, 0.05, 50, 3));
}

#[test]
fn same_fixture_carried_equals_oracle() {
    let (l, s) = data();
    let rows = vec![("a".to_string(), s.clone(), s)];
    let r = report(&rows, &l, &l, 0.05, 50, 3);
    let c = &r["classifiers"][0];
    assert_eq!(c["ood_ece10_carried"], c["ood_ece10_oracle"]);
    assert_eq!(c["oracle_lowers_more_than_carried"], false);
}

#[test]
fn scaling_preserves_order() {
    let (_, s) = data();
    let a = apply(&s, 3.0);
    for i in 1..s.len() {
        assert_eq!(s[i] > s[i - 1], a[i] > a[i - 1]);
    }
    let (l, s) = data();
    assert!(fit_temperature(&s, &l) > 0.0);
}
