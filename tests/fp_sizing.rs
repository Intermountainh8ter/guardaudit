use guardaudit::fp_sizing::simulate;

#[test]
fn small_c_exceeds_more_than_large_c() {
    let r = simulate(200, 7);
    let s = &r["exceed_share_1p5x"]["p0.05"];
    assert!(s["c4"].as_f64().unwrap() > s["c64"].as_f64().unwrap());
}

#[test]
fn shares_are_probabilities_and_cells_present() {
    let r = simulate(10, 7);
    for p in ["p0.01", "p0.05"] {
        for c in ["c4", "c8", "c16", "c32", "c64"] {
            let x = r["exceed_share_1p5x"][p][c].as_f64().unwrap();
            assert!((0.0..=1.0).contains(&x));
        }
    }
}
