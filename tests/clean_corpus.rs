use guardaudit::clean_corpus::simulate;

#[test]
fn share_falls_with_set_size_and_row0_is_n3() {
    let r = simulate(5, 7);
    let g = r["grid"].as_array().unwrap();
    assert_eq!(g[0]["n_clean_servers"].as_u64().unwrap(), 3);
    let first = g[0]["false_clean_claim_share"].as_f64().unwrap();
    let last = g[g.len() - 1]["false_clean_claim_share"].as_f64().unwrap();
    assert!(first > last);
    assert!((first - 0.512).abs() < 0.05);
}
