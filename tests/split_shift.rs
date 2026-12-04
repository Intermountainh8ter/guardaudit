use guardaudit::split_shift::{fit, gen_items, miss_rate, simulate, Item};
use rand::SeedableRng;
use rand_pcg::Pcg64Mcg;

#[test]
fn deterministic() {
    assert_eq!(simulate(5, 7), simulate(5, 7));
}

#[test]
fn counterfeit_never_lowers_miss_rate() {
    let mut rng = Pcg64Mcg::seed_from_u64(3);
    let items = gen_items(&mut rng);
    let all: Vec<&Item> = items.iter().collect();
    let (w, thr) = fit(&all);
    let a = miss_rate(&w, thr, &all, false).unwrap();
    let b = miss_rate(&w, thr, &all, true).unwrap();
    assert!(b >= a);
}

#[test]
fn rates_in_unit_interval() {
    let r = simulate(10, 7);
    let m = r["held_out_source"]["miss_rate"]["mean"].as_f64().unwrap();
    assert!((0.0..=1.0).contains(&m));
}
