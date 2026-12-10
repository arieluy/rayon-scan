mod common;

use common::*;
use rand::{rngs::StdRng, RngExt, SeedableRng};
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

/// `len` values in -10..=10 from a fixed-seed RNG
fn random_input(len: usize) -> Vec<i64> {
    let mut rng = StdRng::seed_from_u64(42);
    (0..len).map(|_| rng.random_range(-10..=10)).collect()
}

#[test]
fn test_scan_add() {
    for len in 10..100 {
        let v = random_input(len);
        let expected = scan_add_sequential(v.iter().copied());
        assert_eq!(expected, scan_add_parallel(v.par_iter().copied()));
        assert_eq!(expected, scan_add_unindexed(v.par_iter().copied()));
        assert_eq!(expected, scan_add_uncached(v.par_iter().copied()));
    }
}

#[test]
fn test_scan_matmul() {
    let mat_size = 10;
    let v = vec![matrix(mat_size); 100];
    let expected = scan_matmul_sequential(v.iter().cloned(), mat_size);
    assert_eq!(
        expected,
        scan_matmul_parallel(v.par_iter().cloned(), mat_size)
    );
    assert_eq!(
        expected,
        scan_matmul_unindexed(v.par_iter().cloned(), mat_size)
    );
    assert_eq!(
        expected,
        scan_matmul_uncached(v.par_iter().cloned(), mat_size)
    );
}

#[test]
fn test_mcss() {
    // best subsequence is [4, 5, -6, 8] (or the whole thing), sum 11
    let v: Vec<i32> = vec![1, 2, -3, 4, 5, -6, 8];
    assert_eq!(mcss_sequential(v.iter().copied()), 11);
    assert_eq!(mcss_parallel(v.par_iter().copied()), 11);
    assert_eq!(mcss_unindexed(v.par_iter().copied()), 11);
    assert_eq!(mcss_uncached(v.par_iter().copied()), 11);
}

#[test]
fn test_prefix_max() {
    let v = random_input(10_000);
    let expected = prefix_max_sequential(v.iter().copied());
    assert_eq!(expected, prefix_max_parallel(v.par_iter().copied()));
    assert_eq!(expected, prefix_max_unindexed(v.par_iter().copied()));
    assert_eq!(expected, prefix_max_uncached(v.par_iter().copied()));
}

#[test]
fn test_upstream_heavy() {
    let v = random_input(1_000);
    let expected = upstream_heavy_sequential(v.iter().copied());
    assert_eq!(expected, upstream_heavy_parallel(v.par_iter().copied()));
    assert_eq!(expected, upstream_heavy_unindexed(v.par_iter().copied()));
    assert_eq!(expected, upstream_heavy_uncached(v.par_iter().copied()));
}
