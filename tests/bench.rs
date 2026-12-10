#![cfg_attr(all(test, feature = "bench"), feature(test))]
#![cfg(feature = "bench")]

mod common;

extern crate test;

use common::*;
use rand::{rngs::StdRng, RngExt, SeedableRng};
use rayon::iter::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};

const SMALL_SIZE: usize = 10000;
const MEDIUM_SIZE: usize = 1 << 22; // ~4 million

#[bench]
fn bench_scan_add_sequential_small(b: &mut test::Bencher) {
    let v = vec![2; SMALL_SIZE];
    b.iter(|| scan_add_sequential(v.iter().copied()));
}

#[bench]
fn bench_scan_add_parallel_small(b: &mut test::Bencher) {
    let v = vec![2; SMALL_SIZE];
    b.iter(|| scan_add_parallel(v.par_iter().copied().with_min_len(SMALL_SIZE / 100)));
}

#[bench]
fn bench_scan_add_unindexed_small(b: &mut test::Bencher) {
    let v = vec![2; SMALL_SIZE];
    b.iter(|| scan_add_unindexed(v.par_iter().copied().with_min_len(SMALL_SIZE / 100)));
}

#[bench]
fn bench_scan_add_uncached_small(b: &mut test::Bencher) {
    let v = vec![2; SMALL_SIZE];
    b.iter(|| scan_add_uncached(v.par_iter().copied().with_min_len(SMALL_SIZE / 100)));
}

#[bench]
fn bench_scan_add_sequential_medium(b: &mut test::Bencher) {
    let v = vec![2; MEDIUM_SIZE];
    b.iter(|| scan_add_sequential(v.iter().copied()));
}

#[bench]
fn bench_scan_add_parallel_medium(b: &mut test::Bencher) {
    let v = vec![2; MEDIUM_SIZE];
    b.iter(|| scan_add_parallel(v.par_iter().copied().with_min_len(MEDIUM_SIZE / 100)));
}

#[bench]
fn bench_scan_add_unindexed_medium(b: &mut test::Bencher) {
    let v = vec![2; MEDIUM_SIZE];
    b.iter(|| scan_add_unindexed(v.par_iter().copied().with_min_len(MEDIUM_SIZE / 100)));
}

#[bench]
fn bench_scan_add_uncached_medium(b: &mut test::Bencher) {
    let v = vec![2; MEDIUM_SIZE];
    b.iter(|| scan_add_uncached(v.par_iter().copied().with_min_len(MEDIUM_SIZE / 100)));
}

const MAT_SIZE: usize = 20;

#[bench]
fn bench_scan_matmul_sequential(b: &mut test::Bencher) {
    let v = vec![matrix(MAT_SIZE); SMALL_SIZE];
    b.iter(|| scan_matmul_sequential(v.iter().cloned(), MAT_SIZE));
}

#[bench]
fn bench_scan_matmul_parallel(b: &mut test::Bencher) {
    let v = vec![matrix(MAT_SIZE); SMALL_SIZE];
    b.iter(|| {
        let pi = v.par_iter().cloned().with_min_len(SMALL_SIZE / 100);
        scan_matmul_parallel(pi, MAT_SIZE)
    });
}

#[bench]
fn bench_scan_matmul_unindexed(b: &mut test::Bencher) {
    let v = vec![matrix(MAT_SIZE); SMALL_SIZE];
    b.iter(|| {
        let pi = v.par_iter().cloned().with_min_len(SMALL_SIZE / 100);
        scan_matmul_unindexed(pi, MAT_SIZE)
    });
}

#[bench]
fn bench_scan_matmul_uncached(b: &mut test::Bencher) {
    let v = vec![matrix(MAT_SIZE); SMALL_SIZE];
    b.iter(|| {
        let pi = v.par_iter().cloned().with_min_len(SMALL_SIZE / 100);
        scan_matmul_uncached(pi, MAT_SIZE)
    });
}

/// Values in -10..=10 from a fixed-seed RNG, so every mcss bench
/// (and every run) sees exactly the same input.
fn mcss_input() -> Vec<i32> {
    let n: usize = std::env::var("MCSS_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(MEDIUM_SIZE);
    let mut rng = StdRng::seed_from_u64(42);
    (0..n).map(|_| rng.random_range(-10..=10)).collect()
}

#[bench]
fn bench_mcss_sequential(b: &mut test::Bencher) {
    let vec = mcss_input();
    b.iter(|| mcss_sequential(vec.iter().copied()));
}

#[bench]
fn bench_mcss_parallel(b: &mut test::Bencher) {
    let vec = mcss_input();
    b.iter(|| mcss_parallel(vec.par_iter().copied()));
}

#[bench]
fn bench_mcss_unindexed(b: &mut test::Bencher) {
    let vec = mcss_input();
    b.iter(|| mcss_unindexed(vec.par_iter().copied()));
}

#[bench]
fn bench_mcss_uncached(b: &mut test::Bencher) {
    let vec = mcss_input();
    b.iter(|| mcss_uncached(vec.par_iter().copied()));
}

/// Largest prefix sum (scan + reduce) over random values in -10..=10.
/// `scan` stores every partial sum in pass 1 and reads it back in pass 2;
/// `scan_uncached` keeps one value per chunk and re-reads the input instead,
/// so it does less memory traffic when the op is cheap.
const PREFIX_MAX_N: usize = 100_000_000; // ~16M i64s = 128 MiB

fn prefix_max_input() -> Vec<i64> {
    let mut rng = StdRng::seed_from_u64(42);
    (0..PREFIX_MAX_N)
        .map(|_| rng.random_range(-10..=10))
        .collect()
}

#[bench]
fn bench_prefix_max_sequential(b: &mut test::Bencher) {
    let vec = prefix_max_input();
    b.iter(|| prefix_max_sequential(vec.iter().copied()));
}

#[bench]
fn bench_prefix_max_parallel(b: &mut test::Bencher) {
    let vec = prefix_max_input();
    b.iter(|| prefix_max_parallel(vec.par_iter().copied()));
}

#[bench]
fn bench_prefix_max_unindexed(b: &mut test::Bencher) {
    let vec = prefix_max_input();
    b.iter(|| prefix_max_unindexed(vec.par_iter().copied()));
}

#[bench]
fn bench_prefix_max_uncached(b: &mut test::Bencher) {
    let vec = prefix_max_input();
    b.iter(|| prefix_max_uncached(vec.par_iter().copied()));
}

/// Collect all prefix sums into a Vec (same input as prefix_max)
#[bench]
fn bench_scan_add_sequential_large(b: &mut test::Bencher) {
    let vec = prefix_max_input();
    b.iter(|| scan_add_sequential(vec.iter().copied()));
}

#[bench]
fn bench_scan_add_parallel_large(b: &mut test::Bencher) {
    let vec = prefix_max_input();
    b.iter(|| scan_add_parallel(vec.par_iter().copied()));
}

#[bench]
fn bench_scan_add_unindexed_large(b: &mut test::Bencher) {
    let vec = prefix_max_input();
    b.iter(|| scan_add_unindexed(vec.par_iter().copied()));
}

#[bench]
fn bench_scan_add_uncached_large(b: &mut test::Bencher) {
    let vec = prefix_max_input();
    b.iter(|| scan_add_uncached(vec.par_iter().copied()));
}

/// A case where `scan_uncached` loses: expensive work *before* the scan
/// (see `common::upstream_heavy_*`).
const UPSTREAM_N: usize = 1 << 18; // ~262k

fn upstream_input() -> Vec<i64> {
    let mut rng = StdRng::seed_from_u64(42);
    (0..UPSTREAM_N)
        .map(|_| rng.random_range(-10..=10))
        .collect()
}

#[bench]
fn bench_upstream_heavy_sequential(b: &mut test::Bencher) {
    let vec = upstream_input();
    b.iter(|| upstream_heavy_sequential(vec.iter().copied()));
}

#[bench]
fn bench_upstream_heavy_parallel(b: &mut test::Bencher) {
    let vec = upstream_input();
    b.iter(|| upstream_heavy_parallel(vec.par_iter().copied()));
}

#[bench]
fn bench_upstream_heavy_unindexed(b: &mut test::Bencher) {
    let vec = upstream_input();
    b.iter(|| upstream_heavy_unindexed(vec.par_iter().copied()));
}

#[bench]
fn bench_upstream_heavy_uncached(b: &mut test::Bencher) {
    let vec = upstream_input();
    b.iter(|| upstream_heavy_uncached(vec.par_iter().copied()));
}

/// Run the upstream work once into a Vec, then `scan_uncached` that
#[bench]
fn bench_upstream_heavy_uncached_materialize(b: &mut test::Bencher) {
    let vec = upstream_input();
    b.iter(|| {
        let mapped: Vec<i64> = vec
            .par_iter()
            .copied()
            .map(reseed)
            .map(reseed)
            .map(reseed)
            .map(reseed)
            .collect();
        prefix_max_uncached(mapped.par_iter().copied())
    });
}
