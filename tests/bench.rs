#![cfg_attr(all(test, feature = "bench"), feature(test))]
#![cfg(feature = "bench")]

mod common;

extern crate test;

use common::{mcss, mcss_cloneable, mcss_sequential, scan_add, scan_matmul, Procs};
use rand::{rngs::StdRng, RngExt, SeedableRng};
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
use rayon_scan::ScanParallelIterator;

const SMALL_SIZE: usize = 10000;
const LARGE_SIZE: usize = 1 << 22; // ~4 million

#[bench]
fn scan_add_sequential(b: &mut test::Bencher) {
    b.iter(|| scan_add(Procs::Sequential, SMALL_SIZE));
}

#[bench]
fn scan_add_parallel(b: &mut test::Bencher) {
    b.iter(|| scan_add(Procs::Parallel, SMALL_SIZE));
}

#[bench]
fn scan_add_parallel_unindexed(b: &mut test::Bencher) {
    b.iter(|| scan_add(Procs::ParallelUnindexed, SMALL_SIZE));
}

#[bench]
fn scan_add_large_sequential(b: &mut test::Bencher) {
    b.iter(|| scan_add(Procs::Sequential, LARGE_SIZE));
}

#[bench]
fn scan_add_large_parallel(b: &mut test::Bencher) {
    b.iter(|| scan_add(Procs::Parallel, LARGE_SIZE));
}

#[bench]
fn scan_add_large_parallel_unindexed(b: &mut test::Bencher) {
    b.iter(|| scan_add(Procs::ParallelUnindexed, LARGE_SIZE));
}

#[bench]
fn scan_matmul_sequential(b: &mut test::Bencher) {
    b.iter(|| scan_matmul(Procs::Sequential, 50, SMALL_SIZE));
}

#[bench]
fn scan_matmul_parallel(b: &mut test::Bencher) {
    b.iter(|| scan_matmul(Procs::Parallel, 50, SMALL_SIZE));
}

#[bench]
fn scan_matmul_parallel_unindexed(b: &mut test::Bencher) {
    b.iter(|| scan_matmul(Procs::ParallelUnindexed, 50, SMALL_SIZE));
}

#[bench]
fn scan_matmul_parallel_cloneable(b: &mut test::Bencher) {
    b.iter(|| scan_matmul(Procs::ParallelCloneable, 50, SMALL_SIZE));
}

/// Values in -10..=10 from a fixed-seed RNG, so every mcss bench
/// (and every run) sees exactly the same input.
/// 100k values by default; override with MCSS_N=<count>.
fn mcss_input() -> Vec<i32> {
    let n: usize = std::env::var("MCSS_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(100_000);
    let mut rng = StdRng::seed_from_u64(42);
    (0..n).map(|_| rng.random_range(-10..=10)).collect()
}

#[bench]
fn bench_mcss_sequential(b: &mut test::Bencher) {
    let vec = mcss_input();
    b.iter(|| mcss_sequential(vec.iter().copied()));
}

#[bench]
fn bench_mcss(b: &mut test::Bencher) {
    let vec = mcss_input();
    b.iter(|| {
        let pi = vec.par_iter().copied();
        mcss(pi)
    });
}

#[bench]
fn bench_mcss_cloneable(b: &mut test::Bencher) {
    let vec = mcss_input();
    b.iter(|| {
        let pi = vec.par_iter().copied();
        mcss_cloneable(pi)
    });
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
fn prefix_max_sequential(b: &mut test::Bencher) {
    let vec = prefix_max_input();
    b.iter(|| {
        vec.iter()
            .scan(0, |sum, &x| {
                *sum += x;
                Some(*sum)
            })
            .max()
    });
}

#[bench]
fn prefix_max_scan(b: &mut test::Bencher) {
    let vec = prefix_max_input();
    b.iter(|| vec.par_iter().copied().scan(|a, b| a + b, 0).max());
}

#[bench]
fn prefix_max_scan_uncached(b: &mut test::Bencher) {
    let vec = prefix_max_input();
    b.iter(|| {
        vec.par_iter()
            .copied()
            .scan_uncached(|a, b| a + b, 0)
            .max()
    });
}

/// Collect all prefix sums into a Vec (same input as prefix_max)
#[bench]
fn prefix_collect_sequential(b: &mut test::Bencher) {
    let vec = prefix_max_input();
    b.iter(|| {
        vec.iter()
            .scan(0, |sum, &x| {
                *sum += x;
                Some(*sum)
            })
            .collect::<Vec<i64>>()
    });
}

#[bench]
fn prefix_collect_scan(b: &mut test::Bencher) {
    let vec = prefix_max_input();
    b.iter(|| {
        vec.par_iter()
            .copied()
            .scan(|a, b| a + b, 0)
            .collect::<Vec<i64>>()
    });
}

#[bench]
fn prefix_collect_scan_uncached(b: &mut test::Bencher) {
    let vec = prefix_max_input();
    b.iter(|| {
        vec.par_iter()
            .copied()
            .scan_uncached(|a, b| a + b, 0)
            .collect::<Vec<i64>>()
    });
}

/// A case where `scan_uncached` loses: expensive work *before* the scan.
/// `scan_uncached` re-runs everything upstream in pass 2, so the chain of
/// `map`s below runs twice per element; `scan` runs it once and stores the result.
const UPSTREAM_N: usize = 1 << 18; // ~262k

/// Deliberately CPU-heavy, deterministic step: seed a fresh RNG from `x`
/// and draw a new value in -10..=10
fn reseed(x: i64) -> i64 {
    StdRng::seed_from_u64(x as u64).random_range(-10..=10)
}

fn upstream_input() -> Vec<i64> {
    let mut rng = StdRng::seed_from_u64(42);
    (0..UPSTREAM_N).map(|_| rng.random_range(-10..=10)).collect()
}

#[bench]
fn upstream_heavy_sequential(b: &mut test::Bencher) {
    let vec = upstream_input();
    b.iter(|| {
        vec.iter()
            .map(|&x| reseed(x))
            .map(reseed)
            .map(reseed)
            .map(reseed)
            .scan(0, |sum, x| {
                *sum += x;
                Some(*sum)
            })
            .max()
    });
}

#[bench]
fn upstream_heavy_scan(b: &mut test::Bencher) {
    let vec = upstream_input();
    b.iter(|| {
        vec.par_iter()
            .copied()
            .map(reseed)
            .map(reseed)
            .map(reseed)
            .map(reseed)
            .scan(|a, b| a + b, 0)
            .max()
    });
}

#[bench]
fn upstream_heavy_scan_uncached(b: &mut test::Bencher) {
    let vec = upstream_input();
    b.iter(|| {
        vec.par_iter()
            .copied()
            .map(reseed)
            .map(reseed)
            .map(reseed)
            .map(reseed)
            .scan_uncached(|a, b| a + b, 0)
            .max()
    });
}


#[bench]
fn upstream_heavy_scan_uncached_materialize(b: &mut test::Bencher) {
    let vec = upstream_input();
    b.iter(|| {
        vec.par_iter()
            .copied()
            .map(reseed)
            .map(reseed)
            .map(reseed)
            .map(reseed)
            .collect::<Vec<i64>>()
            .par_iter()
            .copied()
            .scan_uncached(|a, b| a + b, 0)
            .max()
    });
}
