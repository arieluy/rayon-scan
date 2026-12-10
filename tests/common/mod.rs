// test.rs and bench.rs each use a different subset of these
#![allow(dead_code)]

use ndarray::{Array, Array2};
use rand::{rngs::StdRng, RngExt, SeedableRng};
use rayon::iter::*;
use rayon_scan::ScanParallelIterator;
use std::num::Wrapping;

/// Force parallel iterator to be unindexed
struct Unindexed<I>(I);

impl<I: ParallelIterator> ParallelIterator for Unindexed<I> {
    type Item = I::Item;

    fn drive_unindexed<C>(self, consumer: C) -> C::Result
    where
        C: plumbing::UnindexedConsumer<Self::Item>,
    {
        self.0.drive_unindexed(consumer)
    }
}

// ---------------------------------------------------------------------------
// scan_add: prefix sums

pub fn scan_add_sequential(input: impl Iterator<Item = i64>) -> Vec<i64> {
    input
        .scan(0, |sum, x| {
            *sum += x;
            Some(*sum)
        })
        .collect()
}

pub fn scan_add_parallel(input: impl ParallelIterator<Item = i64>) -> Vec<i64> {
    input.scan(|a, b| a + b, 0).collect()
}

pub fn scan_add_unindexed(input: impl ParallelIterator<Item = i64>) -> Vec<i64> {
    scan_add_parallel(Unindexed(input))
}

pub fn scan_add_uncached(input: impl IndexedParallelIterator<Item = i64> + Clone) -> Vec<i64> {
    input.scan_uncached(|a, b| a + b, 0).collect()
}

// ---------------------------------------------------------------------------
// scan_matmul: prefix products of square matrices

pub type Matrix = Array2<Wrapping<i32>>;

/// A `mat_size` x `mat_size` matrix holding 0, 1, 2, ... in row-major order
pub fn matrix(mat_size: usize) -> Matrix {
    Array::from_iter((0..(mat_size * mat_size) as i32).map(Wrapping))
        .into_shape((mat_size, mat_size))
        .unwrap()
}

pub fn scan_matmul_sequential(input: impl Iterator<Item = Matrix>, mat_size: usize) -> Vec<Matrix> {
    input
        .scan(Array::eye(mat_size), |state, x| {
            *state = state.dot(&x);
            Some(state.clone())
        })
        .collect()
}

pub fn scan_matmul_parallel(
    input: impl ParallelIterator<Item = Matrix>,
    mat_size: usize,
) -> Vec<Matrix> {
    input.scan(|a, b| a.dot(b), Array::eye(mat_size)).collect()
}

pub fn scan_matmul_unindexed(
    input: impl ParallelIterator<Item = Matrix>,
    mat_size: usize,
) -> Vec<Matrix> {
    scan_matmul_parallel(Unindexed(input), mat_size)
}

pub fn scan_matmul_uncached(
    input: impl IndexedParallelIterator<Item = Matrix> + Clone,
    mat_size: usize,
) -> Vec<Matrix> {
    input
        .scan_uncached(|a, b| a.dot(b), Array::eye(mat_size))
        .collect()
}

// ---------------------------------------------------------------------------
// mcss: maximum contiguous subsequence sum

fn mcss_op(&(sum1, min1): &(i32, i32), &(sum2, min2): &(i32, i32)) -> (i32, i32) {
    (sum1 + sum2, (sum1 + min2).min(min1))
}

pub fn mcss_sequential(input: impl Iterator<Item = i32>) -> i32 {
    input
        .map(|x| (x, x.min(0)))
        .scan((0, 0), |state, x| {
            *state = mcss_op(state, &x);
            Some(*state)
        })
        .map(|(sum, min)| sum - min)
        .fold(i32::MIN, i32::max)
}

pub fn mcss_parallel(input: impl ParallelIterator<Item = i32>) -> i32 {
    input
        .map(|x| (x, x.min(0)))
        .scan(mcss_op, (0, 0))
        .map(|(sum, min)| sum - min)
        .reduce(|| i32::MIN, i32::max)
}

pub fn mcss_unindexed(input: impl ParallelIterator<Item = i32>) -> i32 {
    mcss_parallel(Unindexed(input))
}

pub fn mcss_uncached(input: impl IndexedParallelIterator<Item = i32> + Clone) -> i32 {
    input
        .map(|x| (x, x.min(0)))
        .scan_uncached(mcss_op, (0, 0))
        .map(|(sum, min)| sum - min)
        .reduce(|| i32::MIN, i32::max)
}

// ---------------------------------------------------------------------------
// prefix_max: largest prefix sum

pub fn prefix_max_sequential(input: impl Iterator<Item = i64>) -> i64 {
    input
        .scan(0, |sum, x| {
            *sum += x;
            Some(*sum)
        })
        .max()
        .unwrap_or(i64::MIN)
}

pub fn prefix_max_parallel(input: impl ParallelIterator<Item = i64>) -> i64 {
    input.scan(|a, b| a + b, 0).max().unwrap_or(i64::MIN)
}

pub fn prefix_max_unindexed(input: impl ParallelIterator<Item = i64>) -> i64 {
    prefix_max_parallel(Unindexed(input))
}

pub fn prefix_max_uncached(input: impl IndexedParallelIterator<Item = i64> + Clone) -> i64 {
    input
        .scan_uncached(|a, b| a + b, 0)
        .max()
        .unwrap_or(i64::MIN)
}

// ---------------------------------------------------------------------------
// upstream_heavy: prefix_max with expensive work *before* the scan.
// `scan_uncached` re-runs everything upstream in pass 2, so the chain of
// `map`s runs twice per element; `scan` runs it once and stores the result.

/// Deliberately CPU-heavy, deterministic step: seed a fresh RNG from `x`
/// and draw a new value in -10..=10
pub fn reseed(x: i64) -> i64 {
    StdRng::seed_from_u64(x as u64).random_range(-10..=10)
}

pub fn upstream_heavy_sequential(input: impl Iterator<Item = i64>) -> i64 {
    prefix_max_sequential(input.map(reseed).map(reseed).map(reseed).map(reseed))
}

pub fn upstream_heavy_parallel(input: impl ParallelIterator<Item = i64>) -> i64 {
    prefix_max_parallel(input.map(reseed).map(reseed).map(reseed).map(reseed))
}

pub fn upstream_heavy_unindexed(input: impl ParallelIterator<Item = i64>) -> i64 {
    prefix_max_unindexed(input.map(reseed).map(reseed).map(reseed).map(reseed))
}

pub fn upstream_heavy_uncached(input: impl IndexedParallelIterator<Item = i64> + Clone) -> i64 {
    prefix_max_uncached(input.map(reseed).map(reseed).map(reseed).map(reseed))
}
