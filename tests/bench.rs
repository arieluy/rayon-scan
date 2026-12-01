#![cfg_attr(all(test, feature = "bench"), feature(test))]
#![cfg(feature = "bench")]

mod common;

extern crate test;

use common::{scan_add, scan_matmul, Procs};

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
