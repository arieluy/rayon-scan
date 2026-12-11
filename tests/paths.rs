//! Tests that drive specific code paths: folder entry points, phase-2
//! splitting, the parallel offsets and the parallel drop.

use rayon::iter::*;
use rayon::slice::ParallelSlice;
use rayon_scan::ScanParallelIterator;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

fn add(a: &u64, b: &u64) -> u64 {
    a + b
}

fn prefix_sums(v: &[u64]) -> Vec<u64> {
    v.iter()
        .scan(0u64, |s, x| {
            *s += x;
            Some(*s)
        })
        .collect()
}

fn letters(n: usize) -> Vec<String> {
    (0..n)
        .map(|i| ((b'a' + (i % 26) as u8) as char).to_string())
        .collect()
}

fn concat_prefixes(v: &[String]) -> Vec<String> {
    v.iter()
        .scan(String::new(), |s, x| {
            s.push_str(x);
            Some(s.clone())
        })
        .collect()
}

const LENS: [usize; 8] = [0, 1, 2, 7, 100, 1000, 4097, 100_003];

#[test]
fn test_split_shapes() {
    // Different leaf sizes, indexed and unindexed. `chain` with `with_min_len`
    // folds both halves into one folder, so `consume_iter` runs again with
    // `acc` already set; the first half is empty for len < 3. `filter` calls
    // `consume` per item, while `flat_map_iter` passes `consume_iter` through.
    for len in LENS {
        let v: Vec<u64> = (0..len as u64).map(|i| i * 3 % 11).collect();
        let want = prefix_sums(&v);
        for min_len in [1usize, 3, 64, usize::MAX] {
            let pi = || v.par_iter().copied().with_min_len(min_len);
            let got: Vec<u64> = pi().scan(add, 0).collect();
            assert_eq!(got, want, "scan len={len} min_len={min_len}");
            let got: Vec<u64> = pi().scan_uncached(add, 0).collect();
            assert_eq!(got, want, "scan_uncached len={len} min_len={min_len}");
        }

        let (a, b) = v.split_at(len / 3);
        let chained = || a.par_iter().chain(b).copied().with_min_len(usize::MAX);
        let got: Vec<u64> = chained().scan(add, 0).collect();
        assert_eq!(got, want, "scan chain len={len}");
        let got: Vec<u64> = chained().scan_uncached(add, 0).collect();
        assert_eq!(got, want, "scan_uncached chain len={len}");
        let got: Vec<u64> = chained()
            .flat_map_iter(std::iter::once)
            .scan(add, 0)
            .collect();
        assert_eq!(got, want, "unindexed chain len={len}");

        let got: Vec<u64> = v
            .par_iter()
            .copied()
            .filter(|_| true)
            .scan(add, 0)
            .collect();
        assert_eq!(got, want, "filter len={len}");
        let got: Vec<u64> = v
            .par_chunks(5)
            .flat_map_iter(|c| c.iter().copied())
            .scan(add, 0)
            .collect();
        assert_eq!(got, want, "flat_map_iter len={len}");
    }
}

#[test]
fn test_indexed_adaptors() {
    // Phase-2 splits that don't line up with phase-1 chunk boundaries, and
    // adaptors that use the producer's sequential iterator (`zip`, `rev`).
    for len in LENS {
        let v: Vec<u64> = (0..len as u64).map(|i| i * 3 % 11).collect();
        let want = prefix_sums(&v);
        for min_len in [1usize, 3, 64, usize::MAX] {
            let scan = || v.par_iter().copied().with_min_len(min_len).scan(add, 0);
            assert_eq!(scan().len(), len);

            let mut out = Vec::new();
            scan().collect_into_vec(&mut out);
            assert_eq!(out, want, "collect_into_vec len={len} min_len={min_len}");

            let got: Vec<u64> = scan().with_max_len(7).collect();
            assert_eq!(got, want, "with_max_len len={len} min_len={min_len}");

            let got: Vec<u64> = scan().zip(0..len).map(|(x, _)| x).collect();
            assert_eq!(got, want, "zip len={len} min_len={min_len}");

            let mut got: Vec<u64> = scan().rev().collect();
            got.reverse();
            assert_eq!(got, want, "rev len={len} min_len={min_len}");

            let got: Vec<(usize, u64)> = scan().enumerate().collect();
            assert!(got
                .iter()
                .enumerate()
                .all(|(i, &(j, x))| i == j && x == want[i]));
        }
    }
}

#[test]
fn test_non_commutative() {
    // String concatenation is associative but not commutative, so any
    // ordering mistake shows up in the output.
    let v = letters(3000);
    let want = concat_prefixes(&v);
    let concat = |a: &String, b: &String| format!("{a}{b}");
    for min_len in [1usize, 17, 500] {
        let pi = || v.par_iter().cloned().with_min_len(min_len);
        let got: Vec<String> = pi().scan(concat, String::new()).with_max_len(13).collect();
        assert_eq!(got, want, "scan min_len={min_len}");
        let got: Vec<String> = pi().scan_uncached(concat, String::new()).collect();
        assert_eq!(got, want, "scan_uncached min_len={min_len}");
    }
}

#[test]
fn test_slow_op_many_chunks() {
    // A slow, non-commutative op with one-element chunks: computing the
    // offsets exceeds the sequential time budget and finishes in parallel,
    // and any misordered offset changes the output.
    let slow_concat = |a: &String, b: &String| {
        let t = Instant::now();
        while t.elapsed() < Duration::from_micros(2) {}
        format!("{a}{b}")
    };
    let v = letters(3000);
    let want = concat_prefixes(&v);
    let pi = || v.par_iter().cloned().with_max_len(1);
    let got: Vec<String> = pi().scan(slow_concat, String::new()).collect();
    assert_eq!(got, want, "scan");
    let got: Vec<String> = pi().scan_uncached(slow_concat, String::new()).collect();
    assert_eq!(got, want, "scan_uncached");
}

static LIVE: AtomicUsize = AtomicUsize::new(0);

/// Counts live instances, to check that every intermediate value is dropped.
struct Counted(u64);

impl Counted {
    fn new(x: u64) -> Self {
        LIVE.fetch_add(1, Ordering::Relaxed);
        Counted(x)
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        LIVE.fetch_sub(1, Ordering::Relaxed);
    }
}

#[test]
fn test_drops_everything() {
    // Above and below the parallel-drop threshold (2^17 elements).
    for len in [1000u64, 300_000] {
        let got: Vec<u64> = (0..len)
            .into_par_iter()
            .map(Counted::new)
            .scan(|a, b| Counted::new(a.0 + b.0), Counted::new(0))
            .map(|c| c.0)
            .collect();
        assert_eq!(got.last(), Some(&(len * (len - 1) / 2)));
        assert_eq!(LIVE.load(Ordering::Relaxed), 0, "len={len}");
    }
}
