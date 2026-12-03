#[cfg(test)]
mod common;

use common::{scan_matmul, Procs};
use rayon::iter::*;
use rayon::slice::ParallelSlice;
use rayon_scan::ScanParallelIterator;

#[test]
fn test_scan_matmul() {
    assert_eq!(
        scan_matmul(Procs::Sequential, 10),
        scan_matmul(Procs::Parallel, 10)
    );
}

#[test]
fn test_scan_addition() {
    let init = 0u64;
    let op = |state: &mut u64, x: &u64| {
        *state += x;
        Some(*state)
    };
    let op_par = |state: &u64, x: &u64| *state + x;

    for len in 0..100 {
        let v = vec![1u64; len];
        let scan_seq = v.iter().scan(init, op).collect::<Vec<u64>>();
        let scan_par = v.into_par_iter().scan(op_par, init).collect::<Vec<u64>>();
        assert_eq!(scan_seq, scan_par);
    }
}

#[test]
fn test_scan_split_shapes() {
    // Exercise different leaf sizes and folder entry points: plain indexed
    // input, tiny/huge min_len, `filter` (unindexed), and `flat_map_iter`
    // (calls `consume_iter` several times on the same folder).
    let op_par = |a: &u64, b: &u64| *a + *b;
    for len in [0usize, 1, 2, 7, 100, 1000, 4097, 100_003] {
        let v: Vec<u64> = (0..len as u64).map(|i| i * 3 % 11).collect();
        let want: Vec<u64> = v
            .iter()
            .scan(0u64, |s, x| {
                *s += x;
                Some(*s)
            })
            .collect();
        for min_len in [1usize, 3, 64, usize::MAX] {
            let got = v
                .par_iter()
                .copied()
                .with_min_len(min_len)
                .scan(op_par, 0)
                .collect::<Vec<_>>();
            assert_eq!(got, want, "indexed len={len} min_len={min_len}");
        }
        let got = v
            .par_iter()
            .copied()
            .filter(|_| true)
            .scan(op_par, 0)
            .collect::<Vec<_>>();
        assert_eq!(got, want, "filter len={len}");
        let got = v
            .par_chunks(5)
            .flat_map_iter(|c| c.iter().copied())
            .scan(op_par, 0)
            .collect::<Vec<_>>();
        assert_eq!(got, want, "flat_map_iter len={len}");
    }
}

#[test]
fn test_scan_slow_op_many_chunks() {
    // A slow, non-commutative op with one-element chunks: the offset
    // offset computation exceeds its sequential time budget and goes parallel, and
    // any misordered offset changes the output.
    use std::time::{Duration, Instant};
    let slow_concat = |a: &String, b: &String| {
        let t = Instant::now();
        while t.elapsed() < Duration::from_micros(2) {}
        format!("{a}{b}")
    };
    let v: Vec<String> = (0..3000)
        .map(|i| ((b'a' + (i % 26) as u8) as char).to_string())
        .collect();
    let want: Vec<String> = v
        .iter()
        .scan(String::new(), |s, x| {
            s.push_str(x);
            Some(s.clone())
        })
        .collect();
    let got: Vec<String> = v
        .par_iter()
        .cloned()
        .with_max_len(1)
        .scan(slow_concat, String::new())
        .collect();
    assert_eq!(got, want);
}

#[test]
fn test_scan_drops_every_value_once() {
    // Large enough to take the parallel-drop path for phase-1 data. Every
    // value created (inputs, intermediates, outputs, identity) must be
    // dropped exactly once.
    use std::sync::atomic::{AtomicUsize, Ordering};
    static CREATED: AtomicUsize = AtomicUsize::new(0);
    static DROPPED: AtomicUsize = AtomicUsize::new(0);
    struct Counted(u64);
    impl Counted {
        fn new(x: u64) -> Self {
            CREATED.fetch_add(1, Ordering::Relaxed);
            Counted(x)
        }
    }
    impl Drop for Counted {
        fn drop(&mut self) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
        }
    }

    let n = 300_000u64;
    let out: Vec<Counted> = (0..n)
        .into_par_iter()
        .map(|i| Counted::new(i % 3))
        .scan(|a, b| Counted::new(a.0 + b.0), Counted::new(0))
        .collect();
    let want: Vec<u64> = (0..n)
        .scan(0u64, |s, i| {
            *s += i % 3;
            Some(*s)
        })
        .collect();
    assert!(out.iter().map(|c| c.0).eq(want));
    drop(out);
    assert_eq!(
        CREATED.load(Ordering::Relaxed),
        DROPPED.load(Ordering::Relaxed)
    );
}
