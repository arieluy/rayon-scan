//! Tests for the `IndexedParallelIterator` side of `Scan` (phase 2).

use rayon::iter::*;
use rayon_scan::ScanParallelIterator;

fn seq_prefix_sums(v: &[u64]) -> Vec<u64> {
    v.iter()
        .scan(0u64, |s, x| {
            *s += x;
            Some(*s)
        })
        .collect()
}

#[test]
fn test_scan_indexed_adaptors() {
    let op = |a: &u64, b: &u64| *a + *b;
    for len in [0usize, 1, 2, 7, 100, 1000, 4097, 100_003] {
        let v: Vec<u64> = (0..len as u64).map(|i| i * 3 % 11).collect();
        let want = seq_prefix_sums(&v);
        for min_len in [1usize, 3, 64, usize::MAX] {
            let scan = || v.par_iter().copied().with_min_len(min_len).scan(op, 0);
            assert_eq!(scan().len(), len);
            assert_eq!(scan().opt_len(), Some(len));

            let mut out = Vec::new();
            scan().collect_into_vec(&mut out);
            assert_eq!(out, want, "collect_into_vec len={len} min_len={min_len}");

            // Splits that don't line up with phase-1 chunk boundaries.
            let got: Vec<u64> = scan().with_max_len(7).collect();
            assert_eq!(got, want, "with_max_len len={len} min_len={min_len}");

            // `zip` and `rev` go through the producer's sequential iterator.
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
fn test_scan_non_commutative() {
    // String concatenation is associative but not commutative, so any
    // ordering mistake in either phase shows up in the output.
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
    for min_len in [1usize, 17, 500] {
        let got: Vec<String> = v
            .par_iter()
            .cloned()
            .with_min_len(min_len)
            .scan(|a, b| format!("{a}{b}"), String::new())
            .with_max_len(13)
            .collect();
        assert_eq!(got, want, "min_len={min_len}");
    }
}
