//! Chunk offsets: the exclusive scan over per-chunk totals that connects
//! phase 1 (scan each chunk) to phase 2 (add each chunk's offset). Shared by
//! `scan` and `scan_uncached`.

use rayon::prelude::*;
use std::time::{Duration, Instant};

// The offsets are computed sequentially until this much time has passed, and
// the rest in parallel. With cheap ops (e.g. integer addition) the sequential
// loop finishes well inside the budget, so we never pay tens of microseconds
// to wake the thread pool for a few microseconds of work. With expensive ops
// (e.g. matrix products) we switch to parallel after a bounded delay.
const PARALLEL_AFTER: Duration = Duration::from_micros(50);

// Reading the clock costs more than a cheap op, so after the first few
// iterations only read it this often. Must be a power of two.
const CLOCK_CHECK_INTERVAL: usize = 16;

// `Instant::now()` panics on targets without a clock, such as
// wasm32-unknown-unknown. There, offsets are always computed sequentially.
const HAS_CLOCK: bool = !cfg!(all(target_family = "wasm", target_os = "unknown"));

/// Returns the offset of each of `num_chunks` chunks: `offsets[0]` is `id`
/// and `offsets[i] = offsets[i - 1] ⊕ total(i - 1)`, where `total(i)` is the
/// reduction of chunk `i`. `total(num_chunks - 1)` is never called.
pub(crate) fn chunk_offsets<'a, T, P, F>(num_chunks: usize, total: F, scan_op: &P, id: T) -> Vec<T>
where
    T: Send + Sync + 'a,
    P: Fn(&T, &T) -> T + Sync,
    F: Fn(usize) -> &'a T + Sync,
{
    let mut offsets: Vec<T> = Vec::with_capacity(num_chunks);
    if num_chunks == 0 {
        return offsets;
    }
    offsets.push(id);

    // Only start the clock if going parallel is possible and could help.
    let start = if HAS_CLOCK && rayon::current_num_threads() > 1 {
        Some(Instant::now())
    } else {
        None
    };
    while offsets.len() < num_chunks {
        let i = offsets.len();
        let next = scan_op(&offsets[i - 1], total(i - 1));
        offsets.push(next);
        if let Some(start) = start {
            let check_clock = i.is_power_of_two() || i & (CLOCK_CHECK_INTERVAL - 1) == 0;
            if check_clock && start.elapsed() > PARALLEL_AFTER {
                break;
            }
        }
    }

    let done = offsets.len();
    if done < num_chunks {
        let rest = offsets_parallel(
            done - 1..num_chunks - 1,
            &total,
            &offsets[done - 1],
            scan_op,
        );
        offsets.extend(rest);
    }
    offsets
}

/// Given chunk indices `lo..hi` and a starting offset `base`, returns `out`
/// with `out[j] = base ⊕ total(lo) ⊕ ... ⊕ total(lo + j)`.
///
/// Blocked parallel scan: reduce blocks of chunk totals in parallel, scan the
/// block sums sequentially, then scan within each block in parallel. With
/// blocks of about sqrt(2m) chunks, the sequential part is O(sqrt(m)) ops.
fn offsets_parallel<'a, T, P, F>(
    range: std::ops::Range<usize>,
    total: &F,
    base: &T,
    scan_op: &P,
) -> Vec<T>
where
    T: Send + Sync + 'a,
    P: Fn(&T, &T) -> T + Sync,
    F: Fn(usize) -> &'a T + Sync,
{
    let m = range.len();
    if m == 0 {
        return Vec::new();
    }
    // At least 2, so that every block except the last has an owned sum
    // (`T` isn't `Clone`). The last block's sum is never needed.
    let block_len = (((2 * m) as f64).sqrt() as usize).max(2);
    let num_blocks = m.div_ceil(block_len);
    let block = |b: usize| {
        let lo = range.start + b * block_len;
        lo..(lo + block_len).min(range.end)
    };

    let sums: Vec<T> = (0..num_blocks - 1)
        .into_par_iter()
        .map(|b| {
            let r = block(b);
            let mut acc = scan_op(total(r.start), total(r.start + 1));
            for i in r.start + 2..r.end {
                acc = scan_op(&acc, total(i));
            }
            acc
        })
        .collect();

    // block_prefixes[b] is the offset before block b + 1.
    let mut block_prefixes: Vec<T> = Vec::with_capacity(sums.len());
    for sum in &sums {
        let prev = block_prefixes.last().unwrap_or(base);
        let next = scan_op(prev, sum);
        block_prefixes.push(next);
    }

    let parts: Vec<Vec<T>> = (0..num_blocks)
        .into_par_iter()
        .map(|b| {
            let block_base = if b == 0 { base } else { &block_prefixes[b - 1] };
            let r = block(b);
            let mut out: Vec<T> = Vec::with_capacity(r.len());
            for i in r {
                let prev = out.last().unwrap_or(block_base);
                let next = scan_op(prev, total(i));
                out.push(next);
            }
            out
        })
        .collect();
    parts.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Non-commutative op, so misordered blocks show up.
    fn concat(a: &String, b: &String) -> String {
        format!("{a}{b}")
    }

    #[test]
    fn offsets_parallel_matches_sequential() {
        for m in 0..300 {
            for lo in [0, 3] {
                let totals: Vec<String> = (0..lo + m).map(|i| format!("{i},")).collect();
                let base = String::from("base:");
                let mut want = Vec::new();
                let mut acc = base.clone();
                for t in &totals[lo..] {
                    acc = concat(&acc, t);
                    want.push(acc.clone());
                }
                let got = offsets_parallel(lo..lo + m, &|i| &totals[i], &base, &concat);
                assert_eq!(got, want, "m={m} lo={lo}");
            }
        }
    }

    #[test]
    fn chunk_offsets_switches_to_parallel() {
        // Slow enough that the sequential budget runs out partway through.
        let slow = |a: &String, b: &String| {
            std::thread::sleep(Duration::from_micros(20));
            concat(a, b)
        };
        let totals: Vec<String> = (0..200).map(|i| format!("{i},")).collect();
        let mut want = vec![String::new()];
        for t in &totals[..totals.len() - 1] {
            want.push(concat(want.last().unwrap(), t));
        }
        let got = chunk_offsets(totals.len(), |i| &totals[i], &slow, String::new());
        assert_eq!(got, want);
    }

    #[test]
    fn chunk_offsets_over_budget_after_one_op() {
        // The first clock check already exceeds the budget: with 2 chunks
        // nothing is left to do in parallel, with more the rest starts at 1.
        let slow = |a: &String, b: &String| {
            std::thread::sleep(PARALLEL_AFTER + Duration::from_micros(10));
            concat(a, b)
        };
        for n in 0..6 {
            let totals: Vec<String> = (0..n).map(|i| format!("{i},")).collect();
            let want: Vec<String> = (0..n).map(|i| totals[..i].concat()).collect();
            let got = chunk_offsets(n, |i| &totals[i], &slow, String::new());
            assert_eq!(got, want, "n={n}");
        }
    }
}
