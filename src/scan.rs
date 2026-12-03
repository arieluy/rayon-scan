use rayon::iter::plumbing::*;
use rayon::prelude::*;
use std::collections::LinkedList;
use std::time::{Duration, Instant};

pub(super) fn scan<PI, P, T>(pi: PI, scan_op: P, id: T) -> Scan<T, P>
where
    PI: ParallelIterator<Item = T>,
    P: Fn(&T, &T) -> T + Send + Sync,
    T: Send + Sync,
{
    let list = scan_p1(pi, &scan_op);
    let data: Vec<Vec<T>> = list.into_iter().collect();
    let offsets = compute_offsets(&data, &scan_op, id);
    Scan::new(data, offsets, scan_op)
}

// The offsets are computed sequentially until this much time has passed, and
// the rest in parallel. With cheap ops (e.g. integer addition) the sequential
// loop finishes well inside the budget, so we never pay tens of microseconds
// to wake the thread pool for a few microseconds of work. With expensive ops
// (e.g. matrix products) we switch to parallel after a bounded delay.
const PARALLEL_AFTER: Duration = Duration::from_micros(50);

// After the first few iterations, only read the clock this often. Must be a
// power of two.
const CLOCK_CHECK_INTERVAL: usize = 16;

// `Instant::now()` panics on targets without a clock, such as
// wasm32-unknown-unknown. There, offsets are always computed sequentially.
const HAS_CLOCK: bool = !cfg!(all(target_family = "wasm", target_os = "unknown"));

// Compute the offset of each chunk: `offsets[i]` is the reduction of every
// element before chunk `i`, i.e. an exclusive scan over the chunk totals (the
// last value of each chunk). `offsets[0]` is `id`.
fn compute_offsets<P, T>(data: &[Vec<T>], scan_op: &P, id: T) -> Vec<T>
where
    P: Fn(&T, &T) -> T + Sync,
    T: Send + Sync,
{
    let num_chunks = data.len();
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
        let next = scan_op(&offsets[i - 1], chunk_total(&data[i - 1]));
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
        let rest = offsets_parallel(&data[done - 1..num_chunks - 1], &offsets[done - 1], scan_op);
        offsets.extend(rest);
    }
    offsets
}

// Given chunks `c[0..m]` and a starting offset `base`, returns `out[0..m]`
// with `out[j] = base ⊕ total(c[0]) ⊕ ... ⊕ total(c[j])`.
//
// Blocked parallel scan: reduce blocks of chunk totals in parallel, scan the
// block sums sequentially, then scan within each block in parallel. With
// blocks of about sqrt(2m) chunks, the sequential part is O(sqrt(m)) ops.
fn offsets_parallel<P, T>(chunks: &[Vec<T>], base: &T, scan_op: &P) -> Vec<T>
where
    P: Fn(&T, &T) -> T + Sync,
    T: Send + Sync,
{
    // At least 2, so that every block except the last has an owned sum
    // (`T` isn't `Clone`). The last block's sum is never needed.
    if chunks.is_empty() {
        return Vec::new();
    }
    let block_len = (((2 * chunks.len()) as f64).sqrt() as usize).max(2);
    let blocks: Vec<&[Vec<T>]> = chunks.chunks(block_len).collect();

    let sums: Vec<T> = blocks[..blocks.len() - 1]
        .par_iter()
        .map(|block| {
            let mut acc = scan_op(chunk_total(&block[0]), chunk_total(&block[1]));
            for chunk in &block[2..] {
                acc = scan_op(&acc, chunk_total(chunk));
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

    let parts: Vec<Vec<T>> = blocks
        .par_iter()
        .enumerate()
        .map(|(b, block)| {
            let block_base = if b == 0 { base } else { &block_prefixes[b - 1] };
            let mut out: Vec<T> = Vec::with_capacity(block.len());
            for chunk in block.iter() {
                let prev = out.last().unwrap_or(block_base);
                let next = scan_op(prev, chunk_total(chunk));
                out.push(next);
            }
            out
        })
        .collect();
    parts.into_iter().flatten().collect()
}

fn chunk_total<T>(chunk: &[T]) -> &T {
    chunk
        .last()
        .expect("chunks are never empty: ScanP1Folder::complete drops empty ones")
}

/******* scan part 1: consumer ******/

// Breaks the iterator into pieces and performs sequential scan on each
// Returns intermediate data, a LinkedList of the result of each seq scan
fn scan_p1<'a, PI, P, T>(pi: PI, scan_op: &'a P) -> LinkedList<Vec<T>>
where
    PI: ParallelIterator<Item = T>,
    P: Fn(&T, &T) -> T + Send + Sync,
    T: Send,
{
    let consumer = ScanP1Consumer { scan_op };
    pi.drive_unindexed(consumer)
}

struct ScanP1Consumer<'p, P> {
    scan_op: &'p P,
}

impl<'p, P: Send> ScanP1Consumer<'p, P> {
    fn new(scan_op: &'p P) -> ScanP1Consumer<'p, P> {
        ScanP1Consumer { scan_op }
    }
}

impl<'p, T, P: 'p> Consumer<T> for ScanP1Consumer<'p, P>
where
    T: Send,
    P: Fn(&T, &T) -> T + Send + Sync,
{
    type Folder = ScanP1Folder<'p, T, P>;
    type Reducer = ScanP1Reducer;
    type Result = LinkedList<Vec<T>>;

    fn split_at(self, _index: usize) -> (Self, Self, Self::Reducer) {
        (
            ScanP1Consumer::new(self.scan_op),
            ScanP1Consumer::new(self.scan_op),
            ScanP1Reducer,
        )
    }

    fn into_folder(self) -> Self::Folder {
        ScanP1Folder {
            vec: Vec::new(),
            scan_op: self.scan_op,
        }
    }

    fn full(&self) -> bool {
        false
    }
}

impl<'p, T, P: 'p> UnindexedConsumer<T> for ScanP1Consumer<'p, P>
where
    T: Send,
    P: Fn(&T, &T) -> T + Send + Sync,
{
    fn split_off_left(&self) -> Self {
        Self {
            scan_op: self.scan_op,
        }
    }

    fn to_reducer(&self) -> Self::Reducer {
        ScanP1Reducer
    }
}

struct ScanP1Folder<'p, T, P> {
    vec: Vec<T>,
    scan_op: &'p P,
}

impl<'p, T, P> Folder<T> for ScanP1Folder<'p, T, P>
where
    P: Fn(&T, &T) -> T + 'p,
{
    type Result = LinkedList<Vec<T>>;

    fn consume(mut self, item: T) -> Self {
        let next = match self.vec.last() {
            None => item,
            Some(prev) => (self.scan_op)(prev, &item),
        };
        self.vec.push(next);
        self
    }

    // Rayon's default `consume_iter` calls `consume` once per item, which moves
    // `self` by value and re-reads `self.vec.last()` on every element. Instead,
    // reserve up front and keep the running accumulator in a local.
    fn consume_iter<I>(mut self, iter: I) -> Self
    where
        I: IntoIterator<Item = T>,
    {
        let mut iter = iter.into_iter();
        self.vec.reserve(iter.size_hint().0);
        let mut acc = match self.vec.pop() {
            Some(last) => last,
            None => match iter.next() {
                Some(first) => first,
                None => return self,
            },
        };
        for item in iter {
            let next = (self.scan_op)(&acc, &item);
            self.vec.push(std::mem::replace(&mut acc, next));
        }
        self.vec.push(acc);
        self
    }

    fn complete(self) -> Self::Result {
        let mut list = LinkedList::new();
        if !self.vec.is_empty() {
            list.push_back(self.vec);
        }
        list
    }

    fn full(&self) -> bool {
        false
    }
}

struct ScanP1Reducer;

impl<T> Reducer<LinkedList<T>> for ScanP1Reducer {
    fn reduce(self, mut left: LinkedList<T>, mut right: LinkedList<T>) -> LinkedList<T> {
        left.append(&mut right);
        left
    }
}

/*********** scan part 2: producer **********/

#[derive(Debug)]
pub struct Scan<T, P> {
    data: Vec<Vec<T>>,
    offsets: Vec<T>,
    // starts[i] is the global index of data[i][0]; starts[data.len()] is the
    // total length. Lets phase 2 split at any index, not only chunk boundaries.
    starts: Vec<usize>,
    scan_op: P,
}

impl<T, P> Scan<T, P>
where
    T: Send + Sync,
    P: Fn(&T, &T) -> T + Send + Sync,
{
    pub(super) fn new(data: Vec<Vec<T>>, offsets: Vec<T>, scan_op: P) -> Self {
        let mut starts = Vec::with_capacity(data.len() + 1);
        let mut start = 0;
        starts.push(start);
        for chunk in &data {
            start += chunk.len();
            starts.push(start);
        }
        Scan {
            data,
            offsets,
            starts,
            scan_op,
        }
    }
}

impl<T, P> ParallelIterator for Scan<T, P>
where
    T: Send + Sync,
    P: Fn(&T, &T) -> T + Send + Sync,
{
    type Item = T;

    fn drive_unindexed<C>(self, consumer: C) -> C::Result
    where
        C: UnindexedConsumer<Self::Item>,
    {
        bridge(self, consumer)
    }

    fn opt_len(&self) -> Option<usize> {
        Some(self.len())
    }
}

impl<T, P> IndexedParallelIterator for Scan<T, P>
where
    T: Send + Sync,
    P: Fn(&T, &T) -> T + Send + Sync,
{
    fn len(&self) -> usize {
        // `starts` always has at least one element (the leading 0).
        *self.starts.last().unwrap()
    }

    fn drive<C>(self, consumer: C) -> C::Result
    where
        C: Consumer<Self::Item>,
    {
        bridge(self, consumer)
    }

    fn with_producer<CB>(self, callback: CB) -> CB::Output
    where
        CB: ProducerCallback<Self::Item>,
    {
        let len = self.len();
        // Don't split phase 2 more finely than phase 1 was split: the
        // average chunk size reflects the granularity the caller asked for
        // (e.g. via `with_min_len` on the input). Cap it so that a few large
        // chunks still leave enough pieces to balance across the pool.
        let avg_chunk = len / self.data.len().max(1);
        let balance_cap = len / (4 * rayon::current_num_threads());
        let min_len = avg_chunk.min(balance_cap).max(1);
        let output = callback.callback(ScanP2Producer {
            data: &self.data,
            offsets: &self.offsets,
            starts: &self.starts,
            lo: 0,
            hi: len,
            min_len,
            scan_op: &self.scan_op,
        });
        drop_chunks(self.data, len);
        output
    }
}

// Below this many elements, phase-1 data is dropped on the calling thread:
// waking the pool would cost more than the drops themselves.
const PARALLEL_DROP_MIN_LEN: usize = 1 << 17;

// Drop phase-1 data. For types with drop glue (`String`, `Box`, matrices, ...)
// freeing every intermediate value on one thread can take a large share of
// the whole scan, so do it in parallel for large inputs.
fn drop_chunks<T: Send>(data: Vec<Vec<T>>, len: usize) {
    if std::mem::needs_drop::<T>() && len >= PARALLEL_DROP_MIN_LEN {
        data.into_par_iter()
            .for_each(|chunk| chunk.into_par_iter().for_each(drop));
    }
}

/// Produces the global index range `lo..hi` of the final scan. Item `g` in
/// chunk `c` is `scan_op(offsets[c], data[c][g - starts[c]])`.
struct ScanP2Producer<'a, T, P> {
    data: &'a [Vec<T>],
    offsets: &'a [T],
    starts: &'a [usize],
    lo: usize,
    hi: usize,
    min_len: usize,
    scan_op: &'a P,
}

// Manual impls: derive would require `T: Copy` and `P: Copy`.
impl<'a, T, P> Clone for ScanP2Producer<'a, T, P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T, P> Copy for ScanP2Producer<'a, T, P> {}

impl<'a, T, P> ScanP2Producer<'a, T, P> {
    /// Index of the chunk containing global index `g` (requires `g < len`).
    fn chunk_of(&self, g: usize) -> usize {
        self.starts.partition_point(|&s| s <= g) - 1
    }
}

impl<'a, T, P> Producer for ScanP2Producer<'a, T, P>
where
    T: Send + Sync,
    P: Fn(&T, &T) -> T + Send + Sync,
{
    type Item = T;
    type IntoIter = ScanP2Iter<'a, T, P>;

    fn into_iter(self) -> Self::IntoIter {
        let (front, back) = if self.lo < self.hi {
            (self.chunk_of(self.lo), self.chunk_of(self.hi - 1))
        } else {
            (0, 0)
        };
        ScanP2Iter {
            producer: self,
            front,
            back,
        }
    }

    fn min_len(&self) -> usize {
        self.min_len
    }

    fn split_at(self, index: usize) -> (Self, Self) {
        let mid = self.lo + index;
        (
            ScanP2Producer { hi: mid, ..self },
            ScanP2Producer { lo: mid, ..self },
        )
    }

    // Fast path used by most consumers: one `consume_iter` per chunk, over a
    // plain slice iterator with an exact size hint.
    fn fold_with<F>(self, mut folder: F) -> F
    where
        F: Folder<Self::Item>,
    {
        if self.lo >= self.hi {
            return folder;
        }
        let scan_op = self.scan_op;
        let mut chunk = self.chunk_of(self.lo);
        let mut g = self.lo;
        while g < self.hi && !folder.full() {
            let start = self.starts[chunk];
            let end = self.starts[chunk + 1].min(self.hi);
            let offset = &self.offsets[chunk];
            let items = &self.data[chunk][g - start..end - start];
            folder = folder.consume_iter(items.iter().map(|x| scan_op(offset, x)));
            g = end;
            chunk += 1;
        }
        folder
    }
}

/// Sequential iterator over a `ScanP2Producer`'s range, used by adaptors that
/// need `Producer::into_iter` (e.g. `zip`, `rev`).
struct ScanP2Iter<'a, T, P> {
    producer: ScanP2Producer<'a, T, P>,
    front: usize, // chunk containing `producer.lo`
    back: usize,  // chunk containing `producer.hi - 1`
}

impl<'a, T, P> Iterator for ScanP2Iter<'a, T, P>
where
    P: Fn(&T, &T) -> T,
{
    type Item = T;

    fn next(&mut self) -> Option<T> {
        let p = &mut self.producer;
        if p.lo >= p.hi {
            return None;
        }
        while p.lo >= p.starts[self.front + 1] {
            self.front += 1;
        }
        let x = &p.data[self.front][p.lo - p.starts[self.front]];
        p.lo += 1;
        Some((p.scan_op)(&p.offsets[self.front], x))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.producer.hi - self.producer.lo;
        (n, Some(n))
    }
}

impl<'a, T, P> DoubleEndedIterator for ScanP2Iter<'a, T, P>
where
    P: Fn(&T, &T) -> T,
{
    fn next_back(&mut self) -> Option<T> {
        let p = &mut self.producer;
        if p.lo >= p.hi {
            return None;
        }
        p.hi -= 1;
        while p.hi < p.starts[self.back] {
            self.back -= 1;
        }
        let x = &p.data[self.back][p.hi - p.starts[self.back]];
        Some((p.scan_op)(&p.offsets[self.back], x))
    }
}

impl<'a, T, P> ExactSizeIterator for ScanP2Iter<'a, T, P> where P: Fn(&T, &T) -> T {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_parallel_matches_sequential() {
        // Non-commutative op, so misordered blocks show up.
        let concat = |a: &String, b: &String| format!("{a}{b}");
        for m in 0..300 {
            let chunks: Vec<Vec<String>> = (0..m)
                .map(|i| vec![String::new(), format!("{},", i)])
                .collect();
            let base = String::from("base:");
            let mut want = Vec::new();
            let mut acc = base.clone();
            for c in &chunks {
                acc = concat(&acc, c.last().unwrap());
                want.push(acc.clone());
            }
            assert_eq!(offsets_parallel(&chunks, &base, &concat), want, "m={m}");
        }
    }
}
