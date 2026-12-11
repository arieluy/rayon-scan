use crate::offsets::chunk_offsets;
use rayon::iter::plumbing::*;
use rayon::prelude::*;
use std::collections::LinkedList;
use std::mem::MaybeUninit;
use std::ops::Range;

/// Parallel prefix scan implementation:
///
/// 1. Consumer: Splits the iterator into chunks and (in parallel)
///    performs a sequential scan on each chunk.
/// 2. Offsets: Takes the last element of each chunk and scans these
///    elements -> writes to `offsets`. Sequential, unless the op is
///    expensive enough that it pays to finish in parallel.
/// 3. Producer: Applies the offsets to the corresponding chunk to compute
///    the final result.
///
/// Steps 1 and 3 are O(n), step 2 is O(#chunks), so it is best to limit the
/// number of chunks.
pub(super) fn scan<PI, P, T>(pi: PI, scan_op: P, id: T) -> Scan<T, P>
where
    PI: ParallelIterator<Item = T>,
    P: Fn(&T, &T) -> T + Send + Sync,
    T: Send + Sync,
{
    // Similarly to rayon's `collect` implementation, use opt_len() to
    // detect if `pi` is indexed, and run a more performant version
    // (if specialization is stabilized, we can switch to using that)
    let (data, chunks) = match pi.opt_len() {
        Some(len) => scan_p1_indexed(pi, &scan_op, len),
        None => scan_p1_unindexed(pi, &scan_op),
    };
    let offsets = compute_offsets(&data, &chunks, &scan_op, id);
    Scan {
        data,
        chunks,
        offsets,
        scan_op,
    }
}

/// Compute the offset for each chunk: an exclusive scan over the last value
/// of each chunk
fn compute_offsets<P, T>(data: &[T], chunks: &[usize], scan_op: &P, id: T) -> Vec<T>
where
    P: Fn(&T, &T) -> T + Sync,
    T: Send + Sync,
{
    chunk_offsets(chunks.len(), |i| &data[chunks[i + 1] - 1], scan_op, id)
}

/******* scan part 1, consumer ******/

/// Breaks the iterator into chunks and performs sequential scan on each
/// Each leaf consumer writes the result into a pre-allocated Vec
fn scan_p1_indexed<PI, P, T>(pi: PI, scan_op: &P, len: usize) -> (Vec<T>, Vec<usize>)
where
    PI: ParallelIterator<Item = T>,
    P: Fn(&T, &T) -> T + Send + Sync,
    T: Send,
{
    let mut data: Vec<T> = Vec::with_capacity(len);
    let ranges = pi.drive_unindexed(ScanP1IndexedConsumer {
        scan_op,
        target: &mut data.spare_capacity_mut()[..len],
        start: 0,
    });

    // Check that all data has been written before calling set_len
    let mut chunks = Vec::with_capacity(ranges.len());
    let mut expected = 0;
    for r in &ranges {
        assert_eq!(r.start, expected, "scan: indexed iterator left a gap");
        chunks.push(r.start);
        expected = r.end;
    }
    assert_eq!(expected, len, "scan: expected {len} items, got {expected}");
    // SAFETY: we checked that data has been initialized above
    unsafe { data.set_len(len) };
    (data, chunks)
}

struct ScanP1IndexedConsumer<'c, P, T> {
    scan_op: &'c P,
    target: &'c mut [MaybeUninit<T>],
    start: usize,
}

impl<'c, T, P> Consumer<T> for ScanP1IndexedConsumer<'c, P, T>
where
    T: Send,
    P: Fn(&T, &T) -> T + Send + Sync,
{
    type Folder = ScanP1IndexedFolder<'c, T, P>;
    type Reducer = ScanP1IndexedReducer;
    type Result = Vec<Range<usize>>;

    fn split_at(self, index: usize) -> (Self, Self, Self::Reducer) {
        let (left, right) = self.target.split_at_mut(index);
        (
            ScanP1IndexedConsumer {
                scan_op: self.scan_op,
                target: left,
                start: self.start,
            },
            ScanP1IndexedConsumer {
                scan_op: self.scan_op,
                target: right,
                start: self.start + index,
            },
            ScanP1IndexedReducer,
        )
    }

    fn into_folder(self) -> Self::Folder {
        ScanP1IndexedFolder {
            scan_op: self.scan_op,
            target: self.target,
            start: self.start,
            written: 0,
            acc: None,
        }
    }

    fn full(&self) -> bool {
        false
    }
}

impl<'c, T, P> UnindexedConsumer<T> for ScanP1IndexedConsumer<'c, P, T>
where
    T: Send,
    P: Fn(&T, &T) -> T + Send + Sync,
{
    // We only create ScanP1IndexedConsumer when using an indexed iterator
    // but since we don't have specialization, the compiler doesn't know that
    fn split_off_left(&self) -> Self {
        unreachable!("ScanP1IndexedConsumer must be driven as an indexed consumer")
    }

    fn to_reducer(&self) -> Self::Reducer {
        ScanP1IndexedReducer
    }
}

struct ScanP1IndexedFolder<'c, T, P> {
    scan_op: &'c P,
    target: &'c mut [MaybeUninit<T>],
    start: usize,
    written: usize,
    acc: Option<T>,
}

impl<'c, T, P> Folder<T> for ScanP1IndexedFolder<'c, T, P>
where
    P: Fn(&T, &T) -> T,
{
    type Result = Vec<Range<usize>>;

    // Keep accumulator `acc` so that the value lives in a register
    // rather than doing a save/load
    fn consume(mut self, item: T) -> Self {
        let next = match self.acc.take() {
            None => item,
            Some(prev) => {
                let next = (self.scan_op)(&prev, &item);
                self.target[self.written].write(prev);
                self.written += 1;
                next
            }
        };
        self.acc = Some(next);
        self
    }

    // Rayon's default `consume_iter` calls `consume` once per item, which
    // moves `self` and branches on `acc` every time. Keep `acc` and the write
    // position in locals for the whole run instead.
    fn consume_iter<I>(mut self, iter: I) -> Self
    where
        I: IntoIterator<Item = T>,
    {
        let mut iter = iter.into_iter();
        let mut acc = match self.acc.take() {
            Some(acc) => acc,
            None => match iter.next() {
                Some(first) => first,
                None => return self,
            },
        };
        // Zip with the remaining slots rather than indexing, so there is no
        // bounds check per item. If the iterator had more items than slots,
        // `complete` panics when it writes the last `acc` past the end.
        let mut written = 0;
        let slots = self.target[self.written..].iter_mut();
        for (slot, item) in slots.zip(iter) {
            let next = (self.scan_op)(&acc, &item);
            slot.write(std::mem::replace(&mut acc, next));
            written += 1;
        }
        self.written += written;
        self.acc = Some(acc);
        self
    }

    // returns a Vec holding one chunk range, not a Vec of indices
    #[allow(clippy::single_range_in_vec_init)]
    fn complete(mut self) -> Self::Result {
        if let Some(last) = self.acc.take() {
            self.target[self.written].write(last);
            self.written += 1;
        }
        if self.written == 0 {
            Vec::new()
        } else {
            vec![self.start..self.start + self.written]
        }
    }

    fn full(&self) -> bool {
        false
    }
}

struct ScanP1IndexedReducer;

impl Reducer<Vec<Range<usize>>> for ScanP1IndexedReducer {
    fn reduce(
        self,
        mut left: Vec<Range<usize>>,
        mut right: Vec<Range<usize>>,
    ) -> Vec<Range<usize>> {
        left.append(&mut right);
        left
    }
}

/******* scan part 1, unindexed: LinkedList<Vec<T>>, then flatten ******/

/// Breaks the iterator into chunks and performs sequential scan on each
/// Each leaf consumer saves the sequential scan result into a Vec
/// The folder combines them into a LinkedList of Vec
fn scan_p1_unindexed<PI, P, T>(pi: PI, scan_op: &P) -> (Vec<T>, Vec<usize>)
where
    PI: ParallelIterator<Item = T>,
    P: Fn(&T, &T) -> T + Send + Sync,
    T: Send,
{
    let list = pi.drive_unindexed(ScanP1Consumer { scan_op });

    // Flatten into the same representation as the indexed path
    let len = list.iter().map(Vec::len).sum();
    let mut data = Vec::with_capacity(len);
    let mut chunks: Vec<usize> = Vec::with_capacity(list.len());
    for mut v in list {
        chunks.push(data.len());
        data.append(&mut v);
    }
    (data, chunks)
}

struct ScanP1Consumer<'p, P> {
    scan_op: &'p P,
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
            ScanP1Consumer {
                scan_op: self.scan_op,
            },
            ScanP1Consumer {
                scan_op: self.scan_op,
            },
            ScanP1Reducer,
        )
    }

    fn into_folder(self) -> Self::Folder {
        ScanP1Folder {
            vec: Vec::new(),
            acc: None,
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
        ScanP1Consumer {
            scan_op: self.scan_op,
        }
    }

    fn to_reducer(&self) -> Self::Reducer {
        ScanP1Reducer
    }
}

struct ScanP1Folder<'p, T, P> {
    vec: Vec<T>,
    acc: Option<T>,
    scan_op: &'p P,
}

impl<'p, T, P> Folder<T> for ScanP1Folder<'p, T, P>
where
    P: Fn(&T, &T) -> T + 'p,
{
    type Result = LinkedList<Vec<T>>;

    fn consume(mut self, item: T) -> Self {
        let next = match self.acc.take() {
            None => item,
            Some(prev) => {
                let next = (self.scan_op)(&prev, &item);
                self.vec.push(prev);
                next
            }
        };
        self.acc = Some(next);
        self
    }

    // Same as `ScanP1IndexedFolder::consume_iter`, and reserve up front.
    fn consume_iter<I>(mut self, iter: I) -> Self
    where
        I: IntoIterator<Item = T>,
    {
        let mut iter = iter.into_iter();
        self.vec.reserve(iter.size_hint().0);
        let mut acc = match self.acc.take() {
            Some(acc) => acc,
            None => match iter.next() {
                Some(first) => first,
                None => return self,
            },
        };
        for item in iter {
            let next = (self.scan_op)(&acc, &item);
            self.vec.push(std::mem::replace(&mut acc, next));
        }
        self.acc = Some(acc);
        self
    }

    fn complete(mut self) -> Self::Result {
        if let Some(last) = self.acc.take() {
            self.vec.push(last);
        }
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
    data: Vec<T>,
    chunks: Vec<usize>,
    offsets: Vec<T>,
    scan_op: P,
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

    // scan always produces an IndexedParallelIterator
    // even for unindexed input
    fn opt_len(&self) -> Option<usize> {
        Some(self.data.len())
    }
}

impl<T, P> IndexedParallelIterator for Scan<T, P>
where
    T: Send + Sync,
    P: Fn(&T, &T) -> T + Send + Sync,
{
    fn drive<C>(self, consumer: C) -> C::Result
    where
        C: Consumer<Self::Item>,
    {
        bridge(self, consumer)
    }

    fn len(&self) -> usize {
        self.data.len()
    }

    fn with_producer<CB>(self, callback: CB) -> CB::Output
    where
        CB: ProducerCallback<Self::Item>,
    {
        // Unlike adapters such as `map` or `zip`, there is no inner producer
        // to wrap: the input was consumed in phase 1 and `self` owns the
        // results, so the producer just borrows them for the callback.
        //
        // Don't split phase 2 more finely than phase 1 was split: the
        // average chunk size reflects the granularity the caller asked for
        // (e.g. via `with_min_len` on the input). Cap it so that a few large
        // chunks still leave enough pieces to balance across the pool.
        let len = self.data.len();
        let avg_chunk = len / self.chunks.len().max(1);
        let balance_cap = len / (4 * rayon::current_num_threads());
        let min_len = avg_chunk.min(balance_cap).max(1);
        let output = callback.callback(ScanProducer {
            data: &self.data,
            start: 0,
            chunks: &self.chunks,
            offsets: &self.offsets,
            min_len,
            scan_op: &self.scan_op,
        });
        drop_data(self.data);
        output
    }
}

// Below this many elements, phase-1 data is dropped on the calling thread:
// waking the pool would cost more than the drops themselves.
const PARALLEL_DROP_MIN_LEN: usize = 1 << 17;

// Drop phase-1 data. For types with drop glue (`String`, `Box`, matrices, ...)
// freeing every intermediate value on one thread can take a large share of
// the whole scan, so do it in parallel for large inputs.
fn drop_data<T: Send>(data: Vec<T>) {
    if std::mem::needs_drop::<T>() && data.len() >= PARALLEL_DROP_MIN_LEN {
        data.into_par_iter().for_each(drop);
    }
}

/// Produces `scan_op(offsets[k], data[i])` for each `i` in its slice, where
/// `k` is the chunk containing `i`.
struct ScanProducer<'a, T, P> {
    data: &'a [T],
    start: usize,
    chunks: &'a [usize],
    offsets: &'a [T],
    min_len: usize,
    scan_op: &'a P,
}

impl<'a, T, P> Producer for ScanProducer<'a, T, P>
where
    T: Send + Sync,
    P: Fn(&T, &T) -> T + Send + Sync,
{
    type Item = T;
    type IntoIter = ScanIter<'a, T, P>;

    fn into_iter(self) -> Self::IntoIter {
        ScanIter {
            front: 0,
            back: self.data.len(),
            front_chunk: 0,
            back_chunk: self.chunks.len().saturating_sub(1),
            data: self.data,
            start: self.start,
            chunks: self.chunks,
            offsets: self.offsets,
            scan_op: self.scan_op,
        }
    }

    fn min_len(&self) -> usize {
        self.min_len
    }

    /// Split at any element. If the element falls in the middle of a chunk,
    /// give a ref to that chunk & offset to each side
    fn split_at(self, index: usize) -> (Self, Self) {
        let (data_l, data_r) = self.data.split_at(index);
        let mid = self.start + index;
        // Number of chunks starting at or before `mid` - 1 = chunk containing `mid`.
        let k = self.chunks.partition_point(|&s| s <= mid).saturating_sub(1);
        let keep = (k + 1).min(self.chunks.len());
        (
            ScanProducer {
                data: data_l,
                start: self.start,
                chunks: &self.chunks[..keep],
                offsets: &self.offsets[..keep],
                min_len: self.min_len,
                scan_op: self.scan_op,
            },
            ScanProducer {
                data: data_r,
                start: mid,
                chunks: &self.chunks[k.min(self.chunks.len())..],
                offsets: &self.offsets[k.min(self.offsets.len())..],
                min_len: self.min_len,
                scan_op: self.scan_op,
            },
        )
    }

    fn fold_with<F>(self, mut folder: F) -> F
    where
        F: Folder<Self::Item>,
    {
        let end = self.start + self.data.len();
        for (k, offset) in self.offsets.iter().enumerate() {
            // compute boundaries of this chunk
            let lo = self.chunks[k].max(self.start);
            if lo >= end {
                break;
            }
            let hi = self.chunks.get(k + 1).map_or(end, |&next| next.min(end));
            let segment = &self.data[lo - self.start..hi - self.start];

            // compute x => offset + x for this chunk
            folder = folder.consume_iter(segment.iter().map(|x| (self.scan_op)(offset, x)));
            if folder.full() {
                break;
            }
        }
        folder
    }
}

/// Sequential iterator for consumers that need `Producer::into_iter`
/// (e.g. `zip`, `rev`, `enumerate`). Two cursors walk inward, each tracking
/// which chunk it is in.
pub struct ScanIter<'a, T, P> {
    data: &'a [T],
    start: usize,
    chunks: &'a [usize],
    offsets: &'a [T],
    scan_op: &'a P,
    front: usize,
    back: usize,
    front_chunk: usize,
    back_chunk: usize,
}

impl<'a, T, P> Iterator for ScanIter<'a, T, P>
where
    P: Fn(&T, &T) -> T,
{
    type Item = T;

    fn next(&mut self) -> Option<T> {
        if self.front >= self.back {
            return None;
        }
        let pos = self.start + self.front;
        while self
            .chunks
            .get(self.front_chunk + 1)
            .is_some_and(|&s| s <= pos)
        {
            self.front_chunk += 1;
        }
        let item = (self.scan_op)(&self.offsets[self.front_chunk], &self.data[self.front]);
        self.front += 1;
        Some(item)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.back - self.front;
        (n, Some(n))
    }
}

impl<'a, T, P> DoubleEndedIterator for ScanIter<'a, T, P>
where
    P: Fn(&T, &T) -> T,
{
    fn next_back(&mut self) -> Option<T> {
        if self.front >= self.back {
            return None;
        }
        self.back -= 1;
        let pos = self.start + self.back;
        while self.back_chunk > 0 && self.chunks[self.back_chunk] > pos {
            self.back_chunk -= 1;
        }
        Some((self.scan_op)(
            &self.offsets[self.back_chunk],
            &self.data[self.back],
        ))
    }
}

impl<'a, T, P> ExactSizeIterator for ScanIter<'a, T, P> where P: Fn(&T, &T) -> T {}
