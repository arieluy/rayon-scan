use rayon::iter::plumbing::*;
use rayon::prelude::*;
use std::collections::LinkedList;

// Breaks the iterator into chunks and performs sequential scan on each
/// Each leaf consumer saves the sequential scan result into a Vec
/// The folder combines them into a LinkedList of Vec
pub fn pre_scan<PI, P, T>(pi: PI, scan_op: &P) -> (Vec<T>, Vec<usize>)
where
    PI: ParallelIterator<Item = T>,
    P: Fn(&T, &T) -> T + Send + Sync,
    T: Send,
{
    let list = pi.drive_unindexed(PreScanConsumer { scan_op });

    // Flatten into the same representation as the indexed path
    let mut data = Vec::with_capacity(list.len());
    let mut idxs = Vec::with_capacity(list.len());
    for (intermed, idx) in list {
        data.push(intermed);
        idxs.push(idx);
    }
    (data, idxs)
}

struct PreScanConsumer<'p, P> {
    scan_op: &'p P,
}

impl<'p, T, P: 'p> Consumer<T> for PreScanConsumer<'p, P>
where
    T: Send,
    P: Fn(&T, &T) -> T + Send + Sync,
{
    type Folder = PreScanFolder<'p, T, P>;
    type Reducer = PreScanReducer;
    type Result = LinkedList<(T, usize)>;

    fn split_at(self, _index: usize) -> (Self, Self, Self::Reducer) {
        (
            PreScanConsumer {
                scan_op: self.scan_op,
            },
            PreScanConsumer {
                scan_op: self.scan_op,
            },
            PreScanReducer,
        )
    }

    fn into_folder(self) -> Self::Folder {
        PreScanFolder {
            counter: 0,
            acc: None,
            scan_op: self.scan_op,
        }
    }

    fn full(&self) -> bool {
        false
    }
}

impl<'p, T, P: 'p> UnindexedConsumer<T> for PreScanConsumer<'p, P>
where
    T: Send,
    P: Fn(&T, &T) -> T + Send + Sync,
{
    fn split_off_left(&self) -> Self {
        PreScanConsumer {
            scan_op: self.scan_op,
        }
    }

    fn to_reducer(&self) -> Self::Reducer {
        PreScanReducer
    }
}

struct PreScanFolder<'p, T, P> {
    counter: usize,
    acc: Option<T>,
    scan_op: &'p P,
}

impl<'p, T, P> Folder<T> for PreScanFolder<'p, T, P>
where
    P: Fn(&T, &T) -> T + 'p,
{
    type Result = LinkedList<(T, usize)>;

    fn consume(mut self, item: T) -> Self {
        let next = match self.acc.take() {
            None => item,
            Some(prev) => (self.scan_op)(&prev, &item),
        };
        self.acc = Some(next);
        self.counter += 1;
        self
    }

    // Keep `acc` and the count in locals for the whole run, instead of
    // rayon's default of one `consume` call per item.
    fn consume_iter<I>(mut self, iter: I) -> Self
    where
        I: IntoIterator<Item = T>,
    {
        let mut iter = iter.into_iter();
        let mut acc = match self.acc.take() {
            Some(acc) => acc,
            None => match iter.next() {
                Some(first) => {
                    self.counter += 1;
                    first
                }
                None => return self,
            },
        };
        let mut counter = self.counter;
        for item in iter {
            acc = (self.scan_op)(&acc, &item);
            counter += 1;
        }
        self.counter = counter;
        self.acc = Some(acc);
        self
    }

    fn complete(mut self) -> Self::Result {
        let mut list: LinkedList<(T, usize)> = LinkedList::new();
        if let Some(last) = self.acc.take() {
            list.push_back((last, self.counter));
        }
        list
    }

    fn full(&self) -> bool {
        false
    }
}

struct PreScanReducer;

impl<T> Reducer<LinkedList<T>> for PreScanReducer {
    fn reduce(self, mut left: LinkedList<T>, mut right: LinkedList<T>) -> LinkedList<T> {
        left.append(&mut right);
        left
    }
}

pub(super) fn scan_uncached<PI, P, T>(pi: PI, scan_op: P, id: T) -> ScanUncached<PI, T, P>
where
    PI: IndexedParallelIterator<Item = T> + Clone,
    P: Fn(&T, &T) -> T + Send + Sync,
    T: Send + Sync,
{
    // Pass 1: per-chunk totals and lengths, in iteration order
    let (totals, lens) = pre_scan(pi.clone(), &scan_op);

    // Chunk k covers positions bounds[k]..bounds[k + 1]
    let mut bounds = Vec::with_capacity(lens.len() + 1);
    bounds.push(0);
    for len in lens {
        bounds.push(bounds.last().unwrap() + len);
    }

    // Offsets = sequential scan of totals
    let mut offsets: Vec<T> = Vec::with_capacity(totals.len());
    if !totals.is_empty() {
        offsets.push(id);
        for total in &totals[..totals.len() - 1] {
            let next = scan_op(offsets.last().unwrap(), total);
            offsets.push(next);
        }
    }

    ScanUncached {
        base: pi,
        bounds,
        offsets,
        scan_op,
    }
}

/// Pass 2 wraps the `base` iterator and rescans each pass-1 chunk starting from its offset.
#[derive(Debug)]
pub struct ScanUncached<PI, T, P> {
    base: PI,
    bounds: Vec<usize>,
    offsets: Vec<T>,
    scan_op: P,
}
impl<PI, T, P> ParallelIterator for ScanUncached<PI, T, P>
where
    PI: IndexedParallelIterator<Item = T>,
    T: Send + Sync,
    P: Fn(&T, &T) -> T + Send + Sync,
{
    type Item = T;

    fn drive_unindexed<C>(self, consumer: C) -> C::Result
    where
        C: UnindexedConsumer<Self::Item>,
    {
        let ScanUncached {
            base,
            bounds,
            offsets,
            scan_op,
        } = self;
        base.with_producer(ScanUncachedCallback {
            consumer,
            bounds: &bounds,
            offsets: &offsets,
            scan_op: &scan_op,
        })
    }

    // Pass 2 only splits on pass 1 chunk boundaries, so this can't be an
    // IndexedParallelIterator (whose producers must split at any index).
    // But the length is known, and reporting it lets `collect` write straight
    // into a preallocated Vec.
    fn opt_len(&self) -> Option<usize> {
        self.bounds.last().copied()
    }
}

/// Receives the base iterator's producer and wraps it for pass 2
struct ScanUncachedCallback<'a, C, T, P> {
    consumer: C,
    bounds: &'a [usize],
    offsets: &'a [T],
    scan_op: &'a P,
}

impl<'a, C, T, P> ProducerCallback<T> for ScanUncachedCallback<'a, C, T, P>
where
    C: Consumer<T>,
    T: Send + Sync,
    P: Fn(&T, &T) -> T + Send + Sync,
{
    type Output = C::Result;

    fn callback<BP>(self, base: BP) -> Self::Output
    where
        BP: Producer<Item = T>,
    {
        let producer = ScanUncachedProducer {
            base,
            bounds: self.bounds,
            offsets: self.offsets,
            scan_op: self.scan_op,
        };
        drive_chunks(producer, self.consumer)
    }
}

/// Like rayon's `bridge`, but splits the producer and consumer only at
/// pass-1 chunk boundaries, down to one chunk per task
fn drive_chunks<BP, C, T, P>(producer: ScanUncachedProducer<'_, BP, T, P>, consumer: C) -> C::Result
where
    BP: Producer<Item = T>,
    C: Consumer<T>,
    T: Send + Sync,
    P: Fn(&T, &T) -> T + Send + Sync,
{
    if consumer.full() {
        return consumer.into_folder().complete();
    }
    match producer.split() {
        Err(producer) => producer.fold_with(consumer.into_folder()).complete(),
        Ok((left_p, right_p, mid)) => {
            let (left_c, right_c, reducer) = consumer.split_at(mid);
            let (left, right) = rayon::join(
                || drive_chunks(left_p, left_c),
                || drive_chunks(right_p, right_c),
            );
            reducer.reduce(left, right)
        }
    }
}

/// Covers whole pass-1 chunks: chunk k is the next `bounds[k + 1] - bounds[k]`
/// items of `base`, and its scan starts from `offsets[k]`
struct ScanUncachedProducer<'a, BP, T, P> {
    base: BP,
    bounds: &'a [usize],
    offsets: &'a [T],
    scan_op: &'a P,
}

impl<'a, BP, T, P> ScanUncachedProducer<'a, BP, T, P>
where
    BP: Producer<Item = T>,
    P: Fn(&T, &T) -> T,
{
    /// Split at the chunk boundary nearest the middle; never inside a chunk.
    /// Returns the two halves and the number of items in the left half,
    /// or `Err(self)` if there is only one chunk.
    fn split(self) -> Result<(Self, Self, usize), Self> {
        let chunks = self.offsets.len();
        if chunks <= 1 {
            return Err(self);
        }
        let mid = chunks / 2;
        let left_len = self.bounds[mid] - self.bounds[0];
        let (left, right) = self.base.split_at(left_len);
        Ok((
            ScanUncachedProducer {
                base: left,
                bounds: &self.bounds[..=mid],
                offsets: &self.offsets[..mid],
                scan_op: self.scan_op,
            },
            ScanUncachedProducer {
                base: right,
                bounds: &self.bounds[mid..],
                offsets: &self.offsets[mid..],
                scan_op: self.scan_op,
            },
            left_len,
        ))
    }

    fn fold_with<F>(self, mut folder: F) -> F
    where
        F: Folder<T>,
    {
        let mut items = self.base.into_iter();
        for (k, offset) in self.offsets.iter().enumerate() {
            let len = self.bounds[k + 1] - self.bounds[k];
            let mut chunk = items.by_ref().take(len);
            // pass 1 only records non-empty chunks
            let Some(first) = chunk.next() else { continue };

            // Same as ScanP1Folder: emit `acc` only after computing the next value from it
            let mut acc = (self.scan_op)(offset, &first);
            for item in chunk {
                let next = (self.scan_op)(&acc, &item);
                folder = folder.consume(acc);
                if folder.full() {
                    return folder;
                }
                acc = next;
            }
            folder = folder.consume(acc);
            if folder.full() {
                break;
            }
        }
        folder
    }
}
