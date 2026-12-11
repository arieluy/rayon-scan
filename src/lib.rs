use self::scan::Scan;
use self::scan_uncached::ScanUncached;
use rayon::prelude::{IndexedParallelIterator, ParallelIterator};

mod offsets;
mod scan;
mod scan_uncached;

pub trait ScanParallelIterator: ParallelIterator {
    /// Folds the items in the iterator using `scan_op`, and produces a
    /// new iterator with all of the intermediate results.
    ///
    /// Specifically, the nth element of the scan iterator will be the
    /// result of reducing the first n elements of the input with `scan_op`.
    ///
    /// # Examples
    ///
    /// ```
    /// // Iterate over a sequence of numbers `x0, ..., xN`
    /// // and use scan to compute the partial sums
    /// use rayon::prelude::*;
    /// use rayon_scan::ScanParallelIterator;
    ///
    /// let partial_sums = [1, 2, 3, 4, 5]
    ///                     .into_par_iter()       // iterating over i32
    ///                     .scan(|a, b| *a + *b,  // add (&i32, &i32) -> i32
    ///                           0)               // identity
    ///                     .collect::<Vec<i32>>();
    /// assert_eq!(partial_sums, vec![1, 3, 6, 10, 15]);
    /// ```
    ///
    /// **Note:** Unlike a sequential `scan` operation, the order in
    /// which `scan_op` will be applied to produce the result is not fully
    /// specified. So `scan_op` should be [associative] or else the results
    /// will be non-deterministic. Also unlike sequential `scan`, there is
    /// no internal state for this operation, so the operation has a
    /// different signature.
    ///
    /// The argument `identity` should be an "identity" value for
    /// `scan_op`, which may be inserted into the sequence as
    /// needed to create opportunities for parallel execution. So, for
    /// example, if you are doing a summation, then `identity` ought
    /// to represent the zero for your type.
    ///
    /// [associative]: https://en.wikipedia.org/wiki/Associative_property
    fn scan<F>(self, scan_op: F, identity: Self::Item) -> Scan<Self::Item, F>
    where
        F: Fn(&Self::Item, &Self::Item) -> Self::Item + Sync + Send,
        <Self as ParallelIterator>::Item: Send + Sync,
    {
        scan::scan(self, scan_op, identity)
    }

    /// Performs the same operation as [`scan`](ScanParallelIterator::scan),
    /// but avoids storing O(n) intermediate data. If the code is memory-bound,
    /// `scan_uncached` may provide significant speedup over `scan`.
    ///
    /// Requires that the iterator is indexed and cloneable. The iterator is
    /// cloned and evaluated in a "pre-scan" pass to compute intermediates,
    /// then the output `ScanUncached` iterator wraps the original iterator.
    /// As a result, any upstream iterator work is computed *twice*.
    ///
    /// Returns an unindexed iterator, but it reports its length, so it can still
    /// be `collect`ed efficiently.
    ///
    /// Consider using `scan_uncached` when
    /// (1) the scan op is cheap
    /// (2) the upstream work is also cheap
    /// (3) the result does not need to be indexed.
    ///
    /// # Examples
    ///
    /// `scan_uncached` is about 25% faster than `scan` for this op
    /// (with sufficiently large inputs):
    /// ```
    /// use rayon::prelude::*;
    /// use rayon_scan::ScanParallelIterator;
    ///
    /// let max_prefix_sum = [2, -3, 6, -5, 4]
    ///                      .par_iter()
    ///                      .copied()
    ///                      .scan_uncached(|a, b| a + b, 0)
    ///                      .max();
    /// assert_eq!(max_prefix_sum, Some(5));
    /// ```
    fn scan_uncached<F>(self, scan_op: F, identity: Self::Item) -> ScanUncached<Self, Self::Item, F>
    where
        Self: IndexedParallelIterator + Clone,
        F: Fn(&Self::Item, &Self::Item) -> Self::Item + Sync + Send,
        <Self as ParallelIterator>::Item: Send + Sync,
    {
        scan_uncached::scan_uncached(self, scan_op, identity)
    }
}

impl<T: ParallelIterator> ScanParallelIterator for T {}
