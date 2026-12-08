use ndarray::{Array, Dim};
use rayon::iter::*;
use rayon_scan::ScanParallelIterator;
use std::num::Wrapping;

pub enum Procs {
    Sequential,
    Parallel,
    ParallelUnindexed,
    ParallelCloneable,
}

pub fn scan_sequential<T, P, I>(init: I, id: T, scan_op: P, size: usize) -> Vec<T>
where
    T: Clone,
    I: Fn() -> T,
    P: FnMut(&mut T, &T) -> Option<T>,
{
    let v = vec![init(); size];
    let mut out = Vec::with_capacity(size);
    out.extend(v.iter().scan(id, scan_op));
    out
}

/// Force parallel iterator to be unindexed
pub struct Unindexed<I>(pub I);

impl<I: ParallelIterator> ParallelIterator for Unindexed<I> {
    type Item = I::Item;

    fn drive_unindexed<C>(self, consumer: C) -> C::Result
    where
        C: plumbing::UnindexedConsumer<Self::Item>,
    {
        self.0.drive_unindexed(consumer)
    }
}

fn unindexed<I: ParallelIterator>(iter: I) -> Unindexed<I> {
    Unindexed(iter)
}

pub fn scan_parallel<T, P, I>(init: I, id: T, scan_op: P, size: usize, is_indexed: bool) -> Vec<T>
where
    T: Clone + Send + Sync,
    I: Fn() -> T,
    P: Fn(&T, &T) -> T + Sync,
{
    let v = vec![init(); size];
    let pi = v.into_par_iter().with_min_len(size / 100);
    let scan = match is_indexed {
        true => pi.scan(&scan_op, id),
        false => unindexed(pi).scan(&scan_op, id),
    };
    scan.collect()
}

/// Same as `scan_parallel`, but with `scan_uncached`. Uses `par_iter().cloned()`
/// because cloning a `vec::IntoIter` would copy the whole Vec; this way each
/// element is cloned once per pass instead.
pub fn scan_parallel_cloneable<T, P, I>(init: I, id: T, scan_op: P, size: usize) -> Vec<T>
where
    T: Clone + Send + Sync,
    I: Fn() -> T,
    P: Fn(&T, &T) -> T + Sync + Send,
{
    let v = vec![init(); size];
    let pi = v.par_iter().cloned().with_min_len(size / 100);
    pi.scan_uncached(&scan_op, id).collect()
}

type Matrix = Array<Wrapping<i32>, Dim<[usize; 2]>>;
pub fn scan_matmul(procs: Procs, mat_size: usize, size: usize) -> Vec<Matrix> {
    let init = || {
        Array::from_iter((0..((mat_size * mat_size) as i32)).map(|x| Wrapping(x)))
            .into_shape((mat_size, mat_size))
            .unwrap()
    };
    let id = Array::eye(mat_size);

    match procs {
        Procs::Sequential => {
            let f = |state: &mut Matrix, x: &Matrix| {
                *state = state.dot(x);
                Some(state.clone())
            };

            scan_sequential(init, id, f, size)
        }
        Procs::Parallel => scan_parallel(init, id, |x, y| x.dot(y), size, true),
        Procs::ParallelUnindexed => scan_parallel(init, id, |x, y| x.dot(y), size, false),
        Procs::ParallelCloneable => scan_parallel_cloneable(init, id, |x, y| x.dot(y), size),
    }
}

pub fn scan_add(procs: Procs, size: usize) -> Vec<i32> {
    let init = || 2;
    let id = 0;

    match procs {
        Procs::Sequential => {
            let f = |state: &mut i32, x: &i32| {
                *state += x;
                Some(*state)
            };
            scan_sequential(init, id, f, size)
        }
        Procs::Parallel => scan_parallel(init, id, |x: &i32, y: &i32| *x + *y, size, true),
        Procs::ParallelUnindexed => {
            scan_parallel(init, id, |x: &i32, y: &i32| *x + *y, size, false)
        }
        Procs::ParallelCloneable => {
            scan_parallel_cloneable(init, id, |x: &i32, y: &i32| *x + *y, size)
        }
    }
}

pub fn mcss_sequential<I>(input: I) -> i32
where
    I: Iterator<Item = i32>,
{
    input
        .map(|x| (x, x.min(0)))
        .scan((0, 0), |(item1, min1), (item2, min2)| {
            (*item1, *min1) = ((*item1 + item2), (*item1 + min2).min(*min1));
            Some((*item1, *min1))
        })
        .map(|(item1, min1)| item1 - min1)
        .fold(i32::MIN, |i1, i2| i1.max(i2))
}

pub fn mcss<PI>(input: PI) -> i32
where
    PI: ParallelIterator<Item = i32>,
{
    input
        .map(|x| (x, x.min(0)))
        .scan(
            |(item1, min1), (item2, min2)| ((item1 + item2), (item1 + min2).min(*min1)),
            (0, 0),
        )
        .map(|(item1, min1)| item1 - min1)
        .reduce(|| i32::MIN, |i1, i2| i1.max(i2))
}

pub fn mcss_cloneable<PI>(input: PI) -> i32
where
    PI: IndexedParallelIterator<Item = i32> + Clone,
{
    input
        .map(|x| (x, x.min(0)))
        .scan_uncached(
            |(item1, min1), (item2, min2)| ((item1 + item2), (item1 + min2).min(*min1)),
            (0, 0),
        )
        .map(|(item1, min1)| item1 - min1)
        .reduce(|| i32::MIN, |i1, i2| i1.max(i2))
}
