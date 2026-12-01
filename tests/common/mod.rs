use ndarray::{Array, Dim};
use rayon::iter::*;
use rayon_scan::ScanParallelIterator;
use std::num::Wrapping;

pub enum Procs {
    Sequential,
    Parallel,
    ParallelUnindexed,
}

pub fn scan_sequential<T, P, I>(init: I, id: T, scan_op: P, size: usize) -> Vec<T>
where
    T: Clone,
    I: Fn() -> T,
    P: FnMut(&mut T, &T) -> Option<T>,
{
    let v = vec![init(); size];
    let scan = v.iter().scan(id, scan_op);
    scan.collect()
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
    scan.with_min_len(size / 100).collect()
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
    }
}
