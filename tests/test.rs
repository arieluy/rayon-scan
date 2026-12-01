#[cfg(test)]
mod common;

use common::{scan_add, scan_matmul, Procs};

#[test]
fn test_scan_matmul() {
    let len = 100;
    assert_eq!(
        scan_matmul(Procs::Sequential, 10, len),
        scan_matmul(Procs::Parallel, 10, len)
    );
}

#[test]
fn test_scan_addition() {
    for len in 10..100 {
        assert_eq!(
            scan_add(Procs::Sequential, len),
            scan_add(Procs::Parallel, len)
        );
        assert_eq!(
            scan_add(Procs::Sequential, len),
            scan_add(Procs::ParallelUnindexed, len)
        );
    }
}
