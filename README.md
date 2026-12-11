# rayon-scan

[![Current Version](https://img.shields.io/crates/v/rayon-scan.svg)](https://crates.io/crates/rayon-scan)
[![Documentation](https://docs.rs/rayon-scan/badge.svg)](https://docs.rs/rayon-scan)
[![License: MIT/Apache-2.0](https://img.shields.io/crates/l/rayon-scan.svg)](#license)

This crate provides a parallel version of the [Iterator scan](https://doc.rust-lang.org/std/iter/trait.Iterator.html#method.scan) method, on [Rayon](https://github.com/rayon-rs/rayon)'s `ParallelIterator`. 

Scan is a higher-order function which is similar to fold, but accumulates the intermediate results at each step. Specifically, the *n*th element of the scan iterator is the result of reducing the first *n* elements of the input with the given operation.

The main difference of parallel scan is that the operator must be associative. In a sequential scan, the operation is applied left-to-right on the input, but in a parallel scan, the order is unspecified.

## Usage

```rust
use rayon::prelude::*;
use rayon_scan::ScanParallelIterator;

// Iterate over a sequence of numbers `x0, ..., xN`
// and use `scan` to compute the partial sums
let partial_sums = [1, 2, 3, 4, 5]
                    .into_par_iter()       // iterating over i32
                    .scan(|a, b| *a + *b,  // add (&i32, &i32) -> i32
                          0)               // identity
                    .collect::<Vec<i32>>();
assert_eq!(partial_sums, vec![1, 3, 6, 10, 15]);

// Compute the maximum sum of any prefix of the sequence
// Use `scan_uncached` for higher perf on memory bound computations
let max_prefix_sum = [2, -3, 6, -5, 4]
                      .par_iter()
                      .copied()
                      .scan_uncached(|a, b| a + b, 0)
                      .max();
assert_eq!(max_prefix_sum, Some(5));
```

## Performance

For prefix sums on an `IndexedParallelIterator`, the parallel version overtakes the sequential stdlib version around 500k elements, and reaches a max speedup of 5x (on 12 cores) around 10M elements. On an unindexed `ParallelIterator`, the parallel overhead is too much to see any improvement on integer addition.

<img src="img/scan_add_sweep.png" width="700" alt="Execution time and speedup over sequential of prefix sums, for input sizes from 1k to 100M elements">

Sufficently complex operations such as matrix multiplications can see performance benefits (3-4x speedup on 12 cores) regardless of whether the input is indexed or unindexed.

<img src="img/scan_matmul_sweep.png" width="700" alt="Execution time and speedup over sequential of 20x20 matrix multiplication scans, for input sizes from 10 to 316k matrices">

In order to maximize performance, it is a good idea to limit the amount of splitting, for example by using `.with_min_len()` and tuning the parameter based on input size and machine. Parallel scan has a section between the two parallel phases which takes linear time in the number of splits. It runs sequentially for cheap ops, and switches to parallel when the op is expensive enough that it pays off.

Additionally, consider using `scan_uncached` when:
1. the scan op is cheap
2. the upstream work is also cheap <-- `scan_uncached` does all upstream work *twice*!
3. the result does not need to be indexed

`scan_uncached` requires that the iterator is indexed and cloneable, and it produces unindexed output. However, it can be 25-50% than `scan` by avoiding O(n) intermediate writes.

## Implementation

This crate implements a two-sweep version of parallel scan, similar to the one described [here](https://en.wikipedia.org/wiki/Prefix_sum#Shared_memory:_Two-level_algorithm).

Here is a small example of prefix sums:
```
Parallel phase 1 - O(N):
[1, 1, 1, 1, 1, 1, 1, 1, 1]         // Input
[1, 1, 1], [1, 1, 1, 1], [1, 1]     // Split the input (iterator of size `N`) into `C` chunks.
[1, 2, 3], [1, 2, 3, 4], [1, 2]     // In parallel, for each chunk, run a sequential `scan`.

Offsets phase - O(C) (sequential, or parallel for expensive ops):
[3, 4, 2]                           // Take the last element of each intemediate scan. 
[3, 7, 9]                           // Run a sequential `scan` to compute "offsets" for each chunk.

Parallel phase 2 - O(N):
[1, 2, 3], [1, 2, 3, 4], [1, 2]     // Intermediate data from phase 1
    +            +          +
    0            3          7       // Offsets from sequential phase
[1, 2, 3,   4, 5, 6, 7,   8, 9]     // Add each offset to each element in the corresponding chunk.
```

## Tests and Benchmarks

To run tests:

```
cargo test
```

To run benchmarks:

```
cargo +nightly bench --features bench --test bench
```

## License

Licensed under [Apache 2.0](LICENSE-APACHE) and [MIT](LICENSE-MIT).

> [!NOTE]
> https://github.com/rayon-rs/rayon/pull/1036/ is open to merge this feature to Rayon, and this crate should become obsolete if it merges.