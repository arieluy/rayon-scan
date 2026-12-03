# rayon-scan

[![Current Version](https://img.shields.io/crates/v/rayon-scan.svg)](https://crates.io/crates/rayon-scan)
[![Documentation](https://docs.rs/rayon-scan/badge.svg)](https://docs.rs/rayon-scan)
[![License: MIT/Apache-2.0](https://img.shields.io/crates/l/rayon-scan.svg)](#license)

This crate provides a parallel version of the [Iterator scan](https://doc.rust-lang.org/std/iter/trait.Iterator.html#method.scan) method, on [Rayon](https://github.com/rayon-rs/rayon)'s `ParallelIterator`. 

Scan is a higher-order function which is similar to fold, but accumulates the intermediate results at each step. Specifically, the *n*th element of the scan iterator is the result of reducing the first *n* elements of the input with the given operation.

The main difference of parallel scan is that the operator must be associative. In a sequential scan, the operation is applied left-to-right on the input, but in a parallel scan, the order is unspecified.

## Usage

```rust
// Iterate over a sequence of numbers `x0, ..., xN`
// and use scan to compute the partial sums
use rayon::prelude::*;
use rayon_scan::ScanParallelIterator;

let partial_sums = [1, 2, 3, 4, 5]
                    .into_par_iter()       // iterating over i32
                    .scan(|a, b| *a + *b,  // add (&i32, &i32) -> i32
                          0)               // identity
                    .collect::<Vec<i32>>();
assert_eq!(partial_sums, vec![1, 3, 6, 10, 15]);
```

## Performance

Parallel scan does about twice the work of a sequential scan (each element is combined once in each of two passes), so the best-case speedup is roughly half the number of cores. For cheap operations such as a prefix sum on ints, it pays off only for large inputs (on the order of millions of elements), since memory bandwidth and scheduling overhead dominate. More expensive operations, such as matrix multiplications, benefit at much smaller sizes.

Each split of the input adds a little overhead, so it can help to limit splitting, for example with `.with_min_len()`. The offsets between pieces are computed sequentially when the operation is cheap and in parallel when it is expensive.

See https://github.com/rayon-rs/rayon/pull/1036/ for more details on implementation and performance.

## Tests and Benchmarks

To run tests:

```
cargo test
```

To run benchmarks:

```
cargo +nightly test --features "bench"
```

## License

Licensed under [Apache 2.0](LICENSE-APACHE) and [MIT](LICENSE-MIT).

> [!NOTE]
> https://github.com/rayon-rs/rayon/pull/1036/ is open to merge this feature to Rayon, and this crate should become obsolete if it merges.