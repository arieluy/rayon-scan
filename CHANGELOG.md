# Changelog

## [0.1.2] - Unreleased

### Added
- `scan_uncached`: a variant of `scan` for indexed, cloneable iterators that
  avoids storing O(n) intermediate results. It is often faster when the scan op
  and upstream work are cheap.

### Changed
- `scan` now returns an `IndexedParallelIterator`, even for unindexed input.
- `scan` runs a faster implementation when its input is indexed.
- Faster `scan` and `scan_uncached`:
  - phase 1 keeps its accumulator in a local for each run of items;
  - the output of `scan` is not split more finely than its input was, unless
    that leaves too few pieces to balance across threads;
  - chunk offsets are computed in parallel when the op is expensive;
  - intermediate results that need dropping are dropped in parallel for large inputs.

## [0.1.1] - 2024-02-01

### Fixed
- Off-by-one error when splitting the output of `scan`.

## [0.1.0] - 2024-01-20

Initial release.
