# Changelog

All notable changes to `latticode` are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

## [0.1.0] - Unreleased

Initial crates.io release of the binary Construction A and exact self-similar
nested-lattice modem codec layer.

### Added

- **Typed error vocabulary (`error`):** Non-exhaustive `ConfigError` and
  `CodecError` enums preserving upstream causes (`DecodeError`,
  `EnumerationError`, `LatticeError`, `gfm::CapacityError`) via
  `std::error::Error::source` and reporting length, SNR/alpha, limit, and
  lattice-certification failures cleanly without panics.
- **Frozen wire conventions (`wire`, `dither`):** `wire::{binary_modulus,
  pack_bits, unpack_bits}` with zero-filled dirty destination handling, and
  deterministic seeded `DitherStream` rejecting zero seeds and zero mixed
  states (`ZeroSeed`, `ZeroDitherState`).
- **Binary code families (`family`):** `BinaryCode` over `gfm` `BitMatrix`
  for Hamming (`2 ≤ r ≤ 6`), extended Hamming, first-order Reed–Muller
  (`1 ≤ m ≤ 10`), and normalized caller generators (`BINARY_MAX_LENGTH = 1024`),
  with zero-allocation `CodeMembership::contains`, honest `Strategy::Exhaustive`
  vs `Strategy::Syndrome` decoding, full 128-bit range checks in `encode_u128`,
  strict finiteness/overflow guards in `decode_costs`, and `Result<Option<usize>,
  ConfigError>` for `minimum_distance()`.
- **Construction A channel coding (`construction`):** `LatticeA` pairing
  `BinaryCode` with `lattica::construct::construction_a_basis`, exact
  `Basis<i64>`, `Gram<i64>`, covolume, census minimum norm, and
  `lattica_engine::ConstructionA`, bounded by `n + k ≤ lattica::int::MAX_DIM`.
- **Exact self-similar nested-lattice modem (`modem`):** `VoronoiCodec` with
  paired constructors (`zn`, `dn`, `e8` over Cartan-aligned `e8_scaled()`,
  `from_lattice_a` requiring maximum-likelihood `LatticeA`) and generic exact
  `from_scaled_basis`, enforcing power-of-two scales/moduli, `M^dim ≤ u128::MAX`,
  `M·S ≤ 2^48`, allocation-free exact coordinate certification via
  `lattica::basis::CoordinateMap::coordinates_in`, non-negative SNR handling
  including `+inf` in `mmse_alpha`, non-mutating `dither_into`, and
  transactional `decode_batch_into` / `decode_batch_with_alpha_into`.
- **Gain accounting (`account`):** `nominal_coding_gain` returning
  `Result<Option<Gains>, CodecError>`, validating positive-definiteness via
  `lattica::shortvec::census` prior to determinant evaluation.
- **Standalone tooling & CI:** `justfile`, `scripts/`, `UNSAFE.md`,
  `CONTRIBUTING.md`, Criterion benchmark suite (`benches/codec.rs`), counting
  global allocator tests (`tests/zero_alloc.rs`), and both `e8_modem` and
  `construction_a_awgn` release gates.
- **Registry dependencies & MSRV:** Exact registry pins `lattica = "=1.2.0"`,
  `lattica-engine = "=0.1.0"`, and `gfm = "=2.2.3"` (dropping direct `fgf` and
  the legacy `internals` feature), edition 2024, MSRV `1.93`, forwarding `simd`
  to lower layers.
