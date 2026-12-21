# Changelog

All notable changes to `latticode` are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-21

Initial crates.io release of the Euclidean lattice codec layer: binary
Construction A–D lattice codes, exact self-similar nested-lattice modems, and
opt-in sparse-graph low-density lattice codes (`ldlc`).

### Added

- **Typed error vocabulary (`error`):** Non-exhaustive `ConfigError`
  (including `RequiresEvenWeight`, `NotNested`) and `CodecError` (including
  `NotACodeword`) preserving upstream causes (`DecodeError`,
  `EnumerationError`, `LatticeError`, `gfm::CapacityError`) via
  `std::error::Error::source` and reporting length, SNR/alpha, limit, and
  lattice-certification failures cleanly without panics.
- **Frozen wire conventions (`wire`, `dither`):** `wire::{binary_modulus,
  pack_bits, unpack_bits}` with zero-filled dirty destination handling, and
  deterministic seeded `DitherStream` rejecting zero seeds and zero mixed
  states (`ZeroSeed`, `ZeroDitherState`).
- **Binary code families (`family`):** `BinaryCode` over `gfm` `BitMatrix`
  for `zero`, `repetition`, `full`, `single_parity_check`, Hamming (`2 ≤ r ≤ 6`),
  extended Hamming, general Reed–Muller `RM(r, m)` (`1 ≤ m ≤ 10`), Paley
  extended Golay `[24, 12, 8]`, and normalized caller generators
  (`BINARY_MAX_LENGTH = 1024`), with zero-allocation `CodeMembership::contains`
  and `CodeMembership for &BinaryCode`, honest `Strategy` (`Exhaustive`,
  `Wagner`, `Plotkin`, `Syndrome`), `is_even_weight`, `is_doubly_even`,
  `decode_message_into`, full 128-bit range checks in `encode_u128`, strict
  finiteness/overflow guards in `decode_costs`, and analytic/computed
  `Result<Option<usize>, ConfigError>` for `minimum_distance()`.
- **Constructions A, B, C, and D (`construction`):**
  - `LatticeA`: pairs `BinaryCode` with `lattica::construct::construction_a_basis`,
    implementing `Quantizer` directly and delegating to
    `lattica_engine::ConstructionA`, bounded by `n + k ≤ lattica::int::MAX_DIM`.
  - `LatticeB`: pairs even-weight `BinaryCode` with `construction_b_basis`
    (`k + 2n - 1 ≤ MAX_DIM`), Gray-order mod-4 Wagner exact ML decoder,
    bounded-distance 2-stage fallback, coset bijection, and `Quantizer`.
  - `ConstellationC`: multi-level `2^a·Z^n + Σ 2^j·C_j` (`1 ≤ a ≤ MAX_LEVELS`)
    with Schur-closure lattice predicate, Barnes–Sloane exact minimum squared
    distance, coset bijection, and sequential multistage `Quantizer`.
  - `LatticeD`: nested-chain `2^a·Z^n + span_Z { 2^j·b_i }` via canonical
    `Ple(M^T)` column-rank-profile nested basis, incremental slices into
    `construction_d_basis` (`k_{a-1} + n ≤ MAX_DIM`), coset bijection, and
    re-encoding multistage `Quantizer`.
- **Exact self-similar nested-lattice modem (`modem`):** `VoronoiCodec` with
  paired constructors (`zn`, `dn`, `e8` over Cartan-aligned `e8_scaled()`,
  `from_lattice_a`, `from_lattice_b`, `from_lattice_d` requiring
  maximum-likelihood fine lattices) and generic exact `from_scaled_basis`,
  enforcing power-of-two scales/moduli, `M^dim ≤ u128::MAX`, `M·S ≤ 2^48`,
  allocation-free exact coordinate certification via
  `lattica::basis::CoordinateMap::coordinates_in`, non-negative SNR handling
  including `+inf` in `mmse_alpha`, non-mutating `dither_into`, and
  transactional `decode_batch_into` / `decode_batch_with_alpha_into`.
- **Gain accounting (`account`):** `nominal_coding_gain` returning
  `Result<Option<Gains>, CodecError>` with LLL-first reduction (widening to
  `Gram<i128>` on `i64` overflow) before `lattica::shortvec::census`, plus
  `gains_from_log2_covolume` supporting covolumes past `2^128`.
- **Standalone tooling & CI:** `justfile`, `scripts/`, `UNSAFE.md`,
  `CONTRIBUTING.md`, Criterion benchmark suite (`benches/codec.rs`), counting
  global allocator tests (`tests/zero_alloc.rs`), `wchannel`-driven AWGN and
  shaping integration tests (`tests/integration/awgn.rs`), and both `e8_modem`
  and `construction_a_awgn` release gates.
- **Opt-in sparse-graph LDLCs (`ldlc` feature, canonical `latticode::ldlc::*`):**
  - `WeightProfile::{OneAndInvSqrtD, PowerLaw, Custom}`, deterministic
    `SplitMix64` ensembles (`LdlcLattice::latin_square` with Latin-square
    1-swap repair and cyclic small-`n` fallback; `TriangularLdlc::seeded` with
    deadlock-free `2*(d-1)` degree-capped forward expansion and `O(1)` exact
    unit covolume), partial-pivoting LU `log2_abs_det` up to `LU_DET_MAX_DIM = 1024`,
    and Poltyrev VNR accounting.
  - `LdlcModem` with `CoordinateSpec::{Modulo, ShapedZero, PinnedZero}`,
    `O(dn)` unit lower-triangular shaping, recursive `PinnedZero` tail dither,
    scalar MMSE scaling, zero-allocation steady-state decode/encode, and
    `LdlcDecoder`/`LdlcWorkspace` over `bp-engine::continuous`.
  - Feature-gated `ConfigError::{InvalidDegree, InvalidWeight,
    NotLowerTriangular, SingularParityCheck, Graph, BeliefPropagationConfig}`
    (preserving `Eq`) and `CodecError::{InvalidVariance, BeliefPropagation}`.
- **Dependencies & MSRV:** SemVer caret floors `lattica = "1.3.0"`,
  `lattica-engine = "0.1.0"`, and `gfm = "2.3.0"` (plus optional `ldlc`
  dependencies `fgraph = "0.1.1"` and `bp-engine = "0.1.1"` with `continuous`;
  dev-dep `wchannel` at tag `v0.2.0`, dropping direct `fgf` and the legacy
  `internals` feature), edition 2024, MSRV `1.93`, forwarding `simd` cleanly.

### Changed

- Decode first-order Reed–Muller codes `RM(1, m)` via an exact Fast
  Walsh–Hadamard Transform under `Strategy::Exhaustive` (preserving exact ML
  optimality and smallest-message tie-breaking).
- Replace power-of-two `u128` division/modulo in `VoronoiCodec::leader_onto`
  with bitmask/shift operations and early zero exit.
- Replace fixed worst-case stack workspaces in `decode::plotkin`,
  `ConstellationC`, `LatticeD`, and `LatticeB` with sized stack buckets, and
  fuse `LatticeB::nearest_ml` cost and parity evaluation into one pass without
  redundant `mod4_coord_table` recomputation.
- Make `LdlcLattice::round_integers_into` single-pass with transactional stack
  staging (retaining a zero-allocation two-pass fallback above dimension
  `1024`).

### Fixed

- Default `BinaryCode::reed_muller(r, m)` to `Strategy::Plotkin` for all
  `2 <= r <= m - 2` (including `RM(2, 5)` and `RM(2, 4)`), matching its
  intended bounded-distance default; callers needing exact ML within the
  exhaustive budget can still opt in via `with_strategy_exhaustive()`.
