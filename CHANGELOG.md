# Changelog

All notable changes to `latticode` are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0]

Construction A end to end: a binary code carried through the nested-lattice
modem over AWGN, its shaping gain reproducing the published constant.

### Added

- **The Construction A modem.** [`LatticeA::real_generator`] exposes the
  lattice's ambient integer basis, so a [`VoronoiCodec`] can shape a
  Construction A fine lattice — decoded through this crate's `CodeMembership`
  seam — and run it end to end: dither, MMSE-scaled decode, coset recovery.
  The `construction_a_awgn` example reproduces the published `0.6539 dB`
  `E_8` shaping gain against a cube-shaped modem of matched rate, and the
  gate refuses to pass outside the sampling band.
- **Batch decode.** [`VoronoiCodec::decode_batch_into`] and its explicit-`α`
  form decode a flat run of received vectors, routing the fine nearest-point
  step through the engine's `nearest_batch` so its batch kernel dispatches
  once per call at the 8-vector crossover rather than once per vector,
  bit-identical to the per-vector path. Under the `internals` feature,
  `modem::internals::dispatch_count` counts those dispatches.
- **Recorded measurements.** `BENCHMARKS.md` carries the shaping gains
  (cube, `E_8` Construction A, `BW_16`), the nominal coding gains recomputed
  from `lattica` Gram matrices, word-error curves for the three shapings,
  and the batch-decode throughput — each with its hardware, toolchain, and
  command line.

## [0.0.0]

The lattice-codec layer: error vocabulary, wire surface, and binary code
families behind the engine's membership seam.

### Added

- **The error vocabulary.** `ConfigError` for construction-time failures
  (dimension mismatches, Construction B's even-weight precondition,
  Construction D's nesting precondition, representation-map closure, the
  exhaustive-decode codebook ceiling, the dither seed), each variant naming
  the offending value and the limit; `CodecError` for runtime failures,
  wrapping `lattica`'s `DecodeError`/`LatticeError` whole — budget
  exhaustion keeps its identity — plus the message-format failures
  (buffer lengths, coset indices, message bits, residues).
- **The wire surface.** `wire::binary_modulus`, and `pack_bits` /
  `unpack_bits` between canonical residues and the stack's little-endian
  packed-word convention, with the membership-canonical /
  transmission-centered residue rule and the message↔row convention
  documented and frozen behind fingerprint fixtures.
- **Binary code families.** `BinaryCode` over `gfm`'s `BitMatrix`: Hamming
  `[2^r−1, 2^r−1−r, 3]` and extended Hamming `[2^r, 2^r−r−1, 4]` for
  `r ≤ 6` (the `u64` cardinality bound), first-order Reed–Muller
  `[2^m, m+1, 2^(m−1)]`, and caller-supplied generators normalized to a
  full-rank reduced basis. Membership is a precomputed dual-basis parity
  check — no elimination at query time; `minimum_distance()` enumerates the
  codebook and refuses past the ceiling.
- **The decode strategies, honestly split.** `Strategy::Exhaustive` —
  Gray-order enumeration, provably minimizing, ties to the smallest message,
  NaN never wins — and `Strategy::Syndrome` — complete coset-leader
  table for the Hamming families, correct within `(d−1)/2`, never claiming
  the minimum. `is_maximum_likelihood()` reads the label from the strategy.
- **The `CodeMembership` implementation** the lattice layers consume:
  modulus 2, exact cardinality, membership, and `decode_costs` dispatching
  per strategy. Encode (`encode_into` words, `encode_u128`) implements the
  frozen `u·G` convention.
- **Construction A.** `LatticeA` pairs a `BinaryCode` with `lattica`'s
  generator (`construction_a_basis`) and the engine's decoder
  (`ConstructionA<C>`): Gram matrix, covolume, minimum norm (exact census),
  and rate, with the maximum-likelihood label forwarded from the strategy.
- **Gain accounting.** `nominal_coding_gain` computes
  `γ_c = d²_min / V^(2/n)` from the Gram determinant and `lattica`'s exact
  census — reproducing Forney's table for `Z^n`, `D_4`, `E_8`, `BW_16`, and
  the Leech lattice, and proving scale-invariance on Construction A of the
  `[8,4,4]` code.

### Not included

Everything geometric is consumed, not reimplemented: lattice arithmetic
comes from `lattica` at a pinned revision, every lattice-point decision from
`lattice-engine`, and GF(2)/GF(2^m) code algebra from `gfm` over `fgf`. The
code families, Constructions A–D, the nested-lattice modem, and the wire
formats land incrementally, each gated on reproducing published lattice
identities and constants.
