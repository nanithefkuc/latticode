# Changelog

All notable changes to `latticode` are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.0.0]

Initial scaffold: the lattice-codec layer's error vocabulary and dependency
boundary.

### Added

- **The error vocabulary.** `ConfigError` for construction-time failures
  (dimension mismatches, Construction B's even-weight precondition,
  Construction D's nesting precondition, representation-map closure, the
  exhaustive-decode codebook ceiling, the dither seed), each variant naming
  the offending value and the limit; `CodecError` for runtime failures,
  wrapping `lattica`'s `DecodeError`/`LatticeError` whole — budget
  exhaustion keeps its identity — plus the message-format failures
  (buffer lengths, coset indices).

### Not included

Everything geometric is consumed, not reimplemented: lattice arithmetic
comes from `lattica` at a pinned revision, every lattice-point decision from
`lattice-engine`, and GF(2)/GF(2^m) code algebra from `gfm` over `fgf`. The
code families, Constructions A–D, the nested-lattice modem, and the wire
formats land incrementally, each gated on reproducing published lattice
identities and constants.
