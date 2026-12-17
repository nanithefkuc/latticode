//! Euclidean lattice code constructions (A, B, C, and D), shaped nested-lattice
//! modems, and optional sparse-graph low-density lattice codes (`ldlc`) over AWGN.
//!
//! > `latticode` is a codec layer, not a library of mathematics. Exact
//! > lattice arithmetic — bases, Gram matrices, coordinate solves, exact
//! > enumeration, Construction A/B/D HNF generators — comes from [`lattica`].
//! > Every real-vector lattice-point decision and `mod Λ` shaping step builds
//! > on [`lattica_engine`]. GF(2) dense bit-matrix algebra comes from [`gfm`].
//! > When the optional `ldlc` feature is enabled, sparse factor-graph topology
//! > comes from `fgraph` and continuous Gaussian-mixture belief propagation
//! > comes from `bp-engine`. This crate owns the binary code family adapters,
//! > the frozen codeword↔lattice wire format, Construction A/B/C/D channel
//! > coding, optional sparse-graph LDLC ensembles and triangular shaping, rate
//! > and gain accounting, the deterministic dither stream, and exact
//! > self-similar nested-lattice modems. It contains no `unsafe` and no
//! > crate-owned SIMD.
//!
//! # Scope (`0.1.0`)
//!
//! A nested-lattice codec transmits bits as coset points of a fine lattice
//! `Λ_f` reduced modulo a coarse shaping sublattice `Λ_s = M·Λ_f`:
//!
//! - **Code families ([`family`])** — zero, repetition, full, single-parity-check,
//!   Hamming, extended Hamming, general Reed–Muller `RM(r, m)`, the extended
//!   binary Golay code `[24, 12, 8]`, and normalized caller generators over
//!   `GF(2)`, implementing [`lattica_engine::CodeMembership`] with honestly
//!   labeled maximum-likelihood (`Strategy::Exhaustive`, `Strategy::Wagner`,
//!   exact single-codeword / repetition) and bounded-distance
//!   (`Strategy::Plotkin`, `Strategy::Syndrome`) decoders.
//! - **Constructions A, B, C, and D ([`construction`])** —
//!   - [`LatticeA`]: `Λ_A = 2·Z^n + lift(C)` built from
//!     [`lattica::construct::construction_a_basis`].
//!   - [`LatticeB`]: `Λ_B = { x ∈ Z^n : x mod 2 ∈ C, Σ x_t ≡ 0 (mod 4) }`
//!     built from [`lattica::construct::construction_b_basis`].
//!   - [`ConstellationC`]: multi-level binary coset coding `2^a·Z^n + Σ_j 2^j·C_j`
//!     with Schur-closure lattice predicate and sequential multistage decoding.
//!   - [`LatticeD`]: nested-chain lattice `2^a·Z^n + span_Z { 2^j·b_i }` built
//!     from [`lattica::construct::construction_d_basis`].
//! - **Nested-lattice modem ([`modem`])** — Erez–Zamir self-similar
//!   modulation over `Λ_f / M·Λ_f` with exact rational/integer coordinate
//!   recovery via [`lattica::basis::CoordinateMap`], power-of-two `Scale`/`M`,
//!   MMSE scaling, transactional batch decoding, and zero steady-state heap
//!   allocation.
//! - **Sparse-graph LDLCs (`ldlc`, feature-gated)** — opt-in Sommer–Feder–Shalvi
//!   low-density lattice codes (`LdlcLattice`, `TriangularLdlc`), deterministic
//!   Latin-square and degree-capped lower-triangular expander ensembles, `O(dn)`
//!   triangular hypercube shaping with recursive `PinnedZero` tail dither, and
//!   parametric Gaussian-mixture BP decoding via `bp-engine::continuous`.
//!
//! Construction D' and non-binary (`q > 2`) algebraic lifts are deferred to future
//! releases.
//!
//! # Wire properties
//!
//! Two independent implementations of this codec agree bit-for-bit on: the
//! canonical membership and centered transmission residue rules ([`wire`]),
//! the little-endian generator row / message bit mapping ([`family`]), the
//! Cartan-aligned `E_8` basis convention ([`modem::VoronoiCodec::e8`]), and
//! the dither stream ([`dither`]). Each is frozen behind independent fixtures.
//!
//! Decoded codewords and modem cosets are decisions about noisy inputs, not
//! authenticated data; FEC supplies no integrity.

#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod account;
pub mod construction;
pub mod dither;
pub mod error;
pub mod family;
#[cfg(feature = "ldlc")]
#[cfg_attr(docsrs, doc(cfg(feature = "ldlc")))]
pub mod ldlc;
pub mod modem;
pub mod wire;

pub use account::{Gains, nominal_coding_gain};
pub use construction::{ConstellationC, LatticeA, LatticeB, LatticeD};
pub use dither::DitherStream;
pub use error::{CodecError, ConfigError};
pub use family::{BinaryCode, Strategy};
pub use modem::{ModemScratch, VoronoiCodec, mmse_alpha};
