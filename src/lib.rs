//! Binary Construction A lattice codes and exact self-similar
//! nested-lattice modems over the AWGN channel.
//!
//! > `latticode` is a codec layer, not a library of mathematics. Exact
//! > lattice arithmetic — bases, Gram matrices, coordinate solves, exact
//! > enumeration, Construction A generators — comes from [`lattica`]. Every
//! > real-vector lattice-point decision and `mod Λ` shaping step comes from
//! > [`lattica_engine`]. GF(2) dense bit-matrix algebra comes from [`gfm`].
//! > This crate owns the binary code family adapters, the frozen
//! > codeword↔lattice wire format, Construction A channel coding, rate and
//! > gain accounting, the deterministic dither stream, and the exact
//! > self-similar nested-lattice modem. It contains no `unsafe` and no
//! > crate-owned SIMD.
//!
//! # Scope (`0.1.0`)
//!
//! A nested-lattice codec transmits bits as coset points of a fine lattice
//! `Λ_f` reduced modulo a coarse shaping sublattice `Λ_s = M·Λ_f`:
//!
//! - **Code families ([`family`])** — Hamming, extended Hamming, first-order
//!   Reed–Muller, and normalized caller generators over `GF(2)`, implementing
//!   [`lattica_engine::CodeMembership`] with honestly labeled
//!   maximum-likelihood (`Strategy::Exhaustive`) and bounded-distance
//!   (`Strategy::Syndrome`) decoders.
//! - **Construction A ([`construction`])** — `Λ = 2·Z^n + lift(C)` built from
//!   [`lattica::construct::construction_a_basis`] and decoded through
//!   [`lattica_engine::ConstructionA`].
//! - **Nested-lattice modem ([`modem`])** — Erez–Zamir self-similar
//!   modulation over `Λ_f / M·Λ_f` with exact rational/integer coordinate
//!   recovery via [`lattica::basis::CoordinateMap`], power-of-two `Scale`/`M`,
//!   MMSE scaling, transactional batch decoding, and zero steady-state heap
//!   allocation.
//!
//! Multi-level constructions (Constructions B, C, and D) and non-binary
//! families are deferred to future releases.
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

pub mod account;
pub mod construction;
pub mod dither;
pub mod error;
pub mod family;
pub mod modem;
pub mod wire;

pub use account::{Gains, nominal_coding_gain};
pub use construction::LatticeA;
pub use dither::DitherStream;
pub use error::{CodecError, ConfigError};
pub use family::{BinaryCode, Strategy};
pub use modem::{ModemScratch, VoronoiCodec, mmse_alpha};
