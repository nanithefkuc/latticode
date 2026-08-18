//! Lattice codes from Constructions A–D over the AWGN channel.
//!
//! > `latticode` is a codec, not a library of mathematics. Lattice
//! > arithmetic — bases, Gram matrices, exact integer linear algebra,
//! > reduction, the code-free Construction A/D generators — comes from
//! > `lattica`. Every selection of a lattice point from a real target —
//! > nearest, listed, maximum-likelihood, `mod Λ`, dithered shaping — comes
//! > from `lattice-engine`. GF(2)/GF(2^m) code algebra comes from `gfm` and
//! > `fgf`. This crate owns the code families, the codeword↔lattice mapping,
//! > Constructions A–D as channel codecs, rate adaptation, and the
//! > message↔coset wire format. It contains no `unsafe` and no SIMD.
//!
//! # What that means
//!
//! A lattice code transmits bits as points of a fine lattice `Λ_f` reduced
//! modulo a coarse shaping lattice `Λ_s ⊆ Λ_f`. The codebook is the finite
//! quotient `Λ_f / Λ_s`. Constructions A–D build `Λ_f` from error-correcting
//! codes:
//!
//! - **Construction A** — `Λ = q·Z^n + lift(C)` for a linear code `C` over
//!   `Z_q`; decode through `lattice-engine`'s soft-decision
//!   `CodeMembership` seam.
//! - **Construction B** — the even-weight refinement with the coordinate-sum
//!   congruence `Σx_i ≡ 0 (mod 4)`.
//! - **Construction C** — the multilevel code formula, a constellation that
//!   is a lattice exactly when the level chain is Schur-closed.
//! - **Construction D** — the multilevel lattice from a nested chain of
//!   codes, decoded stage by stage.
//!
//! The modem side is the Erez–Zamir scheme: a dither uniform over the
//! shaping Voronoi region makes the transmitted signal power exact and
//! independent of the message, an MMSE scaling turns the channel into
//! modulo-lattice noise, and a lattice decode recovers the coset.
//!
//! # Wire properties
//!
//! Two independent implementations of this codec must agree on: the
//! `GF(2^m) → Z_{2^m}` representation maps ([`wire`]), the residue
//! convention (canonical for membership, centered for coset leaders), the
//! coset ordering, the Construction D level order, and the dither stream.
//! Each is specified, frozen, and guarded by fixtures; changing one is a
//! version break, not a refactor. Decision paths use IEEE-exact operations
//! only (add, subtract, multiply, compare, round) — no fused multiply-add,
//! no reassociation — so two peers on different architectures decode a
//! boundary identically, inheriting the guarantee `lattice-engine` froze for
//! its tie rules.
//!
//! Decoded codewords are decisions about noisy inputs, not authenticated
//! data; FEC supplies no integrity.
//!
//! # Status
//!
//! Early development. The binary code families — Hamming, extended Hamming,
//! first-order Reed–Muller, and caller-supplied generators — implement the
//! engine's [`CodeMembership`](lattice_engine::CodeMembership) seam with
//! honestly labeled maximum-likelihood and bounded-distance decoders. The
//! constructions and the modem land incrementally, correctness gated on
//! reproducing published lattice identities and constants (never on
//! asserting this crate's own output).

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
pub use family::{BinaryCode, EXHAUSTIVE_CEILING, EXHAUSTIVE_CEILING_LOG, Strategy};
pub use modem::{ModemScratch, VoronoiCodec, mmse_alpha};
pub use wire::{binary_modulus, pack_bits, unpack_bits};
