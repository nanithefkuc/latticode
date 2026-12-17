//! Sparse-graph low-density lattice codes (LDLC), deterministic matrix
//! ensembles, unit lower-triangular shaping, and continuous Gaussian-mixture
//! belief-propagation decoding (`ldlc` feature).
//!
//! Unlike the exact finite-dimensional algebraic lattice constructions
//! ([`crate::construction`]) backed by [`lattica`] and [`lattica_engine`],
//! sparse-graph LDLCs define a lattice
//! `Λ(H) = { x ∈ R^n : H·x ∈ Z^n }` directly as the real kernel modulo `Z^n`
//! of a sparse, invertible parity-check matrix `H`. Encoding, shaping, and
//! dithering run in `O(d·n)` via forward substitution when `H` is unit
//! lower-triangular ([`TriangularLdlc`]), and iterative decoding runs in
//! `O(d·n)` per iteration via parametric Gaussian-mixture belief propagation in
//! [`bp_engine::continuous`].

mod decode;
mod lattice;
mod modem;
mod profile;

pub use decode::{
    CheckEnvelope, DecodeReport, Gaussian, LdlcDecoder, LdlcWorkspace, MixtureConfig, MixtureView,
    Schedule,
};
pub use lattice::{
    DOMAIN_LDLC_LATIN, DOMAIN_LDLC_TRI, LU_DET_MAX_DIM, LdlcLattice, TriangularLdlc,
};
pub use modem::{CoordinateSpec, LdlcModem, LdlcScratch};
pub use profile::WeightProfile;
