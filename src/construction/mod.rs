//! Constructions A–D as channel codecs.
//!
//! Every generator matrix comes from `lattica`; every lattice-point decision
//! from `lattice-engine`; the code families from [`crate::family`]. This
//! tree owns the pairing, the message mappings, and the level orders.

pub mod a;

pub use a::LatticeA;
