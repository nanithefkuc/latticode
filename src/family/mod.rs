//! Code families over the binary alphabet behind the engine's membership
//! seam.
//!
//! [`BinaryCode`] owns the prepared generator, dual parity matrix, and frozen
//! message↔codeword mapping for Hamming, extended Hamming, first-order
//! Reed–Muller, and normalized caller-supplied generators, paired with honest
//! exhaustive and bounded-distance syndrome [`Strategy`] selection. Nothing
//! in this tree computes a lattice fact or decides a lattice point.

mod binary;
mod decode;

pub use binary::{BINARY_MAX_LENGTH, BinaryCode, HAMMING_MAX_ORDER, REED_MULLER_MAX_ORDER};
pub use decode::{EXHAUSTIVE_CEILING, EXHAUSTIVE_CEILING_LOG, EXHAUSTIVE_WORK_CEILING, Strategy};
