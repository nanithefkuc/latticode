//! Code families over the binary alphabet behind the engine's membership
//! seam.
//!
//! [`BinaryCode`] owns the prepared generator, dual parity matrix, precomputed
//! message extractor, and frozen message↔codeword mapping for zero, repetition,
//! full-space, single-parity-check, Hamming, extended Hamming, general
//! Reed–Muller, extended binary Golay, and normalized caller-supplied
//! generators, paired with honest [`Strategy`] selection. Nothing in this tree
//! computes a lattice fact or decides a lattice point.

mod binary;
mod decode;

pub use binary::{BINARY_MAX_LENGTH, BinaryCode, HAMMING_MAX_ORDER, REED_MULLER_MAX_ORDER};
pub(crate) use binary::{build_message_decoder, check_exhaustive_budget, solve_message_word};
pub use decode::{EXHAUSTIVE_CEILING, EXHAUSTIVE_CEILING_LOG, EXHAUSTIVE_WORK_CEILING, Strategy};
