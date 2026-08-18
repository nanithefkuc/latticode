//! Code families over the binary alphabet, behind the engine's membership
//! seam.
//!
//! [`binary`] owns the families and the
//! [`CodeMembership`](lattice_engine::CodeMembership) implementations;
//! [`decode`] owns the two decode strategies. Nothing in this tree computes
//! a lattice fact or decides a lattice point.

pub mod binary;
pub mod decode;

pub use binary::{BinaryCode, HAMMING_MAX_ORDER, REED_MULLER_MAX_ORDER};
pub use decode::{EXHAUSTIVE_CEILING, EXHAUSTIVE_CEILING_LOG, Strategy};
