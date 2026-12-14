//! Lattice code constructions over linear codes.
//!
//! Every generator matrix comes from [`lattica`]; every lattice-point decision
//! comes from [`lattica_engine`]; the code families come from
//! [`crate::family`]. This module exposes [`LatticeA`], pairing a binary linear
//! code with its Construction A lattice `Λ = 2·Z^n + lift(C)`, its exact basis
//! and Gram matrix, rate accounting, and soft-decision quantizer view.

mod a;

pub use a::LatticeA;
