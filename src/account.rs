//! Rate and gain accounting, computed from `lattica` facts.
//!
//! The nominal coding gain `γ_c = d²_min / V^(2/n)` (Forney, *Coset Codes
//! I*) classifies a lattice as a code: at matched rate and power it is the
//! asymptotic SNR advantage over the integer lattice. Everything here is
//! computed from the Gram matrix's determinant and `lattica`'s exact
//! census — never from a stored table, which would make the acceptance
//! tests circular.
//!
//! These are classification quantities, not decode decisions: the square
//! roots and logarithms live on reporting paths only, where the arithmetic
//! discipline invariant allows them.

// Integer-valued quantities convert to `f64` after exact bounds are known
// (determinants of the lattices in scope are far below 2^53).
#![allow(clippy::cast_precision_loss, clippy::as_conversions)]

use lattica::basis::Gram;
use lattica::error::{LatticeError, RangeError};
use lattica::shortvec::{DEFAULT_NODE_BUDGET, census};

use crate::CodecError;

/// The gain facts of one lattice, as computed — never tabulated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gains {
    /// The minimum squared norm `d²_min`.
    pub min_norm_sq: f64,
    /// The covolume `V` (square root of the Gram determinant).
    pub covolume: f64,
    /// The nominal coding gain `γ_c = d²_min / V^(2/n)`.
    pub nominal_coding_gain: f64,
    /// `γ_c` in decibels, `10 · log10(γ_c)`.
    pub nominal_coding_gain_db: f64,
}

/// Computes the nominal coding gain of a lattice from its Gram matrix.
///
/// # Errors
///
/// [`CodecError::Decode`] if the exact census exhausts its node budget, and
/// [`CodecError::Lattice`] on determinant overflow.
pub fn nominal_coding_gain(gram: &Gram<i64>) -> Result<Gains, CodecError> {
    let n = gram.dim();
    let det: u128 = u128::try_from(gram.det().map_err(range)?).map_err(|_| {
        CodecError::Lattice(LatticeError::from(RangeError::Overflow {
            op: lattica::error::Op::Mul,
            width_bits: 128,
        }))
    })?;
    let census = census(gram, DEFAULT_NODE_BUDGET).map_err(CodecError::from)?;
    let Some(min_norm_sq) = census.min_norm_sq else {
        // The zero lattice has no nonzero vector; its gain is undefined and
        // reported as zero rather than invented.
        return Ok(Gains {
            min_norm_sq: 0.0,
            covolume: 0.0,
            nominal_coding_gain: 0.0,
            nominal_coding_gain_db: 0.0,
        });
    };

    // V² = det, so V^(2/n) = det^(1/n): one pow on the reporting path.
    let det_f = det as f64;
    let covolume_term = det_f.powf(1.0 / n as f64);
    let gain = min_norm_sq as f64 / covolume_term;
    Ok(Gains {
        min_norm_sq: min_norm_sq as f64,
        covolume: det_f.sqrt(),
        nominal_coding_gain: gain,
        nominal_coding_gain_db: 10.0 * gain.log10(),
    })
}

fn range(err: RangeError) -> CodecError {
    CodecError::Lattice(LatticeError::from(err))
}
