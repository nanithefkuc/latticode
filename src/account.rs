//! Rate and gain accounting, computed from [`lattica`] facts.
//!
//! The nominal coding gain `γ_c = d²_min / V^(2/n)` (Forney, *Coset Codes I*)
//! classifies a lattice as a code: at matched rate and power it is the
//! asymptotic SNR advantage over the integer lattice. Everything here is
//! computed from the Gram matrix's determinant and `lattica`'s exact
//! census — never from a stored table, which would make acceptance tests
//! circular.
//!
//! These are classification quantities, not decode decisions: square roots and
//! logarithms live on reporting paths only.

// Integer-valued quantities convert to `f64` after exact validation.
#![allow(clippy::cast_precision_loss, clippy::as_conversions)]

use lattica::basis::Gram;
use lattica::error::{LatticeError, RangeError};
use lattica::shortvec::{DEFAULT_NODE_BUDGET, census};

use crate::CodecError;

/// The gain facts of one lattice, as computed from its Gram matrix.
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
/// Returns `Ok(None)` when `gram` is zero-dimensional (degenerate empty lattice)
/// or yields no shortest nonzero vector. Positive-definiteness is verified
/// through [`lattica::shortvec::census`] before evaluating the determinant so
/// indefinite or singular forms report
/// [`EnumerationError::NotALattice`](lattica::error::EnumerationError::NotALattice)
/// rather than fabricated determinant errors.
///
/// # Errors
///
/// [`CodecError::Enumeration`] if `gram` is not positive definite or the exact
/// census exhausts its node budget or overflows, and [`CodecError::Lattice`]
/// if `gram.det()` overflows `i64`.
pub fn nominal_coding_gain(gram: &Gram<i64>) -> Result<Option<Gains>, CodecError> {
    let n = gram.dim();
    if n == 0 {
        return Ok(None);
    }
    let census = census(gram, DEFAULT_NODE_BUDGET)?;
    let Some(min_norm_sq) = census.min_norm_sq else {
        return Ok(None);
    };
    let det_i64 = gram.det().map_err(range)?;
    let det = u128::try_from(det_i64).map_err(|_| CodecError::Lattice(LatticeError::Degenerate))?;

    // V² = det, so V^(2/n) = det^(1/n): one pow on the reporting path.
    let det_f = det as f64;
    let covolume_term = det_f.powf(1.0 / n as f64);
    let gain = min_norm_sq as f64 / covolume_term;
    Ok(Some(Gains {
        min_norm_sq: min_norm_sq as f64,
        covolume: det_f.sqrt(),
        nominal_coding_gain: gain,
        nominal_coding_gain_db: 10.0 * gain.log10(),
    }))
}

fn range(err: RangeError) -> CodecError {
    CodecError::Lattice(LatticeError::from(err))
}
