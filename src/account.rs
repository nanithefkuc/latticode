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
use lattica::error::{EnumerationError, LatticeError, Op, RangeError, ReduceError};
use lattica::reduce::{Delta, lll};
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

/// Computes nominal coding gain directly from exact dimension, minimum squared
/// distance, and binary log-covolume `log2(V)`.
///
/// Returns `None` when `dim == 0` or `min_norm_sq == 0`. Evaluating
/// `V^(2/n) = 2^(2 · log2(V) / n)` in the exponent keeps `nominal_coding_gain`
/// finite and accurate even when `V >= 2^128` (or `>= 2^1024`, where `covolume`
/// saturates to `+inf` while `nominal_coding_gain` remains finite).
#[must_use]
pub fn gains_from_log2_covolume(
    dim: usize,
    min_norm_sq: u128,
    log2_covolume: usize,
) -> Option<Gains> {
    if dim == 0 || min_norm_sq == 0 {
        return None;
    }
    let min_norm_f = min_norm_sq as f64;
    let covolume = 2.0_f64.powf(log2_covolume as f64);
    let covolume_term = 2.0_f64.powf((2.0 * log2_covolume as f64) / dim as f64);
    let gain = min_norm_f / covolume_term;
    Some(Gains {
        min_norm_sq: min_norm_f,
        covolume,
        nominal_coding_gain: gain,
        nominal_coding_gain_db: 10.0 * gain.log10(),
    })
}

/// Computes the nominal coding gain of a lattice from its Gram matrix.
///
/// Returns `Ok(None)` when `gram` is zero-dimensional (degenerate empty lattice)
/// or yields no shortest nonzero vector. LLL-reduces the Gram matrix first
/// (widening to `Gram<i128>` when `i64` reduction overflows) so skewed bases
/// enumerate reliably; positive-definiteness is verified before reporting any
/// result so indefinite or singular forms return
/// [`EnumerationError::NotALattice`].
///
/// # Errors
///
/// [`CodecError::Enumeration`] if `gram` is not positive definite or the exact
/// census exhausts its node budget or overflows, and [`CodecError::Lattice`]
/// if `gram.det()` overflows `i128`.
pub fn nominal_coding_gain(gram: &Gram<i64>) -> Result<Option<Gains>, CodecError> {
    let n = gram.dim();
    if n == 0 {
        return Ok(None);
    }
    match lll(gram, Delta::STRONG) {
        Ok(reduced) => {
            let stats = census(&reduced.gram, DEFAULT_NODE_BUDGET)?;
            let Some(min_norm_sq) = stats.min_norm_sq else {
                return Ok(None);
            };
            let min_norm_u128 = u128::try_from(min_norm_sq)
                .map_err(|_| CodecError::Lattice(LatticeError::Degenerate))?;
            let det = match reduced.gram.det() {
                Ok(det_i64) => u128::try_from(det_i64)
                    .map_err(|_| CodecError::Lattice(LatticeError::Degenerate))?,
                Err(RangeError::Overflow { .. }) => {
                    let wide = widen_gram(&reduced.gram)?;
                    let det_i128 = wide.det().map_err(range)?;
                    u128::try_from(det_i128)
                        .map_err(|_| CodecError::Lattice(LatticeError::Degenerate))?
                }
                Err(err) => return Err(range(err)),
            };
            Ok(Some(gains_from_det(n, min_norm_u128, det)))
        }
        Err(ReduceError::NotFullRank { .. } | ReduceError::Singular) => {
            Err(CodecError::Enumeration(EnumerationError::NotALattice))
        }
        Err(_) => {
            let wide = widen_gram(gram)?;
            match lll(&wide, Delta::STRONG) {
                Ok(reduced_128) => {
                    let stats = census(&reduced_128.gram, DEFAULT_NODE_BUDGET)?;
                    let Some(min_norm_sq) = stats.min_norm_sq else {
                        return Ok(None);
                    };
                    let min_norm_u128 = u128::try_from(min_norm_sq)
                        .map_err(|_| CodecError::Lattice(LatticeError::Degenerate))?;
                    let det_i128 = reduced_128.gram.det().map_err(range)?;
                    let det = u128::try_from(det_i128)
                        .map_err(|_| CodecError::Lattice(LatticeError::Degenerate))?;
                    Ok(Some(gains_from_det(n, min_norm_u128, det)))
                }
                Err(ReduceError::NotFullRank { .. } | ReduceError::Singular) => {
                    Err(CodecError::Enumeration(EnumerationError::NotALattice))
                }
                Err(_) => {
                    let stats = census(gram, DEFAULT_NODE_BUDGET)?;
                    let Some(min_norm_sq) = stats.min_norm_sq else {
                        return Ok(None);
                    };
                    let min_norm_u128 = u128::try_from(min_norm_sq)
                        .map_err(|_| CodecError::Lattice(LatticeError::Degenerate))?;
                    let det_i128 = wide.det().map_err(range)?;
                    let det = u128::try_from(det_i128)
                        .map_err(|_| CodecError::Lattice(LatticeError::Degenerate))?;
                    Ok(Some(gains_from_det(n, min_norm_u128, det)))
                }
            }
        }
    }
}

/// Computes the exact minimum squared norm of an integral lattice after
/// LLL reduction (with `i128` widening fallback).
pub(crate) fn lll_reduced_min_norm_sq(gram: &Gram<i64>) -> Result<Option<i64>, CodecError> {
    let n = gram.dim();
    if n == 0 {
        return Ok(None);
    }
    match lll(gram, Delta::STRONG) {
        Ok(reduced) => Ok(census(&reduced.gram, DEFAULT_NODE_BUDGET)?.min_norm_sq),
        Err(ReduceError::NotFullRank { .. } | ReduceError::Singular) => {
            Err(CodecError::Enumeration(EnumerationError::NotALattice))
        }
        Err(_) => {
            let wide = widen_gram(gram)?;
            match lll(&wide, Delta::STRONG) {
                Ok(reduced_128) => {
                    let stats = census(&reduced_128.gram, DEFAULT_NODE_BUDGET)?;
                    stats
                        .min_norm_sq
                        .map(|val| {
                            i64::try_from(val).map_err(|_| {
                                range(RangeError::Overflow {
                                    op: Op::Add,
                                    width_bits: 64,
                                })
                            })
                        })
                        .transpose()
                }
                Err(ReduceError::NotFullRank { .. } | ReduceError::Singular) => {
                    Err(CodecError::Enumeration(EnumerationError::NotALattice))
                }
                Err(_) => Ok(census(gram, DEFAULT_NODE_BUDGET)?.min_norm_sq),
            }
        }
    }
}

fn widen_gram(gram: &Gram<i64>) -> Result<Gram<i128>, CodecError> {
    let n = gram.dim();
    let mut data = Vec::with_capacity(n * n);
    for &entry in gram.as_matrix().as_slice() {
        data.push(i128::from(entry));
    }
    Gram::from_rows(n, &data).map_err(CodecError::Lattice)
}

fn gains_from_det(dim: usize, min_norm_sq: u128, det: u128) -> Gains {
    // V² = det, so V^(2/n) = det^(1/n): one pow on the reporting path.
    let min_norm_f = min_norm_sq as f64;
    let det_f = det as f64;
    let covolume_term = det_f.powf(1.0 / dim as f64);
    let gain = min_norm_f / covolume_term;
    Gains {
        min_norm_sq: min_norm_f,
        covolume: det_f.sqrt(),
        nominal_coding_gain: gain,
        nominal_coding_gain_db: 10.0 * gain.log10(),
    }
}

fn range(err: RangeError) -> CodecError {
    CodecError::Lattice(LatticeError::from(err))
}
