//! Lattice code constructions over linear codes.
//!
//! Every generator matrix comes from [`lattica`]; every lattice-point decision
//! comes from [`lattica_engine`]; the code families come from
//! [`crate::family`]. This module exposes [`LatticeA`], [`LatticeB`],
//! [`ConstellationC`], and [`LatticeD`], pairing binary linear codes and
//! nested chains with their Construction A/B/C/D lattices and constellations,
//! exact bases and Gram matrices, rate accounting, coset bijections, and
//! soft-decision quantizer views.

mod a;
mod b;
mod c;
mod d;

pub use a::LatticeA;
pub use b::LatticeB;
pub use c::ConstellationC;
pub use d::LatticeD;

use lattica_engine::{COORD_LIMIT, DecodeError};

use crate::ConfigError;
use crate::family::BinaryCode;

/// Maximum number of binary coding levels supported by [`ConstellationC`] and
/// [`LatticeD`], keeping `2^a <= 2^30` inside `u32`/`i32` and `4^a <= 2^60`
/// inside `i64`.
pub const MAX_LEVELS: usize = 30;

/// Pre-validates quantizer input/output lengths, finiteness, and `COORD_LIMIT`
/// before any level scaling takes place.
pub(crate) fn validate_quantizer_io(x: &[f64], out: &[i64], dim: usize) -> Result<(), DecodeError> {
    if x.len() != dim {
        return Err(DecodeError::LengthMismatch {
            expected: dim,
            found: x.len(),
        });
    }
    if out.len() != dim {
        return Err(DecodeError::LengthMismatch {
            expected: dim,
            found: out.len(),
        });
    }
    for (index, &v) in x.iter().enumerate() {
        if !v.is_finite() {
            return Err(DecodeError::NonFinite { index });
        }
        if v.abs() > COORD_LIMIT {
            return Err(DecodeError::CoordinateOutOfRange { index });
        }
    }
    Ok(())
}

/// Checks whether `C_j * C_j ⊆ C_{j+1}` for every adjacent level pair `j`,
/// which is the exact necessary and sufficient condition for Construction C
/// to form a lattice (and for `Λ_D == Γ_C`).
pub(crate) fn is_schur_closed_chain(codes: &[BinaryCode]) -> bool {
    for j in 0..codes.len().saturating_sub(1) {
        let generator = codes[j].generator();
        let parity = codes[j + 1].parity();
        let k = generator.rows();
        let h_rows = parity.rows();
        if k == 0 || h_rows == 0 {
            continue;
        }
        let row_bytes = generator.row_bytes();
        for r in 0..k {
            let row_r = generator.row(r);
            for s in r..k {
                let row_s = generator.row(s);
                for check_row in 0..h_rows {
                    let h_row = parity.row(check_row);
                    let mut sum = 0u32;
                    for b in 0..row_bytes {
                        sum ^= (row_r[b] & row_s[b] & h_row[b]).count_ones();
                    }
                    if !sum.is_multiple_of(2) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Computes the exact Barnes–Sloane distance squared
/// `min(4^a, min_{j: k_j > 0} 4^j * d_H(C_j))` in `u128` without spurious
/// intermediate overflow.
pub(crate) fn barnes_sloane_distance_sq(codes: &[BinaryCode]) -> Result<i64, ConfigError> {
    let a = codes.len();
    let mut best = 1u128 << (2 * a);
    for (j, code) in codes.iter().enumerate() {
        if let Some(d) = code.minimum_distance()? {
            let d_u128 = u128::try_from(d).unwrap_or(u128::MAX);
            let term = (1u128 << (2 * j)).saturating_mul(d_u128);
            best = best.min(term);
        }
    }
    Ok(i64::try_from(best).expect("4^MAX_LEVELS <= 2^60 fits i64"))
}
