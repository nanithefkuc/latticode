//! The frozen representation surface between codes and lattices.
//!
//! Every conversion between a code's alphabet and a lattice's residue ring
//! lives here, because a disagreement between two implementations about any
//! of them is a decode failure that reproduces on exactly one side of a
//! link. The rules:
//!
//! - **Membership is canonical.** Residues for membership tests
//!   ([`CodeMembership::contains`](lattice_engine::CodeMembership::contains))
//!   are the canonical representatives in `[0, q)` — for binary codes, `0`
//!   and `1`.
//! - **Transmission is centered.** Coset leaders and transmitted lifts use
//!   the centered representative, through `lattica::Zq`; that convention
//!   first matters to the modem and is applied there, never silently here.
//! - **The binary map is the identity.** `GF(2) → Z_2` needs no choice; this
//!   is one reason the binary families are the default. A symbol-value map
//!   `GF(2^m) → Z_{2^m}` is *not* a ring map (XOR is not addition mod
//!   `2^m`); when such families arrive they will do so through a closure
//!   check at construction, because a lift that is not an additive subgroup
//!   is not a lattice however it is constructed.
//! - **Codewords are rows.** A generator matrix's rows are codewords; a
//!   message `u ∈ F_2^k` is a little-endian bit integer packed into
//!   `u64` words and encodes to `u·G`. The first generator row is message
//!   bit `0`.
//!
//! Bit packing follows the bit-matrix convention of the stack: bit `t` of a
//! coordinate vector is bit `t % 64` of word `t / 64`, little-endian within
//! each word.

// Masked single bits narrow between integer types; every conversion here is
// on a value proven to be 0 or 1.
#![allow(clippy::as_conversions)]

use crate::CodecError;

/// The modulus every binary family reports to the lattice layers.
///
/// # Panics
///
/// Never: two is nonzero.
///
/// # Examples
///
/// ```
/// use latticode::wire::binary_modulus;
///
/// assert_eq!(binary_modulus().get(), 2);
/// ```
#[must_use]
pub fn binary_modulus() -> core::num::NonZeroU32 {
    core::num::NonZeroU32::new(2).expect("2 is nonzero")
}

/// Packs canonical binary residues into little-endian `u64` words.
///
/// `out` must hold exactly `residues.len().div_ceil(64)` words. Every
/// residue must be `0` or `1`; anything else is out of range for the binary
/// modulus and is rejected rather than truncated.
///
/// # Errors
///
/// [`CodecError::LengthMismatch`] when `out` does not hold exactly
/// `div_ceil(len, 64)` words, and [`CodecError::ResidueOutOfRange`] for any
/// residue above `1`. Both leave `out` untouched.
///
/// # Examples
///
/// ```
/// use latticode::wire::pack_bits;
///
/// let residues = [1, 0, 1, 1, 0, 0, 0, 0, 1];
/// let mut words = [0u64; 1];
/// pack_bits(&residues, &mut words).unwrap();
///
/// // Bits 0, 2, 3, and 8 set: 0b100001101 in the single word.
/// assert_eq!(words, [0b1_0000_1101]);
/// ```
pub fn pack_bits(residues: &[u32], out: &mut [u64]) -> Result<(), CodecError> {
    let words_needed = residues.len().div_ceil(64);
    if out.len() != words_needed {
        return Err(CodecError::LengthMismatch {
            expected: words_needed,
            got: out.len(),
        });
    }
    // Validate every residue before writing any bit: a rejected call leaves
    // `out` untouched.
    if let Some(&residue) = residues.iter().find(|&&residue| residue > 1) {
        return Err(CodecError::ResidueOutOfRange {
            found: residue,
            modulus: 2,
        });
    }
    for (t, &residue) in residues.iter().enumerate() {
        if residue == 1 {
            out[t / 64] |= 1 << (t % 64);
        }
    }
    Ok(())
}

/// Unpacks `bits` canonical binary residues from little-endian `u64` words.
///
/// The mirror of [`pack_bits`]: `out` must hold exactly `bits` entries and
/// `words` at least `bits.div_ceil(64)` of them.
///
/// # Errors
///
/// [`CodecError::LengthMismatch`] when either buffer's length disagrees
/// with `bits`. `out` is untouched on failure.
///
/// # Examples
///
/// ```
/// use latticode::wire::{pack_bits, unpack_bits};
///
/// let round_trip = |bits: usize| {
///     let residues: Vec<u32> = (0..bits).map(|t| u32::from((t % 3 == 0) as bool)).collect();
///     let mut words = vec![0u64; bits.div_ceil(64)];
///     pack_bits(&residues, &mut words).unwrap();
///     let mut back = vec![0u32; bits];
///     unpack_bits(&words, bits, &mut back).unwrap();
///     back == residues
/// };
///
/// assert!(round_trip(1));
/// assert!(round_trip(63));
/// assert!(round_trip(64));
/// assert!(round_trip(129));
/// # Ok::<(), latticode::CodecError>(())
/// ```
pub fn unpack_bits(words: &[u64], bits: usize, out: &mut [u32]) -> Result<(), CodecError> {
    if words.len() != bits.div_ceil(64) {
        return Err(CodecError::LengthMismatch {
            expected: bits.div_ceil(64),
            got: words.len(),
        });
    }
    if out.len() != bits {
        return Err(CodecError::LengthMismatch {
            expected: bits,
            got: out.len(),
        });
    }
    for (t, slot) in out.iter_mut().enumerate() {
        *slot = u32::from(((words[t / 64] >> (t % 64)) & 1) as u8);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_rejects_out_of_range_residues_without_writing() {
        let mut out = [0u64; 1];
        let err = pack_bits(&[0, 1, 2], &mut out).unwrap_err();
        assert_eq!(
            err,
            CodecError::ResidueOutOfRange {
                found: 2,
                modulus: 2
            }
        );
        assert_eq!(out, [0]);
    }

    #[test]
    fn pack_rejects_wrong_word_count() {
        let err = pack_bits(&[0, 1], &mut [0u64; 2]).unwrap_err();
        assert_eq!(
            err,
            CodecError::LengthMismatch {
                expected: 1,
                got: 2
            }
        );
    }

    #[test]
    fn unpack_rejects_mismatched_buffers() {
        let words = [u64::MAX];
        let mut out = [0u32; 3];
        let err = unpack_bits(&words, 70, &mut out).unwrap_err();
        assert_eq!(
            err,
            CodecError::LengthMismatch {
                expected: 2,
                got: 1
            }
        );
    }
}
