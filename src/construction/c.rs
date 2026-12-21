//! Construction C: multi-level binary coset coding `Γ_C = 2^a·Z^n + Σ_j 2^j·C_j`.
//!
//! Unlike Construction A (`a = 1`) and Construction D (which closes an integer
//! lattice from a nested chain), Construction C is generally a non-lattice
//! constellation unless the level codes form a Schur-closed chain
//! (`C_j * C_j ⊆ C_{j+1}` for every adjacent pair `j`). It implements
//! [`lattica_engine::Quantizer`] via sequential multistage decoding (MSD),
//! peeling one binary bit-plane per coding level before a final `2^a·Z^n`
//! rounding step.

use core::num::NonZeroU32;

use lattica::Zq;
use lattica::error::{LatticeError, Op, RangeError};
use lattica_engine::{
    CodeMembership, ConstructionA, DecodeError, Quantizer, Scratch, round_nearest,
};

use crate::account::{Gains, gains_from_log2_covolume};
use crate::family::{BINARY_MAX_LENGTH, BinaryCode};
use crate::{CodecError, ConfigError};

/// A multi-level binary Construction C constellation
/// `Γ_C = 2^a·Z^n + Σ_{j=0}^{a-1} 2^j·C_j`.
///
/// The constellation forms a lattice if and only if adjacent level codes are
/// Schur-closed (`C_j * C_j ⊆ C_{j+1}`), which [`ConstellationC::is_lattice`]
/// checks at construction. Multi-stage decoding (`Quantizer`) peels binary
/// levels `0..a` sequentially through [`ConstructionA`] and finishes with
/// `2^a·Z^n` coordinatewise rounding.
#[derive(Debug, Clone)]
pub struct ConstellationC {
    codes: Vec<BinaryCode>,
    zq_2a: Zq,
    dim: usize,
    is_lattice: bool,
}

impl ConstellationC {
    /// Builds a Construction C constellation from `codes` (`C_0, ..., C_{a-1}`).
    ///
    /// Level `j` scales `C_j` by `2^j` with `1 <= a <= MAX_LEVELS`. All codes
    /// must share the same block length `n`.
    ///
    /// # Errors
    ///
    /// - [`ConfigError::Degenerate`] when `codes` is empty.
    /// - [`ConfigError::ParameterTooLarge`] when `codes.len() > MAX_LEVELS`.
    /// - [`ConfigError::DimensionMismatch`] when any code differs from
    ///   `codes[0].length()`.
    /// - [`ConfigError::Lattice`] if the underlying residue ring rejects `2^a`.
    pub fn new(codes: Vec<BinaryCode>) -> Result<Self, ConfigError> {
        if codes.is_empty() {
            return Err(ConfigError::Degenerate);
        }
        if codes.len() > super::MAX_LEVELS {
            return Err(ConfigError::ParameterTooLarge {
                value: codes.len(),
                max: super::MAX_LEVELS,
            });
        }
        let dim = codes[0].length();
        for code in &codes[1..] {
            if code.length() != dim {
                return Err(ConfigError::DimensionMismatch {
                    expected: dim,
                    got: code.length(),
                });
            }
        }
        let is_lattice = super::is_schur_closed_chain(&codes);
        let modulus = NonZeroU32::MIN.saturating_add((1u32 << codes.len()) - 1);
        let zq_2a = Zq::new(modulus)?;
        Ok(Self {
            codes,
            zq_2a,
            dim,
            is_lattice,
        })
    }

    /// Number of binary coding levels `a`.
    #[must_use]
    pub const fn levels(&self) -> usize {
        self.codes.len()
    }

    /// The slice of level codes `[C_0, ..., C_{a-1}]`.
    #[must_use]
    pub fn codes(&self) -> &[BinaryCode] {
        &self.codes
    }

    /// The multi-stage quantizer view of this constellation (`Self`).
    #[must_use]
    pub const fn quantizer(&self) -> &Self {
        self
    }

    /// Ambient coordinate dimension `n`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Coarse integer lattice scale `2^a`.
    #[must_use]
    pub const fn exponent(&self) -> i64 {
        1i64 << self.codes.len()
    }

    /// Whether `Γ_C` is additively closed (a lattice), i.e., `C_j * C_j ⊆ C_{j+1}`
    /// holds for every adjacent level pair.
    #[must_use]
    pub const fn is_lattice(&self) -> bool {
        self.is_lattice
    }

    /// Whether the multistage quantizer provably minimizes Euclidean distance.
    ///
    /// Exact only when `levels() == 1` with a maximum-likelihood level code,
    /// or when every level code has dimension zero (`2^a·Z^n`).
    #[must_use]
    pub fn is_maximum_likelihood(&self) -> bool {
        (self.codes.len() == 1 && self.codes[0].is_maximum_likelihood()) || self.info_bits() == 0
    }

    /// Total information bits `Σ_j k_j` per `2^a·Z^n` fundamental region.
    #[must_use]
    pub fn info_bits(&self) -> usize {
        self.codes.iter().map(BinaryCode::dimension).sum()
    }

    /// Total code rate in bits per ambient dimension, `(Σ_j k_j) / n`.
    #[must_use]
    pub fn rate(&self) -> f64 {
        let info = u32::try_from(self.info_bits()).unwrap_or(u32::MAX);
        let n = u32::try_from(self.dim).unwrap_or(u32::MAX);
        f64::from(info) / f64::from(n)
    }

    /// Effective fundamental region volume `2^(a·n − Σ_j k_j)`.
    ///
    /// # Errors
    ///
    /// [`ConfigError::Lattice`] with overflow at `128` bits when
    /// `a·n − Σ_j k_j >= 128`.
    pub fn effective_covolume(&self) -> Result<u128, ConfigError> {
        let exp = self.codes.len() * self.dim - self.info_bits();
        if exp >= 128 {
            return Err(ConfigError::Lattice(
                RangeError::Overflow {
                    op: Op::Mul,
                    width_bits: 128,
                }
                .into(),
            ));
        }
        Ok(1u128 << exp)
    }

    /// Exact minimum squared Euclidean distance between distinct points of `Γ_C`,
    /// given by the Barnes–Sloane formula `min(4^a, min_{j: k_j > 0} 4^j·d_H(C_j))`.
    ///
    /// # Errors
    ///
    /// Propagates any [`ConfigError`] from computing a component code's minimum
    /// Hamming distance.
    pub fn minimum_distance_sq(&self) -> Result<i64, ConfigError> {
        super::barnes_sloane_distance_sq(&self.codes)
    }

    /// Nominal coding gain of `Γ_C` derived from its exact minimum squared
    /// distance and effective log2-covolume.
    ///
    /// # Errors
    ///
    /// Propagates [`ConfigError`] from [`ConstellationC::minimum_distance_sq`]
    /// or returns [`ConfigError::Degenerate`] if the geometry is trivial.
    pub fn gains(&self) -> Result<Gains, ConfigError> {
        let min_dist_sq = self.minimum_distance_sq()?;
        let d_u128 = u128::try_from(min_dist_sq).unwrap_or(0);
        let log2_v = self.codes.len() * self.dim - self.info_bits();
        gains_from_log2_covolume(self.dim, d_u128, log2_v).ok_or(ConfigError::Degenerate)
    }

    /// Tests whether an integer vector `x` lies in `Γ_C`.
    ///
    /// Extracts bit plane `j` in `[0, 2)` from two's-complement coordinates
    /// (overflow-free including at `i64::MIN`) and checks `C_j` membership for
    /// every `j in 0..a`.
    ///
    /// # Errors
    ///
    /// [`LatticeError::Range`] with [`RangeError::Shape`] when `x.len() != dim()`.
    pub fn contains(&self, x: &[i64]) -> Result<bool, LatticeError> {
        let n = self.dim;
        if x.len() != n {
            return Err(RangeError::Shape {
                expected: n,
                found: x.len(),
            }
            .into());
        }
        match n {
            0..=32 => Ok(self.contains_with::<32>(x)),
            33..=64 => Ok(self.contains_with::<64>(x)),
            65..=256 => Ok(self.contains_with::<256>(x)),
            _ => Ok(self.contains_with::<BINARY_MAX_LENGTH>(x)),
        }
    }

    fn contains_with<const N: usize>(&self, x: &[i64]) -> bool {
        let n = self.dim;
        let mut bits = [0u32; N];
        for (j, code) in self.codes.iter().enumerate() {
            extract_bit_plane(x, j, &mut bits[..n]);
            if !code.contains(&bits[..n]) {
                return false;
            }
        }
        true
    }

    /// Encodes `a` level messages into a canonical non-negative coset
    /// representative `out[t] ∈ [0, 2^a)` of `Γ_C / 2^a·Z^n`.
    ///
    /// Transactional: validates all slice lengths, message word counts, and
    /// unused high message bits before modifying `out`.
    ///
    /// # Errors
    ///
    /// - [`CodecError::LengthMismatch`] when `level_messages.len() != levels()`,
    ///   `out.len() != dim()`, or any `level_messages[j]` does not match
    ///   `codes[j].dimension().div_ceil(64)`.
    /// - [`CodecError::MessageBits`] when any level message has a set bit at or
    ///   above `codes[j].dimension()`.
    pub fn encode_coset_into(
        &self,
        level_messages: &[&[u64]],
        out: &mut [i64],
    ) -> Result<(), CodecError> {
        let a = self.codes.len();
        let n = self.dim;
        if level_messages.len() != a {
            return Err(CodecError::LengthMismatch {
                expected: a,
                got: level_messages.len(),
            });
        }
        if out.len() != n {
            return Err(CodecError::LengthMismatch {
                expected: n,
                got: out.len(),
            });
        }
        match n {
            0..=32 => self.encode_coset_with::<32>(level_messages, out),
            33..=64 => self.encode_coset_with::<64>(level_messages, out),
            65..=256 => self.encode_coset_with::<256>(level_messages, out),
            _ => self.encode_coset_with::<BINARY_MAX_LENGTH>(level_messages, out),
        }
    }

    fn encode_coset_with<const N: usize>(
        &self,
        level_messages: &[&[u64]],
        out: &mut [i64],
    ) -> Result<(), CodecError> {
        let n = self.dim;
        let mut acc = [0u32; N];
        let mut cw = [0u32; N];
        for (j, (&msg, code)) in level_messages.iter().zip(&self.codes).enumerate() {
            code.encode_into(msg, &mut cw[..n])?;
            for (slot, &bit) in acc[..n].iter_mut().zip(&cw[..n]) {
                *slot |= bit << j;
            }
        }
        for (dst, &val) in out.iter_mut().zip(&acc[..n]) {
            *dst = i64::from(val);
        }
        Ok(())
    }

    /// Extracts the `a` level messages of an integer point `point ∈ Γ_C`
    /// modulo `2^a·Z^n`.
    ///
    /// Transactional: validates `point` and every destination slice before
    /// decoding, and commits to `level_messages_out` only after all `a` levels
    /// succeed.
    ///
    /// # Errors
    ///
    /// - [`CodecError::LengthMismatch`] when `point.len() != dim()`,
    ///   `level_messages_out.len() != levels()`, or any
    ///   `level_messages_out[j].len() != codes[j].dimension().div_ceil(64)`.
    /// - [`CodecError::NotInLattice`] when any bit plane of `point` fails
    ///   `C_j` membership.
    pub fn extract_coset_into(
        &self,
        point: &[i64],
        level_messages_out: &mut [&mut [u64]],
    ) -> Result<(), CodecError> {
        let a = self.codes.len();
        let n = self.dim;
        if point.len() != n {
            return Err(CodecError::LengthMismatch {
                expected: n,
                got: point.len(),
            });
        }
        if level_messages_out.len() != a {
            return Err(CodecError::LengthMismatch {
                expected: a,
                got: level_messages_out.len(),
            });
        }
        for (slot, code) in level_messages_out.iter().zip(&self.codes) {
            let expected_words = code.dimension().div_ceil(64);
            if slot.len() != expected_words {
                return Err(CodecError::LengthMismatch {
                    expected: expected_words,
                    got: slot.len(),
                });
            }
        }

        match n {
            0..=32 => self.extract_coset_with::<32>(point, level_messages_out),
            33..=64 => self.extract_coset_with::<64>(point, level_messages_out),
            65..=256 => self.extract_coset_with::<256>(point, level_messages_out),
            _ => self.extract_coset_with::<BINARY_MAX_LENGTH>(point, level_messages_out),
        }
    }

    fn extract_coset_with<const N: usize>(
        &self,
        point: &[i64],
        level_messages_out: &mut [&mut [u64]],
    ) -> Result<(), CodecError> {
        let n = self.dim;
        let mut staged = [0u64; super::MAX_LEVELS];
        let mut cw = [0u32; N];
        for (j, code) in self.codes.iter().enumerate() {
            extract_bit_plane(point, j, &mut cw[..n]);
            let words_j = code.dimension().div_ceil(64);
            code.decode_message_into(&cw[..n], &mut staged[j..j + words_j])
                .map_err(|err| match err {
                    CodecError::NotACodeword => CodecError::NotInLattice,
                    other => other,
                })?;
        }
        for (j, slot) in level_messages_out.iter_mut().enumerate() {
            if !slot.is_empty() {
                slot[0] = staged[j];
            }
        }
        Ok(())
    }

    fn nearest_with<const N: usize>(
        &self,
        x: &[f64],
        out: &mut [i64],
        scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        let n = self.dim;
        let a = self.codes.len();
        let mut acc = [0u32; N];
        let mut stage_target = [0.0f64; N];
        let mut stage_point = [0i64; N];

        for (j, code) in self.codes.iter().enumerate() {
            let inv_scale = inv_pow2(j);
            for (dst, (&xi, &offset)) in stage_target[..n].iter_mut().zip(x.iter().zip(&acc[..n])) {
                *dst = (xi - f64::from(offset)) * inv_scale;
            }
            let stage =
                ConstructionA::new(code).map_err(|_| DecodeError::InvalidScale { scale: 1 })?;
            stage.nearest(&stage_target[..n], &mut stage_point[..n], scratch)?;
            for (slot, &pt) in acc[..n].iter_mut().zip(&stage_point[..n]) {
                *slot |= u32::from((pt & 1) != 0) << j;
            }
        }

        let inv_2a = inv_pow2(a);
        for (dst, (&xi, &offset)) in stage_target[..n].iter_mut().zip(x.iter().zip(&acc[..n])) {
            let centered = self.zq_2a.lift(offset);
            *dst = (xi - f64::from(centered)) * inv_2a;
        }
        round_nearest(&stage_target[..n], &mut stage_point[..n])?;
        for ((dst, &offset), &step) in out.iter_mut().zip(&acc[..n]).zip(&stage_point[..n]) {
            let centered = self.zq_2a.lift(offset);
            *dst = i64::from(centered) + (step << a);
        }
        Ok(())
    }
}

impl Quantizer for ConstellationC {
    fn dim(&self) -> usize {
        self.dim
    }

    fn scale(&self) -> i64 {
        1
    }

    fn nearest(
        &self,
        x: &[f64],
        out: &mut [i64],
        scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        let n = self.dim;
        super::validate_quantizer_io(x, out, n)?;
        match n {
            0..=32 => self.nearest_with::<32>(x, out, scratch),
            33..=64 => self.nearest_with::<64>(x, out, scratch),
            65..=256 => self.nearest_with::<256>(x, out, scratch),
            _ => self.nearest_with::<BINARY_MAX_LENGTH>(x, out, scratch),
        }
    }
}

/// Extracts bit `level` of every signed coordinate as `0` or `1` without
/// overflow at `i64::MIN`.
fn extract_bit_plane(points: &[i64], level: usize, out: &mut [u32]) {
    for (slot, &coord) in out.iter_mut().zip(points) {
        let unsigned = u64::from_le_bytes(coord.to_le_bytes());
        *slot = u32::from(((unsigned >> level) & 1) != 0);
    }
}

/// Exact binary64 value `2^(-shift)` for `0 <= shift <= MAX_LEVELS`.
fn inv_pow2(shift: usize) -> f64 {
    let exp_bits = 1023u64 - u64::try_from(shift).unwrap_or(0);
    f64::from_bits(exp_bits << 52)
}
