//! Construction B: the `[n, k]` even-weight binary code lifted to the lattice
//! `Λ_B = { x ∈ Z^n : x mod 2 ∈ C, Σ x_t ≡ 0 (mod 4) }`.
//!
//! The generator half comes from [`lattica::construct::construction_b_basis`];
//! the maximum-likelihood decode path evaluates all `2^k` codewords in Gray
//! order with exact per-codeword mod-4 Wagner projection whenever `C` is ML
//! and within the exhaustive work budget, falling back to a two-stage
//! [`ConstructionA`] + mod-4 Wagner projection otherwise.

// Dimensions and validated coordinate values within `COORD_LIMIT` (`2^52`)
// convert to `f64` cleanly in `rate()` and `mod4_coord_table()`.
#![allow(clippy::as_conversions, clippy::cast_precision_loss)]

use core::num::NonZeroU32;

use gfm::bits::BitMatrix;
use lattica::basis::{Basis, Gram};
use lattica::construct::construction_b_basis;
use lattica::error::{LatticeError, Op, RangeError};
use lattica::int::{IntMatrix, MAX_DIM};
use lattica::zq::Zq;
use lattica_engine::{
    CodeMembership, ConstructionA, DecodeError, Quantizer, Scratch, round_nearest,
};

use crate::account::{Gains, gains_from_log2_covolume, lll_reduced_min_norm_sq};
use crate::construction::validate_quantizer_io;
use crate::family::{BinaryCode, check_exhaustive_budget};
use crate::{CodecError, ConfigError};

/// Maximum ambient length supported by [`LatticeB`], forced by the stacked HNF
/// row bound `k + 2n - 1 <= MAX_DIM` (`1024`).
const STACK_MAX_DIM: usize = MAX_DIM / 2;

/// Congruence modulus `4` for Construction B.
const MOD_4: NonZeroU32 = NonZeroU32::new(4).unwrap();

/// The Construction B lattice of an even-weight binary linear code.
///
/// Unscaled (`Λ_B ⊆ Z^n`), with covolume `2^(n - k + 1)` and minimum squared
/// norm `16` when `n == 1` or `min(8, d)` for `n >= 2`. Dividing by `√2` yields
/// the classical integral normalization (e.g., `BW_16` from `RM(1, 4)` and the
/// half-Leech lattice `H_24` from the extended Golay code).
#[derive(Debug, Clone)]
pub struct LatticeB {
    stage_a: ConstructionA<BinaryCode>,
    zq4: Zq,
    basis: Basis<i64>,
    gram: Gram<i64>,
    is_ml: bool,
}

impl LatticeB {
    /// Lifts an even-weight binary code to its Construction B lattice.
    ///
    /// # Errors
    ///
    /// - [`ConfigError::RequiresEvenWeight`] when `code` contains an odd-weight
    ///   codeword.
    /// - [`ConfigError::ParameterTooLarge`] when `k + 2n - 1` exceeds
    ///   [`lattica::int::MAX_DIM`] (`1024`).
    /// - [`ConfigError::Lattice`] when the underlying lattice layers reject the
    ///   basis or Gram construction.
    pub fn new(code: BinaryCode) -> Result<Self, ConfigError> {
        if !code.is_even_weight() {
            return Err(ConfigError::RequiresEvenWeight);
        }
        let stacked_rows = code
            .dimension()
            .saturating_add(2 * code.length())
            .saturating_sub(1);
        if stacked_rows > MAX_DIM {
            return Err(ConfigError::ParameterTooLarge {
                value: stacked_rows,
                max: MAX_DIM,
            });
        }

        let basis = Self::compute_basis(&code)?;
        let gram = basis
            .gram()
            .map_err(|err| ConfigError::Lattice(LatticeError::from(err)))?;
        let is_ml = code.dimension() == 0
            || (code.is_maximum_likelihood()
                && check_exhaustive_budget(code.length(), code.dimension()).is_ok());
        let stage_a = ConstructionA::new(code).map_err(ConfigError::Lattice)?;
        let zq4 = Zq::new(MOD_4).map_err(ConfigError::Lattice)?;

        Ok(Self {
            stage_a,
            zq4,
            basis,
            gram,
            is_ml,
        })
    }

    /// The even-weight binary code this lattice was built from.
    #[must_use]
    pub const fn code(&self) -> &BinaryCode {
        self.stage_a.code()
    }

    /// The quantizer view of this lattice (`&Self`).
    #[must_use]
    pub const fn quantizer(&self) -> &Self {
        self
    }

    /// Whether [`Quantizer::nearest`] provably minimizes Euclidean distance
    /// across all points of this lattice.
    #[must_use]
    pub const fn is_maximum_likelihood(&self) -> bool {
        self.is_ml
    }

    /// Whether every codeword of the underlying code has Hamming weight
    /// divisible by `4`.
    #[must_use]
    pub fn is_doubly_even(&self) -> bool {
        self.code().is_doubly_even()
    }

    /// The exact ambient integer basis computed by `lattica`.
    #[must_use]
    pub const fn basis(&self) -> &Basis<i64> {
        &self.basis
    }

    /// The lattice's Gram matrix, computed from [`Self::basis`].
    #[must_use]
    pub const fn gram(&self) -> &Gram<i64> {
        &self.gram
    }

    /// The ambient dimension `n`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.code().length()
    }

    /// The congruence modulus `4` (`4·Z^n ⊆ Λ_B`).
    #[must_use]
    pub const fn exponent(&self) -> i64 {
        4
    }

    /// Number of information bits per `4·Z^n` fundamental block, `k + n - 1`.
    #[must_use]
    pub const fn info_bits(&self) -> usize {
        self.code().dimension() + (self.dim() - 1)
    }

    /// The code rate in bits per dimension, `(k + n - 1) / n`.
    #[must_use]
    pub fn rate(&self) -> f64 {
        self.info_bits() as f64 / self.dim() as f64
    }

    /// The exact covolume `2^(n - k + 1)`.
    ///
    /// # Errors
    ///
    /// [`ConfigError::Lattice`] with [`RangeError::Overflow`] when
    /// `n - k + 1 >= 128`.
    pub fn covolume(&self) -> Result<u128, ConfigError> {
        let exp = self.dim() - self.code().dimension() + 1;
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

    /// The exact minimum squared norm: `16` when `n == 1`, or `min(8, d_min(C))`
    /// for `n >= 2`.
    ///
    /// # Errors
    ///
    /// [`ConfigError::CodebookTooLarge`] or [`ConfigError::WorkBudgetTooLarge`]
    /// if the underlying code's minimum distance requires enumeration beyond
    /// the exhaustive ceilings.
    pub fn exact_minimum_norm_sq(&self) -> Result<i64, ConfigError> {
        if self.dim() == 1 {
            return Ok(16);
        }
        match self.code().minimum_distance()? {
            None => Ok(8),
            Some(d) => Ok(8i64.min(i64::try_from(d).unwrap_or(8))),
        }
    }

    /// Nominal coding gain accounting derived from [`Self::exact_minimum_norm_sq`]
    /// and the exact binary log-covolume `n - k + 1`.
    ///
    /// # Errors
    ///
    /// As [`Self::exact_minimum_norm_sq`].
    ///
    /// # Panics
    ///
    /// Never: every valid [`LatticeB`] satisfies `dim() >= 1` and
    /// `exact_minimum_norm_sq() >= 2`.
    pub fn gains(&self) -> Result<Gains, ConfigError> {
        let n = self.dim();
        let k = self.code().dimension();
        let d = self.exact_minimum_norm_sq()?;
        Ok(
            gains_from_log2_covolume(n, u128::try_from(d).unwrap_or(0), n - k + 1)
                .expect("n >= 1 and d > 0"),
        )
    }

    /// The minimum squared norm computed from `lattica`'s exact census after
    /// LLL reduction of [`Self::gram`].
    ///
    /// # Errors
    ///
    /// [`CodecError::Enumeration`] if the census exhausts its node budget or
    /// overflows.
    pub fn minimum_norm_sq(&self) -> Result<i64, CodecError> {
        Ok(lll_reduced_min_norm_sq(&self.gram)?.unwrap_or(0))
    }

    /// Returns whether integer vector `x` belongs to `Λ_B`.
    ///
    /// # Errors
    ///
    /// [`LatticeError::Range`] with [`RangeError::Shape`] if `x.len() != self.dim()`.
    pub fn contains(&self, x: &[i64]) -> Result<bool, LatticeError> {
        let n = self.dim();
        if x.len() != n {
            return Err(RangeError::Shape {
                expected: n,
                found: x.len(),
            }
            .into());
        }
        debug_assert!(n <= STACK_MAX_DIM);
        match n {
            0..=32 => Ok(self.contains_with::<32>(x)),
            33..=64 => Ok(self.contains_with::<64>(x)),
            65..=256 => Ok(self.contains_with::<256>(x)),
            _ => Ok(self.contains_with::<STACK_MAX_DIM>(x)),
        }
    }

    fn contains_with<const N: usize>(&self, x: &[i64]) -> bool {
        let n = self.dim();
        let mut sum_mod4 = 0u64;
        let mut bits = [0u32; N];
        for (&coord, bit_slot) in x.iter().zip(&mut bits[..n]) {
            // Bitmasking two's complement is exact for all `i64`, including `i64::MIN`.
            let r_t = (coord & 3).unsigned_abs();
            sum_mod4 = (sum_mod4 + r_t) & 3;
            *bit_slot = u32::from((r_t & 1) != 0);
        }
        sum_mod4 == 0 && self.code().contains(&bits[..n])
    }

    /// Encodes `(code_msg, parity_bits)` into its canonical coset representative
    /// in `Λ_B ∩ {0, 1, 2, 3}^n`.
    ///
    /// Validates every input length and stray high bit before touching `out`.
    ///
    /// # Errors
    ///
    /// - [`CodecError::LengthMismatch`] if `out.len() != dim()`,
    ///   `parity_bits.len() != (dim() - 1).div_ceil(64)`, or `code_msg.len()`
    ///   disagrees with `code().dimension().div_ceil(64)`.
    /// - [`CodecError::MessageBits`] if `parity_bits` carries a set bit at or
    ///   above `dim() - 1`, or `code_msg` carries a set bit at or above
    ///   `code().dimension()`.
    pub fn encode_coset_into(
        &self,
        code_msg: &[u64],
        parity_bits: &[u64],
        out: &mut [i64],
    ) -> Result<(), CodecError> {
        let n = self.dim();
        debug_assert!((1..=STACK_MAX_DIM).contains(&n));
        if out.len() != n {
            return Err(CodecError::LengthMismatch {
                expected: n,
                got: out.len(),
            });
        }
        let parity_dim = n - 1;
        let parity_words = parity_dim.div_ceil(64);
        if parity_bits.len() != parity_words {
            return Err(CodecError::LengthMismatch {
                expected: parity_words,
                got: parity_bits.len(),
            });
        }
        validate_bit_words(parity_bits, parity_dim)?;

        match n {
            0..=32 => self.encode_coset_with::<32>(code_msg, parity_bits, out),
            33..=64 => self.encode_coset_with::<64>(code_msg, parity_bits, out),
            65..=256 => self.encode_coset_with::<256>(code_msg, parity_bits, out),
            _ => self.encode_coset_with::<STACK_MAX_DIM>(code_msg, parity_bits, out),
        }
    }

    fn encode_coset_with<const N: usize>(
        &self,
        code_msg: &[u64],
        parity_bits: &[u64],
        out: &mut [i64],
    ) -> Result<(), CodecError> {
        let n = self.dim();
        let mut c = [0u32; N];
        self.code().encode_into(code_msg, &mut c[..n])?;

        let weight: u32 = c[..n].iter().sum();
        let w_half_parity = i64::from((weight / 2) & 1);
        let mut p_acc = 0i64;
        for (t, (&cw_bit, slot)) in c[..(n - 1)].iter().zip(&mut out[..(n - 1)]).enumerate() {
            let par_bit = i64::from(((parity_bits[t / 64] >> (t % 64)) & 1) != 0);
            p_acc ^= par_bit;
            *slot = i64::from(cw_bit) + 2 * par_bit;
        }
        out[n - 1] = i64::from(c[n - 1]) + 2 * (w_half_parity ^ p_acc);
        Ok(())
    }

    /// Extracts `(code_msg, parity_bits)` from any lattice point `point ∈ Λ_B`.
    ///
    /// Validates all lengths and full lattice membership into staging buffers
    /// before clearing or modifying `code_msg_out` and `parity_bits_out`.
    ///
    /// # Errors
    ///
    /// - [`CodecError::LengthMismatch`] when `point`, `code_msg_out`, or
    ///   `parity_bits_out` has the wrong slice length.
    /// - [`CodecError::NotInLattice`] when `point` fails the mod-4 sum
    ///   congruence or its mod-2 projection is not a codeword of `code()`.
    pub fn extract_coset_into(
        &self,
        point: &[i64],
        code_msg_out: &mut [u64],
        parity_bits_out: &mut [u64],
    ) -> Result<(), CodecError> {
        let n = self.dim();
        let k = self.code().dimension();
        let code_words = k.div_ceil(64);
        let parity_words = (n - 1).div_ceil(64);
        debug_assert!((1..=STACK_MAX_DIM).contains(&n));
        debug_assert!(code_words <= 1);

        if point.len() != n {
            return Err(CodecError::LengthMismatch {
                expected: n,
                got: point.len(),
            });
        }
        if code_msg_out.len() != code_words {
            return Err(CodecError::LengthMismatch {
                expected: code_words,
                got: code_msg_out.len(),
            });
        }
        if parity_bits_out.len() != parity_words {
            return Err(CodecError::LengthMismatch {
                expected: parity_words,
                got: parity_bits_out.len(),
            });
        }

        match n {
            0..=32 => self.extract_coset_with::<32>(point, code_msg_out, parity_bits_out),
            33..=64 => self.extract_coset_with::<64>(point, code_msg_out, parity_bits_out),
            65..=256 => self.extract_coset_with::<256>(point, code_msg_out, parity_bits_out),
            _ => self.extract_coset_with::<STACK_MAX_DIM>(point, code_msg_out, parity_bits_out),
        }
    }

    fn extract_coset_with<const N: usize>(
        &self,
        point: &[i64],
        code_msg_out: &mut [u64],
        parity_bits_out: &mut [u64],
    ) -> Result<(), CodecError> {
        let n = self.dim();
        let code_words = code_msg_out.len();
        let mut sum_mod4 = 0u64;
        let mut bits = [0u32; N];
        for (&coord, bit_slot) in point.iter().zip(&mut bits[..n]) {
            let r_t = (coord & 3).unsigned_abs();
            sum_mod4 = (sum_mod4 + r_t) & 3;
            *bit_slot = u32::from((r_t & 1) != 0);
        }
        if sum_mod4 != 0 {
            return Err(CodecError::NotInLattice);
        }

        let mut staged = [0u64; 1];
        self.code()
            .decode_message_into(&bits[..n], &mut staged[..code_words])
            .map_err(|err| match err {
                CodecError::NotACodeword => CodecError::NotInLattice,
                other => other,
            })?;

        code_msg_out.copy_from_slice(&staged[..code_words]);
        parity_bits_out.fill(0);
        for (t, &coord) in point[..(n - 1)].iter().enumerate() {
            let r_t = (coord & 3).unsigned_abs();
            if (r_t >> 1) & 1 == 1 {
                parity_bits_out[t / 64] |= 1u64 << (t % 64);
            }
        }
        Ok(())
    }

    /// Builds the `k × n` binary generator matrix over `i64` and invokes
    /// `lattica::construct::construction_b_basis`.
    fn compute_basis(code: &BinaryCode) -> Result<Basis<i64>, ConfigError> {
        let (k, n) = (code.dimension(), code.length());
        let mut data = Vec::with_capacity(k * n);
        for row in 0..k {
            for column in 0..n {
                data.push(i64::from(u8::from(code.generator().get(row, column))));
            }
        }
        let generator =
            IntMatrix::from_rows(k, n, &data).map_err(|err| ConfigError::Lattice(err.into()))?;
        construction_b_basis(&generator).map_err(ConfigError::Lattice)
    }

    /// Exact maximum-likelihood nearest-point decode via Gray codeword sweep
    /// and fused single-pass mod-4 Wagner projection.
    fn nearest_ml(&self, x: &[f64], out: &mut [i64]) -> Result<(), DecodeError> {
        let n = self.dim();
        debug_assert!(n <= STACK_MAX_DIM);
        match n {
            0..=32 => self.nearest_ml_with::<32>(x, out),
            33..=64 => self.nearest_ml_with::<64>(x, out),
            65..=256 => self.nearest_ml_with::<256>(x, out),
            _ => self.nearest_ml_with::<STACK_MAX_DIM>(x, out),
        }
    }

    fn nearest_ml_with<const N: usize>(
        &self,
        x: &[f64],
        out: &mut [i64],
    ) -> Result<(), DecodeError> {
        let n = self.dim();
        let k = self.code().dimension();

        let mut min_w = [[0.0_f64; 2]; N];
        let mut delta = [[0.0_f64; 2]; N];
        let mut best_p = [[0u8; 2]; N];
        let mut best_cand = [[0i64; 2]; N];
        for ((((&xi, mw_slot), bp_slot), dl_slot), cand_slot) in x
            .iter()
            .zip(&mut min_w[..n])
            .zip(&mut best_p[..n])
            .zip(&mut delta[..n])
            .zip(&mut best_cand[..n])
        {
            let (x_cand, w) = mod4_coord_table(xi, self.zq4)?;
            let p0 = u8::from(w[2] < w[0]);
            let p1 = u8::from(w[3] < w[1]);
            let i0 = 2 * usize::from(p0);
            let i1 = 1 + 2 * usize::from(p1);
            *bp_slot = [p0, p1];
            *mw_slot = [w[i0], w[i1]];
            *dl_slot = [(w[2] - w[0]).abs(), (w[3] - w[1]).abs()];
            *cand_slot = [x_cand[i0], x_cand[i1]];
        }

        let mut cw = [0u8; N];
        let mut best_cost =
            eval_codeword_cost_fused(&cw[..n], &min_w[..n], &best_p[..n], &delta[..n]);
        let mut best_message = 0u64;

        let generator = self.code().generator();
        let codewords = 1u64 << k;
        for step in 1..codewords {
            let row = usize::try_from(step.trailing_zeros()).expect("k <= 20 fits usize");
            xor_row_u8(generator, row, &mut cw[..n]);
            let message = step ^ (step >> 1);
            let cost = eval_codeword_cost_fused(&cw[..n], &min_w[..n], &best_p[..n], &delta[..n]);
            let wins = match cost.total_cmp(&best_cost) {
                core::cmp::Ordering::Less => true,
                core::cmp::Ordering::Equal => message < best_message,
                core::cmp::Ordering::Greater => false,
            };
            if wins {
                best_cost = cost;
                best_message = message;
            }
        }

        cw[..n].fill(0);
        for row in 0..k {
            if (best_message >> row) & 1 == 1 {
                xor_row_u8(generator, row, &mut cw[..n]);
            }
        }
        let flip_idx = resolve_flip(
            &cw[..n],
            |i, b| best_p[i][usize::from(b)],
            |i, b| delta[i][usize::from(b)],
        );
        for ((&b, cand), slot) in cw[..n].iter().zip(&best_cand[..n]).zip(out.iter_mut()) {
            *slot = cand[usize::from(b)];
        }
        if let Some(fi) = flip_idx {
            let (x_cand, _) = mod4_coord_table(x[fi], self.zq4)?;
            let b = cw[fi];
            let p_flipped = best_p[fi][usize::from(b)] ^ 1;
            out[fi] = x_cand[usize::from(b) + 2 * usize::from(p_flipped)];
        }
        Ok(())
    }

    /// Bounded-distance two-stage decode: Stage 1 Construction A decision,
    /// Stage 2 exact mod-4 Wagner projection onto the chosen codeword.
    fn nearest_two_stage(
        &self,
        x: &[f64],
        out: &mut [i64],
        scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        let n = self.dim();
        debug_assert!(n <= STACK_MAX_DIM);
        match n {
            0..=32 => self.nearest_two_stage_with::<32>(x, out, scratch),
            33..=64 => self.nearest_two_stage_with::<64>(x, out, scratch),
            _ => self.nearest_two_stage_with::<256>(x, out, scratch),
        }
    }

    fn nearest_two_stage_with<const N: usize>(
        &self,
        x: &[f64],
        out: &mut [i64],
        scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        let n = self.dim();
        let mut a_pt = [0i64; N];
        self.stage_a.nearest(x, &mut a_pt[..n], scratch)?;

        let mut cw = [0u8; N];
        let mut best_p = [0u8; N];
        let mut delta = [0.0_f64; N];
        for (((&xi, &ai), cw_slot), (bp_slot, delta_slot)) in x
            .iter()
            .zip(&a_pt[..n])
            .zip(&mut cw[..n])
            .zip(best_p[..n].iter_mut().zip(&mut delta[..n]))
        {
            let b = u8::from((ai & 1) != 0);
            *cw_slot = b;
            let (_, w) = mod4_coord_table(xi, self.zq4)?;
            let b_idx = usize::from(b);
            *bp_slot = u8::from(w[b_idx + 2] < w[b_idx]);
            *delta_slot = (w[b_idx + 2] - w[b_idx]).abs();
        }

        let flip_idx = resolve_flip(&cw[..n], |i, _| best_p[i], |i, _| delta[i]);
        write_projected_point(x, &cw[..n], flip_idx, self.zq4, |i, _| best_p[i], out)
    }
}

impl Quantizer for LatticeB {
    fn dim(&self) -> usize {
        self.dim()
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
        validate_quantizer_io(x, out, self.dim())?;
        if self.is_ml {
            self.nearest_ml(x, out)
        } else {
            self.nearest_two_stage(x, out, scratch)
        }
    }
}

/// Validates that no stray bits at or above `dim` are set in `words`.
fn validate_bit_words(words: &[u64], dim: usize) -> Result<(), CodecError> {
    for (word_index, &word) in words.iter().enumerate() {
        let base = word_index * 64;
        let top = (dim - base).min(64);
        if top < 64 {
            let stray = word >> top;
            if stray != 0 {
                let bit =
                    base + top + usize::try_from(stray.trailing_zeros()).expect("u32 fits usize");
                return Err(CodecError::MessageBits {
                    bit,
                    dimension: dim,
                });
            }
        }
    }
    Ok(())
}

/// Computes the nearest integer candidate `x_cand[r]` (`≡ r mod 4`) and squared
/// Euclidean distance `w[r]` for each residue `r ∈ {0, 1, 2, 3}` at coordinate
/// `x_i`.
fn mod4_coord_table(x_i: f64, zq4: Zq) -> Result<([i64; 4], [f64; 4]), DecodeError> {
    const RESIDUES: [u32; 4] = [0, 1, 2, 3];
    let mut lifts = [0i32; 4];
    let mut shifted = [0.0_f64; 4];
    for (idx, &r) in RESIDUES.iter().enumerate() {
        let lift = zq4.lift(r);
        lifts[idx] = lift;
        shifted[idx] = (x_i - f64::from(lift)) * 0.25;
    }
    let mut steps = [0i64; 4];
    round_nearest(&shifted, &mut steps)?;

    let mut x_cand = [0i64; 4];
    let mut w = [0.0_f64; 4];
    for (((&lift, &step), cand_slot), w_slot) in
        lifts.iter().zip(&steps).zip(&mut x_cand).zip(&mut w)
    {
        let cand = i64::from(lift) + (step << 2);
        *cand_slot = cand;
        // `|cand| <= 2^52 + 6 < 2^53`, so conversion to `f64` is exact.
        let d = x_i - (cand as f64);
        *w_slot = d * d;
    }
    Ok((x_cand, w))
}

/// Determines the single flip coordinate (if any) required to satisfy
/// `⊕_i p_i == (hw(cw) / 2) mod 2` with ties broken toward the lowest index.
fn resolve_flip(
    cw: &[u8],
    mut best_p_at: impl FnMut(usize, u8) -> u8,
    mut delta_at: impl FnMut(usize, u8) -> f64,
) -> Option<usize> {
    let mut hw = 0usize;
    let mut par = 0u8;
    let mut flip_idx = 0usize;
    let mut best_delta = f64::INFINITY;
    for (i, &b) in cw.iter().enumerate() {
        hw += usize::from(b);
        par ^= best_p_at(i, b);
        let d = delta_at(i, b);
        if d < best_delta {
            best_delta = d;
            flip_idx = i;
        }
    }
    let req = u8::try_from((hw / 2) & 1).expect("masked to 0..=1");
    if par == req { None } else { Some(flip_idx) }
}

/// Computes codeword squared Euclidean cost and mod-4 parity flip penalty in
/// a single pass over coordinates.
#[inline]
fn eval_codeword_cost_fused(
    cw: &[u8],
    min_w: &[[f64; 2]],
    best_p: &[[u8; 2]],
    delta: &[[f64; 2]],
) -> f64 {
    let mut hw = 0usize;
    let mut par = 0u8;
    let mut best_delta = f64::INFINITY;
    let mut total = 0.0_f64;
    for ((&b, mw), (bp, dl)) in cw.iter().zip(min_w).zip(best_p.iter().zip(delta)) {
        let bi = usize::from(b);
        hw += bi;
        par ^= bp[bi];
        let d = dl[bi];
        if d < best_delta {
            best_delta = d;
        }
        total += mw[bi];
    }
    let req = u8::from(((hw / 2) & 1) != 0);
    if par == req {
        total
    } else {
        total + best_delta
    }
}

/// Writes the nearest lattice point for a selected codeword `cw` and optional
/// parity flip coordinate `flip_idx`.
fn write_projected_point(
    x: &[f64],
    cw: &[u8],
    flip_idx: Option<usize>,
    zq4: Zq,
    mut best_p_at: impl FnMut(usize, u8) -> u8,
    out: &mut [i64],
) -> Result<(), DecodeError> {
    for (i, ((&xi, &b), slot)) in x.iter().zip(cw).zip(out.iter_mut()).enumerate() {
        let (x_cand, _) = mod4_coord_table(xi, zq4)?;
        let mut p_i = best_p_at(i, b);
        if flip_idx == Some(i) {
            p_i ^= 1;
        }
        *slot = x_cand[usize::from(b) + 2 * usize::from(p_i)];
    }
    Ok(())
}

/// XORs one generator row's set bits into a `0/1` byte-per-coordinate buffer.
fn xor_row_u8(generator: &BitMatrix, row: usize, cw: &mut [u8]) {
    for (byte_index, &byte) in generator.row(row).iter().enumerate() {
        let mut bits = byte;
        while bits != 0 {
            let bit = usize::try_from(bits.trailing_zeros()).expect("u32 fits usize");
            cw[byte_index * 8 + bit] ^= 1;
            bits &= bits - 1;
        }
    }
}
