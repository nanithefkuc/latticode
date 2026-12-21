//! Construction D: nested-chain binary lattice lifts
//! `Λ_D = 2^a·Z^n + span_Z { 2^j·b_i : k_{j-1} <= i < k_j }`.
//!
//! Given a nested chain of binary linear codes `C_0 ⊆ C_1 ⊆ … ⊆ C_{a-1}` of
//! equal block length `n`, [`LatticeD`] constructs a canonical nested binary
//! generator basis (`k_{a-1} × n`), derives the exact integral HNF lattice
//! basis and Gram matrix from [`lattica::construct::construction_d_basis`],
//! precomputes per-level basis solvers relative to that nested basis, and
//! implements [`lattica_engine::Quantizer`] via sequential multistage decoding.

use core::num::NonZeroU32;

use gfm::bits::{BitMatrix, Ple, PleScratch};
use lattica::Zq;
use lattica::basis::{Basis, Gram};
use lattica::construct::construction_d_basis;
use lattica::error::{LatticeError, Op, RangeError};
use lattica::int::{IntMatrix, MAX_DIM};
use lattica_engine::{
    CodeMembership, ConstructionA, DecodeError, Quantizer, Scratch, round_nearest,
};

use crate::account::{Gains, gains_from_log2_covolume, lll_reduced_min_norm_sq};
use crate::family::{BINARY_MAX_LENGTH, BinaryCode, build_message_decoder, solve_message_word};
use crate::{CodecError, ConfigError};

/// A Construction D lattice built from a nested chain of binary linear codes
/// `C_0 ⊆ C_1 ⊆ … ⊆ C_{a-1}`.
///
/// The lattice is always closed under integer addition (`Λ_D ⊆ Z^n`) with exact
/// basis, Gram matrix, and covolume `2^(a·n − Σ_j k_j)`. When the chain is
/// additionally Schur-closed (`C_j * C_j ⊆ C_{j+1}`), `Λ_D` coincides with
/// [`ConstellationC`](super::ConstellationC) and its exact minimum squared norm
/// equals the Barnes–Sloane bound.
#[derive(Debug, Clone)]
pub struct LatticeD {
    codes: Vec<BinaryCode>,
    nested_basis: BitMatrix,
    pivots: Vec<Vec<usize>>,
    invs: Vec<BitMatrix>,
    zq_2a: Zq,
    basis: Basis<i64>,
    gram: Gram<i64>,
    dim: usize,
    is_schur_closed: bool,
}

impl LatticeD {
    /// Builds a Construction D lattice from a nested chain `codes`
    /// (`C_0 ⊆ C_1 ⊆ … ⊆ C_{a-1}`).
    ///
    /// # Errors
    ///
    /// - [`ConfigError::Degenerate`] when `codes` is empty.
    /// - [`ConfigError::ParameterTooLarge`] when `codes.len() > MAX_LEVELS` or
    ///   `codes[a - 1].dimension() + n > lattica::int::MAX_DIM`.
    /// - [`ConfigError::DimensionMismatch`] when any code differs from
    ///   `codes[0].length()`.
    /// - [`ConfigError::NotNested`] when `C_j ⊈ C_{j+1}` at level `j`.
    /// - [`ConfigError::Capacity`] or [`ConfigError::Lattice`] if matrix
    ///   construction or Hermite reduction fails.
    pub fn new(codes: Vec<BinaryCode>) -> Result<Self, ConfigError> {
        if codes.is_empty() {
            return Err(ConfigError::Degenerate);
        }
        let a = codes.len();
        if a > super::MAX_LEVELS {
            return Err(ConfigError::ParameterTooLarge {
                value: a,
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
        verify_nested_chain(&codes, dim)?;

        let k_top = codes[a - 1].dimension();
        let stacked_rows = k_top.saturating_add(dim);
        if stacked_rows > MAX_DIM {
            return Err(ConfigError::ParameterTooLarge {
                value: stacked_rows,
                max: MAX_DIM,
            });
        }

        let nested_basis = build_nested_basis(&codes, dim, k_top)?;
        let levels = build_incremental_levels(&codes, &nested_basis, dim)?;
        let basis = construction_d_basis(2i64, &levels)?;
        let gram = basis
            .gram()
            .map_err(|err| ConfigError::Lattice(LatticeError::from(err)))?;
        let (pivots, invs) = build_level_decoders(&codes, &nested_basis, dim)?;
        let is_schur_closed = super::is_schur_closed_chain(&codes);
        let modulus = NonZeroU32::MIN.saturating_add((1u32 << a) - 1);
        let zq_2a = Zq::new(modulus)?;

        Ok(Self {
            codes,
            nested_basis,
            pivots,
            invs,
            zq_2a,
            basis,
            gram,
            dim,
            is_schur_closed,
        })
    }

    /// Number of binary coding levels `a`.
    #[must_use]
    pub const fn levels(&self) -> usize {
        self.codes.len()
    }

    /// The nested level codes `[C_0, ..., C_{a-1}]`.
    #[must_use]
    pub fn codes(&self) -> &[BinaryCode] {
        &self.codes
    }

    /// The canonical `k_{a-1} × n` nested binary basis whose prefix `0..k_j`
    /// spans `C_j` for every level `j`.
    #[must_use]
    pub const fn nested_basis(&self) -> &BitMatrix {
        &self.nested_basis
    }

    /// Whether adjacent codes satisfy the Schur-closure condition
    /// `C_j * C_j ⊆ C_{j+1}` for all `j`.
    #[must_use]
    pub const fn is_schur_closed(&self) -> bool {
        self.is_schur_closed
    }

    /// Whether the multistage quantizer provably minimizes Euclidean distance.
    ///
    /// Exact only when `levels() == 1` with a maximum-likelihood level code,
    /// or when `C_{a-1}` has dimension zero (`2^a·Z^n`).
    #[must_use]
    pub fn is_maximum_likelihood(&self) -> bool {
        let a = self.codes.len();
        (a == 1 && self.codes[0].is_maximum_likelihood()) || self.codes[a - 1].dimension() == 0
    }

    /// The multi-stage quantizer view of this lattice (`Self`).
    #[must_use]
    pub const fn quantizer(&self) -> &Self {
        self
    }

    /// The exact ambient integer basis computed by `lattica`.
    #[must_use]
    pub const fn basis(&self) -> &Basis<i64> {
        &self.basis
    }

    /// The lattice's Gram matrix, computed from [`LatticeD::basis`].
    #[must_use]
    pub const fn gram(&self) -> &Gram<i64> {
        &self.gram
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

    /// Exact lattice covolume `2^(a·n − Σ_j k_j)`.
    ///
    /// # Errors
    ///
    /// [`ConfigError::Lattice`] with overflow at `128` bits when
    /// `a·n − Σ_j k_j >= 128`.
    pub fn covolume(&self) -> Result<u128, ConfigError> {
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

    /// Barnes–Sloane lower bound `min(4^a, min_{j: k_j > 0} 4^j·d_H(C_j))` on the
    /// minimum squared Euclidean norm of `Λ_D`.
    ///
    /// # Errors
    ///
    /// Propagates any [`ConfigError`] from computing a component code's minimum
    /// Hamming distance.
    pub fn distance_sq_lower_bound(&self) -> Result<i64, ConfigError> {
        super::barnes_sloane_distance_sq(&self.codes)
    }

    /// Exact minimum squared norm when the chain is Schur-closed, or `Ok(None)`
    /// when the Barnes–Sloane expression is only a lower bound.
    ///
    /// # Errors
    ///
    /// Propagates [`ConfigError`] from [`LatticeD::distance_sq_lower_bound`]
    /// when Schur-closed.
    pub fn exact_minimum_norm_sq(&self) -> Result<Option<i64>, ConfigError> {
        if self.is_schur_closed {
            Ok(Some(self.distance_sq_lower_bound()?))
        } else {
            Ok(None)
        }
    }

    /// Nominal coding gain when [`LatticeD::is_schur_closed`] holds, or
    /// `Ok(None)` otherwise.
    ///
    /// # Errors
    ///
    /// Propagates [`ConfigError`] from [`LatticeD::lower_bound_gains`] when
    /// Schur-closed.
    pub fn gains(&self) -> Result<Option<Gains>, ConfigError> {
        if !self.is_schur_closed {
            return Ok(None);
        }
        Ok(Some(self.lower_bound_gains()?))
    }

    /// Lower-bound nominal coding gain computed from
    /// [`LatticeD::distance_sq_lower_bound`] and the exact log2-covolume.
    ///
    /// # Errors
    ///
    /// Propagates [`ConfigError`] from [`LatticeD::distance_sq_lower_bound`]
    /// or returns [`ConfigError::Degenerate`] if the geometry is trivial.
    pub fn lower_bound_gains(&self) -> Result<Gains, ConfigError> {
        let min_dist_sq = self.distance_sq_lower_bound()?;
        let d_u128 = u128::try_from(min_dist_sq).unwrap_or(0);
        let log2_v = self.codes.len() * self.dim - self.info_bits();
        gains_from_log2_covolume(self.dim, d_u128, log2_v).ok_or(ConfigError::Degenerate)
    }

    /// Exact minimum squared norm from `lattica`'s LLL-reduced shortest-vector
    /// census on [`LatticeD::gram`].
    ///
    /// # Errors
    ///
    /// [`CodecError::Enumeration`] if the census exhausts its node budget or
    /// overflows, and [`CodecError::Lattice`] on `i128` fallback overflow.
    pub fn minimum_norm_sq(&self) -> Result<i64, CodecError> {
        Ok(lll_reduced_min_norm_sq(&self.gram)?.unwrap_or(0))
    }

    /// Tests whether an integer vector `x` belongs to `Λ_D`, peeling cosets
    /// strictly relative to [`LatticeD::nested_basis`].
    ///
    /// # Errors
    ///
    /// [`LatticeError::Range`] with [`RangeError::Shape`] when `x.len() != dim()`.
    pub fn contains(&self, x: &[i64]) -> Result<bool, LatticeError> {
        if x.len() != self.dim {
            return Err(RangeError::Shape {
                expected: self.dim,
                found: x.len(),
            }
            .into());
        }
        let mut staged = [0u64; super::MAX_LEVELS];
        Ok(self.peel_cosets(x, &mut staged))
    }

    /// Encodes `a` level messages (indexed relative to
    /// [`LatticeD::nested_basis`] rows `0..k_j`) into a canonical non-negative
    /// coset representative `out[t] ∈ [0, 2^a)` of `Λ_D / 2^a·Z^n`.
    ///
    /// Transactional: validates all slice lengths, word counts, and unused high
    /// message bits before mutating `out`.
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
        for (&msg, code) in level_messages.iter().zip(&self.codes) {
            let k_j = code.dimension();
            let words_needed = k_j.div_ceil(64);
            if msg.len() != words_needed {
                return Err(CodecError::LengthMismatch {
                    expected: words_needed,
                    got: msg.len(),
                });
            }
            if k_j > 0 {
                let stray = msg[0] >> k_j;
                if stray != 0 {
                    let bit = k_j + usize::try_from(stray.trailing_zeros()).unwrap_or(0);
                    return Err(CodecError::MessageBits {
                        bit,
                        dimension: k_j,
                    });
                }
            }
        }

        match n {
            0..=32 => self.encode_coset_with::<32>(level_messages, out),
            33..=64 => self.encode_coset_with::<64>(level_messages, out),
            65..=256 => self.encode_coset_with::<256>(level_messages, out),
            _ => self.encode_coset_with::<BINARY_MAX_LENGTH>(level_messages, out),
        }
        Ok(())
    }

    fn encode_coset_with<const N: usize>(&self, level_messages: &[&[u64]], out: &mut [i64]) {
        let a = self.codes.len();
        let n = self.dim;
        let mask = (1u32 << a) - 1;
        let mut acc = [0u32; N];
        for (j, msg) in level_messages.iter().enumerate() {
            let u_word = msg.first().copied().unwrap_or(0);
            self.accumulate_nested_level(j, u_word, &mut acc[..n], mask);
        }
        for (dst, &val) in out.iter_mut().zip(&acc[..n]) {
            *dst = i64::from(val);
        }
    }

    /// Extracts the `a` nested-basis level messages of `point ∈ Λ_D` modulo
    /// `2^a·Z^n`.
    ///
    /// Transactional: validates `point` and every destination slice before
    /// peeling, and commits to `level_messages_out` only after all `a` levels
    /// pass.
    ///
    /// # Errors
    ///
    /// - [`CodecError::LengthMismatch`] when `point.len() != dim()`,
    ///   `level_messages_out.len() != levels()`, or any
    ///   `level_messages_out[j].len() != codes[j].dimension().div_ceil(64)`.
    /// - [`CodecError::NotInLattice`] when `point` does not belong to `Λ_D`.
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

        let mut staged = [0u64; super::MAX_LEVELS];
        if !self.peel_cosets(point, &mut staged) {
            return Err(CodecError::NotInLattice);
        }
        for (j, slot) in level_messages_out.iter_mut().enumerate() {
            if !slot.is_empty() {
                slot[0] = staged[j];
            }
        }
        Ok(())
    }

    /// Solves the `k_j`-bit message word of `codeword ∈ C_j` in `nested_basis[0..k_j, :]`.
    fn solve_nested_level(&self, j: usize, codeword: &[u32]) -> u64 {
        if self.pivots[j].is_empty() {
            0
        } else {
            solve_message_word(&self.pivots[j], &self.invs[j], codeword)
        }
    }

    /// Adds `2^j · Σ_{i: (u_word >> i) & 1 == 1} nested_basis[i]` modulo `2^a`.
    fn accumulate_nested_level(&self, j: usize, u_word: u64, acc: &mut [u32], mask: u32) {
        let weight = 1u32 << j;
        let k_j = self.codes[j].dimension();
        let mut active = u_word & ((1u64 << k_j) - 1);
        while active != 0 {
            let i = usize::try_from(active.trailing_zeros()).unwrap_or(0);
            for_each_set_bit(self.nested_basis.row(i), |coord| {
                acc[coord] = acc[coord].wrapping_add(weight) & mask;
            });
            active &= active - 1;
        }
    }

    /// Peels `point` level-by-level modulo `2^a`, writing nested-basis message
    /// words into `staged_out[..a]`. Returns `false` if any level fails `C_j`.
    fn peel_cosets(&self, point: &[i64], staged_out: &mut [u64]) -> bool {
        match self.dim {
            0..=32 => self.peel_cosets_with::<32>(point, staged_out),
            33..=64 => self.peel_cosets_with::<64>(point, staged_out),
            65..=256 => self.peel_cosets_with::<256>(point, staged_out),
            _ => self.peel_cosets_with::<BINARY_MAX_LENGTH>(point, staged_out),
        }
    }

    fn peel_cosets_with<const N: usize>(&self, point: &[i64], staged_out: &mut [u64]) -> bool {
        let n = self.dim;
        let a = self.codes.len();
        let mask = (1u32 << a) - 1;
        let mut acc = [0u32; N];
        let mut residual = [0u32; N];

        for (j, code) in self.codes.iter().enumerate() {
            for (slot, (&coord, &offset)) in
                residual[..n].iter_mut().zip(point.iter().zip(&acc[..n]))
            {
                let bytes = coord.to_le_bytes();
                let x_mod = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) & mask;
                *slot = (x_mod.wrapping_sub(offset) >> j) & 1;
            }
            if !code.contains(&residual[..n]) {
                return false;
            }
            let u_word = self.solve_nested_level(j, &residual[..n]);
            staged_out[j] = u_word;
            self.accumulate_nested_level(j, u_word, &mut acc[..n], mask);
        }
        true
    }

    fn nearest_with<const N: usize>(
        &self,
        x: &[f64],
        out: &mut [i64],
        scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        let n = self.dim;
        let a = self.codes.len();
        let mask = (1u32 << a) - 1;
        let mut acc = [0u32; N];
        let mut stage_target = [0.0f64; N];
        let mut stage_point = [0i64; N];
        let mut cw = [0u32; N];

        for (j, code) in self.codes.iter().enumerate() {
            let inv_2j = inv_pow2(j);
            for (dst, (&xi, &offset)) in stage_target[..n].iter_mut().zip(x.iter().zip(&acc[..n])) {
                *dst = (xi - f64::from(offset)) * inv_2j;
            }
            let stage =
                ConstructionA::new(code).map_err(|_| DecodeError::InvalidScale { scale: 1 })?;
            stage.nearest(&stage_target[..n], &mut stage_point[..n], scratch)?;
            for (slot, &pt) in cw[..n].iter_mut().zip(&stage_point[..n]) {
                *slot = u32::from((pt & 1) != 0);
            }
            let u_word = self.solve_nested_level(j, &cw[..n]);
            self.accumulate_nested_level(j, u_word, &mut acc[..n], mask);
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

impl Quantizer for LatticeD {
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

/// Verifies `C_j ⊆ C_{j+1}` for every adjacent pair in `codes`.
fn verify_nested_chain(codes: &[BinaryCode], dim: usize) -> Result<(), ConfigError> {
    match dim {
        0..=32 => verify_nested_chain_with::<32>(codes, dim),
        33..=64 => verify_nested_chain_with::<64>(codes, dim),
        65..=256 => verify_nested_chain_with::<256>(codes, dim),
        _ => verify_nested_chain_with::<BINARY_MAX_LENGTH>(codes, dim),
    }
}

fn verify_nested_chain_with<const N: usize>(
    codes: &[BinaryCode],
    dim: usize,
) -> Result<(), ConfigError> {
    let mut bits = [0u32; N];
    for j in 0..codes.len() - 1 {
        let generator = codes[j].generator();
        for r in 0..generator.rows() {
            bits[..dim].fill(0);
            for_each_set_bit(generator.row(r), |col| bits[col] = 1);
            if !codes[j + 1].contains(&bits[..dim]) {
                return Err(ConfigError::NotNested { level: j });
            }
        }
    }
    Ok(())
}

/// Computes the canonical `k_top × dim` nested basis from stacked generator rows
/// via a single PLE column-rank-profile decomposition on the transpose.
fn build_nested_basis(
    codes: &[BinaryCode],
    dim: usize,
    k_top: usize,
) -> Result<BitMatrix, ConfigError> {
    if k_top == 0 {
        return Ok(BitMatrix::zeros(0, dim)?);
    }
    let total_rows: usize = codes.iter().map(BinaryCode::dimension).sum();
    let mut stacked = BitMatrix::zeros(total_rows, dim)?;
    let mut transposed = BitMatrix::zeros(dim, total_rows)?;
    let mut row_idx = 0usize;
    for code in codes {
        let generator = code.generator();
        for r in 0..generator.rows() {
            for_each_set_bit(generator.row(r), |col| {
                stacked.set(row_idx, col, true);
                transposed.set(col, row_idx, true);
            });
            row_idx += 1;
        }
    }
    let mut scratch = PleScratch::new();
    let ple = Ple::decompose(transposed, &mut scratch);
    let selected = ple.col_rank_profile();
    debug_assert_eq!(selected.len(), k_top);
    let mut nested_basis = BitMatrix::zeros(k_top, dim)?;
    for (dst_row, &src_row) in selected.iter().enumerate() {
        for_each_set_bit(stacked.row(src_row), |col| {
            nested_basis.set(dst_row, col, true);
        });
    }
    Ok(nested_basis)
}

/// Slices `nested_basis` into disjoint incremental integer generator blocks
/// `(k_j - k_{j-1}) × dim` for `lattica::construct::construction_d_basis`.
fn build_incremental_levels(
    codes: &[BinaryCode],
    nested_basis: &BitMatrix,
    dim: usize,
) -> Result<Vec<IntMatrix<i64>>, ConfigError> {
    let mut levels = Vec::with_capacity(codes.len());
    let mut prev_k = 0usize;
    for code in codes {
        let curr_k = code.dimension();
        let slice_rows = curr_k - prev_k;
        let mut mat = IntMatrix::<i64>::zeros(slice_rows, dim)
            .map_err(|err| ConfigError::Lattice(LatticeError::from(err)))?;
        for (local_r, basis_r) in (prev_k..curr_k).enumerate() {
            for_each_set_bit(nested_basis.row(basis_r), |col| mat.set(local_r, col, 1));
        }
        levels.push(mat);
        prev_k = curr_k;
    }
    Ok(levels)
}

/// Precomputes `(pivots, inverse)` message decoders for every prefix
/// `nested_basis[0..k_j, :]`.
fn build_level_decoders(
    codes: &[BinaryCode],
    nested_basis: &BitMatrix,
    dim: usize,
) -> Result<(Vec<Vec<usize>>, Vec<BitMatrix>), ConfigError> {
    let mut pivots = Vec::with_capacity(codes.len());
    let mut invs = Vec::with_capacity(codes.len());
    for code in codes {
        let k_j = code.dimension();
        let mut slice = BitMatrix::zeros(k_j, dim)?;
        for row in 0..k_j {
            for_each_set_bit(nested_basis.row(row), |col| slice.set(row, col, true));
        }
        let (piv, inv) = build_message_decoder(&slice)?;
        pivots.push(piv);
        invs.push(inv);
    }
    Ok((pivots, invs))
}

/// Invokes `visit` with each set bit index in a packed LSB-first `BitMatrix` row.
fn for_each_set_bit(row: &[u8], mut visit: impl FnMut(usize)) {
    for (byte_index, &byte) in row.iter().enumerate() {
        let mut active = byte;
        while active != 0 {
            let bit = usize::try_from(active.trailing_zeros()).unwrap_or(0);
            visit(byte_index * 8 + bit);
            active &= active - 1;
        }
    }
}

/// Exact binary64 value `2^(-shift)` for `0 <= shift <= MAX_LEVELS`.
fn inv_pow2(shift: usize) -> f64 {
    let exp_bits = 1023u64 - u64::try_from(shift).unwrap_or(0);
    f64::from_bits(exp_bits << 52)
}
