//! The nested-lattice modem (Erez–Zamir) over a self-similar pair
//! `Λ_s = M·Λ_f`.
//!
//! ```text
//! fine lattice      Λ_f (Quantizer paired with exact ScaledBasis<i64>)
//! shaping lattice   Λ_s = M · Λ_f, through lattica_engine::Scaled
//! codebook          Λ_f / Λ_s, of size M^dim
//! encode            t = leader(message) in basis coordinates
//!                   x = (t − d) mod Λ_s
//! decode            y′ = (α·y + d) mod Λ_s,  α = SNR / (1 + SNR)
//!                   t̂ = Q_Λf(y′),  message = coords(t̂) mod M
//! ```
//!
//! # Exact coordinates and scale discipline
//!
//! [`VoronoiCodec`] requires both a positive power-of-two shaping modulus `M`
//! and a positive power-of-two quantizer output scale `S_q` matching
//! `basis.denominator_sq() == S_q²`, paired with `M · max_j Σ_i |A_ij| <= 2^48`.
//! At decode time, the engine returns `S_q · v` and the prepared
//! [`CoordinateMap<i64>`] recovers exact integer basis coordinates directly
//! from `S_q · v` relative to the integer numerator matrix `A = S_q · B` —
//! without floating-point matrix inversion or rounding, and with zero heap
//! allocation in steady state.
//!
//! Note on generic [`VoronoiCodec::from_scaled_basis`]: coordinate
//! certification rejects points outside `Λ_f`, but cannot prove by itself that
//! a caller-supplied [`Quantizer`] minimizes Euclidean distance or covers every
//! point of `Λ_f`. Paired constructors ([`VoronoiCodec::zn`],
//! [`VoronoiCodec::dn`], [`VoronoiCodec::e8`], [`VoronoiCodec::from_lattice_a`])
//! uphold those geometric guarantees by construction.

// Bounded dimensions and validated exact integer numerators/modulus convert
// cleanly under `LEADER_BOUND_MAX = 2^48 < 2^53` and `modulus^dim <= u128::MAX`.
#![allow(clippy::as_conversions, clippy::cast_precision_loss)]

use lattica::basis::{CoordinateMap, ScaledBasis};
use lattica::named::{d_n_basis, e8_scaled, zn_basis};
use lattica_engine::{
    ConstructionA, Dn, DnPlus, Quantizer, Scaled, Scratch, Zn, e8, mod_lattice, nearest_batch,
};

use crate::construction::{LatticeA, LatticeB, LatticeD};
use crate::dither::DitherStream;
use crate::family::BinaryCode;
use crate::{CodecError, ConfigError};

/// Largest accepted product `M · max_j Σ_i |A_ij|` for exact binary64
/// coset-leader numerators.
pub const LEADER_BOUND_MAX: u128 = 1u128 << 48;

/// Computes the MMSE channel scaling factor `α = SNR / (1 + SNR)`.
///
/// Maps `0.0` (including `-0.0`) to `0.0`, finite positive SNR to
/// `snr / (1.0 + snr)`, and `+∞` (the noiseless limit) to `1.0`.
///
/// # Errors
///
/// [`CodecError::InvalidSnr`] when `snr` is negative, `-∞`, or `NaN`.
pub fn mmse_alpha(snr: f64) -> Result<f64, CodecError> {
    if snr.is_nan() || snr < 0.0 {
        return Err(CodecError::InvalidSnr { snr });
    }
    if snr == 0.0 {
        return Ok(0.0);
    }
    if snr.is_infinite() {
        return Ok(1.0);
    }
    Ok(snr / (1.0 + snr))
}

/// A self-similar nested-lattice modem over `Λ_f` shaped by `M · Λ_f`.
#[derive(Debug, Clone)]
pub struct VoronoiCodec<Q> {
    fine: Q,
    basis: ScaledBasis<i64>,
    coord_map: CoordinateMap<i64>,
    /// Row-major `dim × dim` ambient real generator `A / scale`.
    real_basis: Vec<f64>,
    dim: usize,
    scale: i64,
    modulus: i64,
    codebook: u128,
}

/// Caller-owned working buffers for [`VoronoiCodec`].
///
/// One scratch serves any modem configuration up to its warmed capacity;
/// steady state allocates nothing.
#[derive(Debug, Clone, Default)]
pub struct ModemScratch {
    unit_draws: Vec<f64>,
    shifted: Vec<f64>,
    folded: Vec<f64>,
    raw: Vec<f64>,
    decoded: Vec<i64>,
    coords: Vec<i64>,
    shifted_plane: Vec<f64>,
    folded_plane: Vec<f64>,
    decoded_plane: Vec<i64>,
    coords_plane: Vec<i64>,
    engine: Scratch,
}

impl ModemScratch {
    /// Buffers sized for single-vector operations up to dimension `dim`.
    #[must_use]
    pub fn new(dim: usize) -> Self {
        Self {
            unit_draws: vec![0.0; dim],
            shifted: vec![0.0; dim],
            folded: vec![0.0; dim],
            raw: vec![0.0; dim],
            decoded: vec![0; dim],
            coords: vec![0; dim],
            shifted_plane: Vec::new(),
            folded_plane: Vec::new(),
            decoded_plane: Vec::new(),
            coords_plane: Vec::new(),
            engine: Scratch::new(dim),
        }
    }

    /// Grows single-vector working buffers to at least `dim` without shrinking
    /// previously warmed batch planes.
    fn ensure(&mut self, dim: usize) {
        if self.unit_draws.len() < dim {
            self.unit_draws.resize(dim, 0.0);
        }
        if self.shifted.len() < dim {
            self.shifted.resize(dim, 0.0);
        }
        if self.folded.len() < dim {
            self.folded.resize(dim, 0.0);
        }
        if self.raw.len() < dim {
            self.raw.resize(dim, 0.0);
        }
        if self.decoded.len() < dim {
            self.decoded.resize(dim, 0);
        }
        if self.coords.len() < dim {
            self.coords.resize(dim, 0);
        }
    }

    /// Grows flat batch planes to at least `span` coordinates (`count * dim`).
    fn ensure_batch(&mut self, dim: usize, span: usize) {
        self.ensure(dim);
        if self.shifted_plane.len() < span {
            self.shifted_plane.resize(span, 0.0);
        }
        if self.folded_plane.len() < span {
            self.folded_plane.resize(span, 0.0);
        }
        if self.decoded_plane.len() < span {
            self.decoded_plane.resize(span, 0);
        }
        if self.coords_plane.len() < span {
            self.coords_plane.resize(span, 0);
        }
    }
}

impl VoronoiCodec<Zn> {
    /// Paired self-similar modem over the integer lattice `Z^dim` shaped by
    /// `M · Z^dim`.
    ///
    /// # Errors
    ///
    /// [`ConfigError::Degenerate`] when `dim == 0`, and any configuration
    /// error enforced by [`VoronoiCodec::from_scaled_basis`].
    pub fn zn(dim: usize, modulus: i64) -> Result<Self, ConfigError> {
        if dim == 0 {
            return Err(ConfigError::Degenerate);
        }
        let fine = Zn::new(dim)?;
        let basis = ScaledBasis::new(zn_basis::<i64>(dim)?, 1)?;
        Self::from_scaled_basis(fine, basis, modulus)
    }
}

impl VoronoiCodec<Dn> {
    /// Paired self-similar modem over the checkerboard lattice `D_dim` shaped
    /// by `M · D_dim` (`dim >= 3`).
    ///
    /// # Errors
    ///
    /// [`ConfigError::Degenerate`] when `dim < 3`, and any configuration error
    /// enforced by [`VoronoiCodec::from_scaled_basis`].
    pub fn dn(dim: usize, modulus: i64) -> Result<Self, ConfigError> {
        if dim < 3 {
            return Err(ConfigError::Degenerate);
        }
        let fine = Dn::new(dim)?;
        let basis = ScaledBasis::new(d_n_basis::<i64>(dim)?, 1)?;
        Self::from_scaled_basis(fine, basis, modulus)
    }
}

impl VoronoiCodec<DnPlus> {
    /// Paired self-similar modem over `E_8` (`D_8^+`) in the Cartan-aligned
    /// [`lattica::named::e8_scaled`] presentation, shaped by `M · E_8`.
    ///
    /// # Errors
    ///
    /// [`ConfigError::UnsupportedModulus`] or
    /// [`ConfigError::LeaderBoundExceeded`] when `modulus` is outside the
    /// supported range.
    pub fn e8(modulus: i64) -> Result<Self, ConfigError> {
        Self::from_scaled_basis(e8(), e8_scaled::<i64>()?, modulus)
    }
}

impl VoronoiCodec<ConstructionA<BinaryCode>> {
    /// Paired self-similar modem over a maximum-likelihood Construction A
    /// lattice [`LatticeA`], shaped by `M · Λ_A`.
    ///
    /// Rejects bounded-distance syndrome configurations because Voronoi shaping
    /// requires exact nearest-point decoding.
    ///
    /// # Errors
    ///
    /// [`ConfigError::RequiresMaximumLikelihood`] if `lattice` uses a
    /// bounded-distance syndrome decoder, or any configuration error enforced
    /// by [`VoronoiCodec::from_scaled_basis`].
    pub fn from_lattice_a(lattice: LatticeA, modulus: i64) -> Result<Self, ConfigError> {
        if !lattice.is_maximum_likelihood() {
            return Err(ConfigError::RequiresMaximumLikelihood);
        }
        let (quantizer, basis) = lattice.into_parts();
        let basis = ScaledBasis::new(basis, 1)?;
        Self::from_scaled_basis(quantizer, basis, modulus)
    }
}

impl VoronoiCodec<LatticeB> {
    /// Paired self-similar modem over a maximum-likelihood Construction B
    /// lattice [`LatticeB`], shaped by `M · Λ_B`.
    ///
    /// Rejects two-stage bounded-distance configurations because Voronoi
    /// shaping requires exact nearest-point decoding.
    ///
    /// # Errors
    ///
    /// [`ConfigError::RequiresMaximumLikelihood`] if `lattice` uses two-stage
    /// bounded-distance decoding, or any configuration error enforced by
    /// [`VoronoiCodec::from_scaled_basis`].
    pub fn from_lattice_b(lattice: LatticeB, modulus: i64) -> Result<Self, ConfigError> {
        if !lattice.is_maximum_likelihood() {
            return Err(ConfigError::RequiresMaximumLikelihood);
        }
        let basis = ScaledBasis::new(lattice.basis().clone(), 1)?;
        Self::from_scaled_basis(lattice, basis, modulus)
    }
}

impl VoronoiCodec<LatticeD> {
    /// Paired self-similar modem over a maximum-likelihood Construction D
    /// lattice [`LatticeD`] (single-level ML code or trivial `2^a·Z^n`), shaped
    /// by `M · Λ_D`.
    ///
    /// Rejects multi-level bounded-distance MSD configurations because Voronoi
    /// shaping requires exact nearest-point decoding.
    ///
    /// # Errors
    ///
    /// [`ConfigError::RequiresMaximumLikelihood`] if `lattice` is not
    /// maximum-likelihood, or any configuration error enforced by
    /// [`VoronoiCodec::from_scaled_basis`].
    pub fn from_lattice_d(lattice: LatticeD, modulus: i64) -> Result<Self, ConfigError> {
        if !lattice.is_maximum_likelihood() {
            return Err(ConfigError::RequiresMaximumLikelihood);
        }
        let basis = ScaledBasis::new(lattice.basis().clone(), 1)?;
        Self::from_scaled_basis(lattice, basis, modulus)
    }
}

impl<Q: Quantizer> VoronoiCodec<Q> {
    /// Builds a self-similar modem from a [`Quantizer`] and an exact
    /// [`ScaledBasis<i64>`] for the same fine lattice `Λ_f`, shaped by `M · Λ_f`.
    ///
    /// # Caller obligations
    ///
    /// The caller must pair `fine` and `basis` honestly:
    /// - `fine` must decide nearest points of the exact lattice generated by
    ///   `basis.numerator() / sqrt(basis.denominator_sq())` (not a strict
    ///   sublattice or an unspecified approximate decoder).
    /// - `fine.dim()` and `fine.scale()` must remain constant across calls, and
    ///   `fine.nearest` must emit integer coordinates in multiples of
    ///   `fine.scale()`.
    ///
    /// At runtime, [`VoronoiCodec`] certifies that every decoded point lies in
    /// `basis`, rejecting non-lattice points with [`CodecError::NotInLattice`].
    ///
    /// # Errors
    ///
    /// - [`ConfigError::Degenerate`] when `fine.dim() == 0`.
    /// - [`ConfigError::DimensionMismatch`] when `basis.numerator()` is not
    ///   square of order `fine.dim()`.
    /// - [`ConfigError::UnsupportedScale`] when `fine.scale()` is not a
    ///   positive power of two or `fine.scale()^2 != basis.denominator_sq()`.
    /// - [`ConfigError::UnsupportedModulus`] when `modulus < 2` or not a power
    ///   of two.
    /// - [`ConfigError::ParameterTooLarge`] when `M^dim` overflows `u128`.
    /// - [`ConfigError::Lattice`] when `basis.numerator()` is singular or its
    ///   exact coordinate elimination overflows.
    /// - [`ConfigError::LeaderBoundExceeded`] when `M · max_j Σ_i |A_ij|`
    ///   exceeds [`LEADER_BOUND_MAX`].
    pub fn from_scaled_basis(
        fine: Q,
        basis: ScaledBasis<i64>,
        modulus: i64,
    ) -> Result<Self, ConfigError> {
        let dim = fine.dim();
        if dim == 0 {
            return Err(ConfigError::Degenerate);
        }
        if basis.numerator().count() != dim {
            return Err(ConfigError::DimensionMismatch {
                expected: dim,
                got: basis.numerator().count(),
            });
        }
        if basis.numerator().ambient_dim() != dim {
            return Err(ConfigError::DimensionMismatch {
                expected: dim,
                got: basis.numerator().ambient_dim(),
            });
        }

        let scale = fine.scale();
        let denominator_sq = basis.denominator_sq();
        if scale <= 0
            || !u64::try_from(scale).is_ok_and(u64::is_power_of_two)
            || denominator_sq <= 0
            || i128::from(scale).checked_mul(i128::from(scale)) != Some(i128::from(denominator_sq))
        {
            return Err(ConfigError::UnsupportedScale {
                scale,
                denominator_sq,
            });
        }

        if modulus < 2 || !u64::try_from(modulus).is_ok_and(u64::is_power_of_two) {
            return Err(ConfigError::UnsupportedModulus { modulus });
        }

        let modulus_bits = modulus.trailing_zeros() as usize;
        let max_dim = 127 / modulus_bits;
        if dim > max_dim {
            return Err(ConfigError::ParameterTooLarge {
                value: dim,
                max: max_dim,
            });
        }
        let codebook = 1u128 << (modulus_bits * dim);

        let coord_map = basis.numerator().coordinate_map()?;

        let matrix = basis.numerator().as_matrix();
        let mut max_col_l1 = 0u128;
        for col in 0..dim {
            let mut col_l1 = 0u128;
            for row in 0..dim {
                let abs = u128::from(matrix.get(row, col).unsigned_abs());
                col_l1 = col_l1.saturating_add(abs);
            }
            max_col_l1 = max_col_l1.max(col_l1);
        }
        let modulus_u128 = u128::from(modulus.unsigned_abs());
        let bound = modulus_u128.saturating_mul(max_col_l1);
        if bound > LEADER_BOUND_MAX {
            return Err(ConfigError::LeaderBoundExceeded {
                bound,
                max: LEADER_BOUND_MAX,
            });
        }

        let scale_f = scale as f64;
        let mut real_basis = Vec::with_capacity(dim * dim);
        for row in 0..dim {
            for col in 0..dim {
                real_basis.push(matrix.get(row, col) as f64 / scale_f);
            }
        }

        Ok(Self {
            fine,
            basis,
            coord_map,
            real_basis,
            dim,
            scale,
            modulus,
            codebook,
        })
    }

    /// The fine lattice's decoder.
    #[must_use]
    pub const fn fine(&self) -> &Q {
        &self.fine
    }

    /// The exact scaled numerator basis paired with this modem.
    #[must_use]
    pub const fn basis(&self) -> &ScaledBasis<i64> {
        &self.basis
    }

    /// The lattice dimension.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// The shaping modulus `M`.
    #[must_use]
    pub const fn modulus(&self) -> i64 {
        self.modulus
    }

    /// The codebook size `M^dim`.
    #[must_use]
    pub const fn codebook(&self) -> u128 {
        self.codebook
    }

    /// The code rate in bits per dimension: `log2(M)`.
    #[must_use]
    pub fn rate(&self) -> f64 {
        (self.modulus as f64).log2()
    }

    /// The residues of a message index, little-endian base `M`, coordinate
    /// `0` first.
    ///
    /// # Errors
    ///
    /// [`CodecError::LengthMismatch`] when `out` is not [`dim`](Self::dim), and
    /// [`CodecError::CosetIndexOutOfRange`] when `message >= codebook`. `out` is
    /// untouched on failure.
    #[allow(clippy::cast_possible_truncation)]
    pub fn message_residues_into(&self, message: u128, out: &mut [i64]) -> Result<(), CodecError> {
        self.check_dim(out.len())?;
        if message >= self.codebook {
            return Err(CodecError::CosetIndexOutOfRange {
                index: message,
                count: self.codebook,
            });
        }
        let modulus_u128 = u128::from(self.modulus.unsigned_abs());
        let mut rest = message;
        for slot in out.iter_mut() {
            *slot = (rest % modulus_u128) as i64;
            rest /= modulus_u128;
        }
        Ok(())
    }

    /// The message index of a canonical residue vector in `[0, M)^dim`.
    ///
    /// # Errors
    ///
    /// [`CodecError::LengthMismatch`] when `residues` is not [`dim`](Self::dim),
    /// and [`CodecError::ResidueOutOfRange`] for any residue outside `[0, M)`.
    pub fn residues_message(&self, residues: &[i64]) -> Result<u128, CodecError> {
        self.check_dim(residues.len())?;
        for &residue in residues {
            if residue < 0 || residue >= self.modulus {
                return Err(CodecError::ResidueOutOfRange {
                    found: residue,
                    modulus: self.modulus,
                });
            }
        }
        // Horner from the most significant digit avoids multiplying past M^dim <= 2^127.
        let modulus_u128 = u128::from(self.modulus.unsigned_abs());
        let mut index = 0u128;
        for &residue in residues.iter().rev() {
            index = index * modulus_u128 + u128::from(residue.unsigned_abs());
        }
        Ok(index)
    }

    /// The ambient coset leader `Σ r_i · B_i` for `message`.
    ///
    /// Numerators are accumulated in exact `i128` under the validated
    /// [`LEADER_BOUND_MAX`] envelope before dividing once by the power-of-two
    /// `scale`.
    ///
    /// # Errors
    ///
    /// [`CodecError::LengthMismatch`] when `out` is not [`dim`](Self::dim), and
    /// [`CodecError::CosetIndexOutOfRange`] when `message >= codebook`. `out` is
    /// untouched on failure.
    pub fn coset_leader_into(&self, message: u128, out: &mut [f64]) -> Result<(), CodecError> {
        self.check_dim(out.len())?;
        self.leader_onto(message, out)
    }

    /// Draws one dither vector uniform over the shaping Voronoi region.
    ///
    /// The stream's unit draws are scaled by `M` onto the shaping
    /// parallelepiped via [`lattica::kernel::transform`] and folded by
    /// `mod Λ_s`. On any failure, both `out` and `stream` are left untouched so
    /// peers remain synchronized.
    ///
    /// # Errors
    ///
    /// [`CodecError::LengthMismatch`] when `out` is not [`dim`](Self::dim), and
    /// [`CodecError::Decode`] or [`CodecError::Lattice`] if folding fails.
    pub fn dither_into(
        &self,
        stream: &mut DitherStream,
        out: &mut [f64],
        scratch: &mut ModemScratch,
    ) -> Result<(), CodecError> {
        self.check_dim(out.len())?;
        scratch.ensure(self.dim);
        let ModemScratch {
            unit_draws,
            raw,
            folded,
            engine,
            ..
        } = scratch;

        let mut local = stream.clone();
        let modulus_f = self.modulus as f64;
        for slot in &mut unit_draws[..self.dim] {
            *slot = local.next_unit() * modulus_f;
        }
        lattica::kernel::transform(
            &self.real_basis,
            self.dim,
            self.dim,
            &unit_draws[..self.dim],
            &mut raw[..self.dim],
        )
        .map_err(|err| CodecError::Lattice(err.into()))?;
        self.mod_shaping(&raw[..self.dim], &mut folded[..self.dim], engine)?;
        out.copy_from_slice(&folded[..self.dim]);
        *stream = local;
        Ok(())
    }

    /// Encodes a message and dither: `x = (leader(message) − d) mod Λ_s`.
    ///
    /// # Errors
    ///
    /// [`CodecError::CosetIndexOutOfRange`], [`CodecError::LengthMismatch`],
    /// and [`CodecError::Decode`] from shaping. `out` is untouched on failure.
    pub fn encode_into(
        &self,
        message: u128,
        dither: &[f64],
        out: &mut [f64],
        scratch: &mut ModemScratch,
    ) -> Result<(), CodecError> {
        self.check_dim(out.len())?;
        self.check_dim(dither.len())?;
        scratch.ensure(self.dim);
        let ModemScratch {
            raw,
            folded,
            engine,
            ..
        } = scratch;
        let leader = &mut raw[..self.dim];
        self.leader_onto(message, leader)?;
        for (slot, &d) in leader.iter_mut().zip(dither) {
            *slot -= d;
        }
        self.mod_shaping(leader, &mut folded[..self.dim], engine)?;
        out.copy_from_slice(&folded[..self.dim]);
        Ok(())
    }

    /// Decodes using MMSE scaling from `snr`: `y′ = (α·y + d) mod Λ_s`,
    /// `t̂ = Q_Λf(y′)`, certified basis coordinates and message `coords(t̂) mod M`.
    ///
    /// # Errors
    ///
    /// [`CodecError::InvalidSnr`], [`CodecError::LengthMismatch`],
    /// [`CodecError::Decode`], [`CodecError::Lattice`], or
    /// [`CodecError::NotInLattice`]. Outputs are untouched on failure.
    pub fn decode_into(
        &self,
        snr: f64,
        y: &[f64],
        dither: &[f64],
        coords_out: &mut [i64],
        scratch: &mut ModemScratch,
    ) -> Result<u128, CodecError> {
        let alpha = mmse_alpha(snr)?;
        self.decode_with_alpha_into(alpha, y, dither, coords_out, scratch)
    }

    /// Decodes using an explicit finite scaling factor `alpha`.
    ///
    /// # Errors
    ///
    /// [`CodecError::InvalidAlpha`] when `alpha` is non-finite, plus
    /// [`CodecError::LengthMismatch`], [`CodecError::Decode`],
    /// [`CodecError::Lattice`], or [`CodecError::NotInLattice`]. `coords_out`
    /// is untouched on failure.
    pub fn decode_with_alpha_into(
        &self,
        alpha: f64,
        y: &[f64],
        dither: &[f64],
        coords_out: &mut [i64],
        scratch: &mut ModemScratch,
    ) -> Result<u128, CodecError> {
        if !alpha.is_finite() {
            return Err(CodecError::InvalidAlpha { alpha });
        }
        self.check_dim(y.len())?;
        self.check_dim(dither.len())?;
        self.check_dim(coords_out.len())?;
        scratch.ensure(self.dim);
        let ModemScratch {
            shifted,
            folded,
            decoded,
            coords,
            engine,
            ..
        } = scratch;

        for (slot, (&received, &d)) in shifted[..self.dim]
            .iter_mut()
            .zip(y.iter().zip(dither.iter()))
        {
            *slot = alpha * received + d;
        }
        self.mod_shaping(&shifted[..self.dim], &mut folded[..self.dim], engine)?;
        self.fine
            .nearest(&folded[..self.dim], &mut decoded[..self.dim], engine)?;
        let certified = self
            .coord_map
            .coordinates_in(&decoded[..self.dim], &mut coords[..self.dim])?
            .ok_or(CodecError::NotInLattice)?;
        let message = self.coords_to_message(certified);
        coords_out.copy_from_slice(certified);
        Ok(message)
    }

    /// Decodes a flat batch of received vectors transactionally using MMSE
    /// scaling from `snr`, routing the fine nearest-point step once through
    /// [`lattica_engine::nearest_batch`].
    ///
    /// Geometrically consistent empty batches (`y`, `dither`, `coords_out`, and
    /// `messages_out` all empty) succeed after validating `snr` and slice
    /// lengths. Any error leaves `coords_out` and `messages_out` untouched.
    ///
    /// # Errors
    ///
    /// As [`VoronoiCodec::decode_into`] and
    /// [`VoronoiCodec::decode_batch_with_alpha_into`].
    pub fn decode_batch_into(
        &self,
        snr: f64,
        y: &[f64],
        dither: &[f64],
        coords_out: &mut [i64],
        messages_out: &mut [u128],
        scratch: &mut ModemScratch,
    ) -> Result<(), CodecError> {
        let alpha = mmse_alpha(snr)?;
        self.decode_batch_with_alpha_into(alpha, y, dither, coords_out, messages_out, scratch)
    }

    /// Batch decode with an explicit finite scaling factor `alpha`,
    /// transactionally committing `coords_out` and `messages_out` only after
    /// all vectors in the batch decode and certify in `basis`.
    ///
    /// # Errors
    ///
    /// [`CodecError::InvalidAlpha`] for non-finite `alpha`,
    /// [`CodecError::LengthMismatch`] for mismatched or ragged flat buffers,
    /// [`CodecError::Decode`] from folding or nearest-point search,
    /// [`CodecError::Lattice`] from exact coordinate overflow, and
    /// [`CodecError::NotInLattice`] if any vector falls outside `basis`.
    /// Caller outputs are untouched on failure (scratch contents are
    /// unspecified).
    pub fn decode_batch_with_alpha_into(
        &self,
        alpha: f64,
        y: &[f64],
        dither: &[f64],
        coords_out: &mut [i64],
        messages_out: &mut [u128],
        scratch: &mut ModemScratch,
    ) -> Result<(), CodecError> {
        if !alpha.is_finite() {
            return Err(CodecError::InvalidAlpha { alpha });
        }
        let dim = self.dim;
        if !y.len().is_multiple_of(dim) {
            return Err(CodecError::LengthMismatch {
                expected: y.len().div_ceil(dim) * dim,
                got: y.len(),
            });
        }
        let count = y.len() / dim;
        let span = y.len();
        if dither.len() != span {
            return Err(CodecError::LengthMismatch {
                expected: span,
                got: dither.len(),
            });
        }
        if coords_out.len() != span {
            return Err(CodecError::LengthMismatch {
                expected: span,
                got: coords_out.len(),
            });
        }
        if messages_out.len() != count {
            return Err(CodecError::LengthMismatch {
                expected: count,
                got: messages_out.len(),
            });
        }
        if count == 0 {
            return Ok(());
        }

        scratch.ensure_batch(dim, span);
        let ModemScratch {
            shifted_plane,
            folded_plane,
            decoded_plane,
            coords_plane,
            engine,
            ..
        } = scratch;
        let shifted = &mut shifted_plane[..span];
        let folded = &mut folded_plane[..span];
        let decoded = &mut decoded_plane[..span];
        let coords = &mut coords_plane[..span];

        for (slot, (&received, &d)) in shifted.iter_mut().zip(y.iter().zip(dither.iter())) {
            *slot = alpha * received + d;
        }
        let shaping = Scaled::new(&self.fine, self.modulus)?;
        for (src, dst) in shifted.chunks_exact(dim).zip(folded.chunks_exact_mut(dim)) {
            mod_lattice(&shaping, src, dst, engine)?;
        }

        nearest_batch(&self.fine, folded, decoded, engine)?;

        for (point, coord_dst) in decoded.chunks_exact(dim).zip(coords.chunks_exact_mut(dim)) {
            if self.coord_map.coordinates_in(point, coord_dst)?.is_none() {
                return Err(CodecError::NotInLattice);
            }
        }

        coords_out.copy_from_slice(coords);
        for (coord_chunk, message) in coords.chunks_exact(dim).zip(messages_out.iter_mut()) {
            *message = self.coords_to_message(coord_chunk);
        }
        Ok(())
    }

    /// Computes exact coset leader into `out` (length already verified as `dim`).
    #[allow(clippy::cast_possible_truncation)]
    fn leader_onto(&self, message: u128, out: &mut [f64]) -> Result<(), CodecError> {
        if message >= self.codebook {
            return Err(CodecError::CosetIndexOutOfRange {
                index: message,
                count: self.codebook,
            });
        }
        let modulus_u128 = u128::from(self.modulus.unsigned_abs());
        debug_assert!(modulus_u128.is_power_of_two());
        let mask = modulus_u128 - 1;
        let shift = modulus_u128.trailing_zeros();
        let matrix = self.basis.numerator().as_matrix();
        // `self.scale` is a validated positive power of two, so multiplication by its
        // reciprocal is exact in binary64.
        let inv_scale = 1.0 / (self.scale as f64);
        for (col, dst) in out.iter_mut().enumerate() {
            let mut rest = message;
            let mut acc = 0i128;
            for row in 0..self.dim {
                if rest == 0 {
                    break;
                }
                let digit = i128::from((rest & mask) as i64);
                rest >>= shift;
                if digit != 0 {
                    acc += digit * i128::from(matrix.get(row, col));
                }
            }
            *dst = (acc as f64) * inv_scale;
        }
        Ok(())
    }

    /// Converts certified integer basis coordinates into a little-endian base-`M`
    /// coset message index in `[0, M^dim)` via Horner evaluation.
    fn coords_to_message(&self, coords: &[i64]) -> u128 {
        let modulus_u128 = u128::from(self.modulus.unsigned_abs());
        let mut index = 0u128;
        for &coordinate in coords.iter().rev() {
            let digit = coordinate.rem_euclid(self.modulus).unsigned_abs();
            index = index * modulus_u128 + u128::from(digit);
        }
        index
    }

    /// `x mod Λ_s` through `lattica_engine` on caller scratch.
    fn mod_shaping(
        &self,
        x: &[f64],
        out: &mut [f64],
        engine: &mut Scratch,
    ) -> Result<(), CodecError> {
        let shaping = Scaled::new(&self.fine, self.modulus)?;
        mod_lattice(&shaping, x, out, engine).map_err(CodecError::from)
    }

    /// Length validation before any mutation.
    fn check_dim(&self, len: usize) -> Result<(), CodecError> {
        if len != self.dim {
            return Err(CodecError::LengthMismatch {
                expected: self.dim,
                got: len,
            });
        }
        Ok(())
    }
}
