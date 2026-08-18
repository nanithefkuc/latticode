//! The nested-lattice modem (Erez–Zamir), over a self-similar pair
//! `Λ_s = M·Λ_f`.
//!
//! ```text
//! fine lattice      Λ_f (any engine Quantizer, with its real generator)
//! shaping lattice   Λ_s = M · Λ_f, through the engine's Scaled
//! codebook          Λ_f / Λ_s, of size M^dim
//! encode            t = leader(message) in basis coordinates
//!                   x = (t − d) mod Λ_s
//! decode            y′ = (α·y + d) mod Λ_s,  α = SNR / (1 + SNR)
//!                   t̂ = Q_Λf(y′),  message = coords(t̂) mod M
//! ```
//!
//! The dither `d` is uniform over the shaping Voronoi region: the stream's
//! unit draws are laid on the shaping *parallelepiped* (`u·M·B`) and folded
//! by `mod Λ_s` — a spread covering exactly one fundamental cell, which is
//! what the fold needs for uniformity. An ambient cube would not do: at
//! `M = 4` it sits strictly inside one cell, the fold would be the
//! identity, and the dither would not be uniform at all.
//!
//! # The message format
//!
//! A message is a vector of residues `c mod M` over the fine lattice's
//! basis coordinates, read as a little-endian base-`M` integer for the
//! `u128` forms. Two points of `Λ_f` are in the same coset of `M·Λ_f`
//! exactly when their basis coordinates agree modulo `M`, so the residue
//! vector *is* the coset label — no enumeration order needs to be shared,
//! only the basis and the modulus. `lattica`'s `Nested` coset
//! representatives cover the same classes; the tests check the bijection.
//!
//! # Arithmetic discipline
//!
//! The coordinate transforms are multiply and add in fixed order, and the
//! final rounding is ties-away-from-zero implemented exactly as the engine
//! implements it (truncation, an exact subtraction, a comparison against a
//! half) — never `f64::round`, whose availability the engine deliberately
//! does not depend on. `α` is one IEEE division of channel parameters per
//! call, applied to the received vector as one multiply and one add per
//! coordinate: every operation on the decision path is correctly rounded
//! and platform-independent.

// Bounded counts (dimension, message digits) and lattice coordinates narrow
// between integer types; generator entries widen into `f64` exactly once at
// construction. Every conversion below is on a value whose bound is known.
#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]
#![allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]

use lattice_engine::{Quantizer, Scaled, mod_lattice, nearest_batch};

use crate::dither::DitherStream;
use crate::{CodecError, ConfigError};

/// The MMSE scaling `α = SNR / (1 + SNR)`, the frozen formula.
///
/// The inflated-lattice step: applied to the received vector before the
/// modulo, it turns the channel into modulo-lattice additive noise with
/// variance `PN/(P+N)` instead of `N`. One division of parameters, once per
/// decoded word.
#[must_use]
pub fn mmse_alpha(snr: f64) -> f64 {
    snr / (1.0 + snr)
}

/// Records one batch dispatch on this thread. Compiled to nothing unless the
/// `internals` feature is on, so the hot path pays for it only when a test
/// or benchmark is watching.
#[inline]
fn note_dispatch() {
    #[cfg(feature = "internals")]
    DISPATCHES.with(|count| count.set(count.get() + 1));
}

#[cfg(feature = "internals")]
thread_local! {
    static DISPATCHES: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
}

/// Unstable batch-dispatch instrumentation, behind the `internals` feature.
///
/// The modem routes every batch decode through
/// [`nearest_batch`]; this counts how many
/// such dispatches it has made on the current thread, so a test can prove a
/// batch of `n` vectors is one dispatch rather than `n` per-vector decodes.
/// Not a compatibility promise.
#[cfg(feature = "internals")]
pub mod internals {
    /// The number of batch dispatches on this thread since the last reset.
    #[must_use]
    pub fn dispatch_count() -> u64 {
        super::DISPATCHES.with(core::cell::Cell::get)
    }

    /// Resets this thread's batch-dispatch counter to zero.
    pub fn reset_dispatch_count() {
        super::DISPATCHES.with(|count| count.set(0));
    }
}

/// A nested-lattice modem over `Λ_f` shaped by `M · Λ_f`.
#[derive(Debug, Clone)]
pub struct VoronoiCodec<Q> {
    fine: Q,
    dim: usize,
    /// The fine quantizer's output scale: engine outputs are `scale · v`.
    scale: i64,
    /// The shaping modulus `M`, a power of two (exact `Scaled` division).
    modulus: u128,
    /// The codebook size `M^dim`, validated to fit a message index.
    codebook: u128,
    /// The fine lattice's real generator, row-major `dim × dim`.
    generator: Vec<f64>,
    /// The cached inverse of the generator, row-major.
    inverse: Vec<f64>,
}

/// Caller-owned working buffers for the modem.
///
/// One scratch serves any configuration of at most its capacity; steady
/// state allocates nothing.
#[derive(Debug, Clone, Default)]
pub struct ModemScratch {
    shifted: Vec<f64>,
    folded: Vec<f64>,
    raw: Vec<f64>,
    decoded: Vec<i64>,
    /// Flat batch planes, strided by the dimension, for the batch decode
    /// path: shifted-and-folded input and the engine's decoded output.
    shifted_plane: Vec<f64>,
    folded_plane: Vec<f64>,
    decoded_plane: Vec<i64>,
    engine: lattice_engine::Scratch,
}

impl ModemScratch {
    /// Buffers for modems of dimension up to `dim`.
    #[must_use]
    pub fn new(dim: usize) -> Self {
        Self {
            shifted: vec![0.0; dim],
            folded: vec![0.0; dim],
            raw: vec![0.0; dim],
            decoded: vec![0; dim],
            shifted_plane: vec![0.0; dim],
            folded_plane: vec![0.0; dim],
            decoded_plane: vec![0; dim],
            engine: lattice_engine::Scratch::new(dim),
        }
    }

    /// Grows to the requested dimension, once.
    fn ensure(&mut self, dim: usize) {
        if self.shifted.len() < dim {
            *self = Self::new(dim);
        }
    }

    /// Grows the flat batch planes to hold `count` vectors of `dim`
    /// coordinates, once.
    fn ensure_batch(&mut self, dim: usize, count: usize) {
        self.ensure(dim);
        let needed = dim * count;
        if self.shifted_plane.len() < needed {
            self.shifted_plane = vec![0.0; needed];
            self.folded_plane = vec![0.0; needed];
            self.decoded_plane = vec![0; needed];
        }
    }
}

impl<Q: Quantizer> VoronoiCodec<Q> {
    /// Builds the self-similar modem: fine lattice `Λ_f` given by its
    /// decoder and its real generator (row-major, rows = basis vectors),
    /// shaped by `M · Λ_f`.
    ///
    /// `M` must be a power of two so the engine's `Scaled` division stays
    /// exact, and `M^dim` must fit the `u128` message index.
    ///
    /// # Errors
    ///
    /// [`ConfigError::UnsupportedModulus`] for `M < 2` or a non-power-of-two
    /// `M`; [`ConfigError::Degenerate`] for a zero dimension or a singular
    /// generator; [`ConfigError::ParameterTooLarge`] when `M^dim` overflows
    /// the message index; [`ConfigError::DimensionMismatch`] when the
    /// generator is not `dim²` entries.
    pub fn self_similar(fine: Q, generator: &[f64], modulus: i64) -> Result<Self, ConfigError> {
        let dim = fine.dim();
        if dim == 0 {
            return Err(ConfigError::Degenerate);
        }
        if modulus < 2 || !u64::try_from(modulus).is_ok_and(u64::is_power_of_two) {
            return Err(ConfigError::UnsupportedModulus {
                q: u32::try_from(modulus).unwrap_or(u32::MAX),
            });
        }
        if generator.len() != dim * dim {
            return Err(ConfigError::DimensionMismatch {
                expected: dim * dim,
                got: generator.len(),
            });
        }
        let modulus = modulus as u128;
        let mut codebook = 1u128;
        for _ in 0..dim {
            codebook = codebook
                .checked_mul(modulus)
                .ok_or(ConfigError::ParameterTooLarge {
                    value: dim,
                    max: 127,
                })?;
        }
        let inverse = invert(generator, dim).ok_or(ConfigError::Degenerate)?;
        let scale = fine.scale();
        Ok(Self {
            fine,
            dim,
            scale,
            modulus,
            codebook,
            generator: generator.to_vec(),
            inverse,
        })
    }

    /// The fine lattice's decoder.
    #[must_use]
    pub fn fine(&self) -> &Q {
        &self.fine
    }

    /// The lattice dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The shaping modulus `M`.
    #[must_use]
    pub fn modulus(&self) -> i64 {
        i64::try_from(self.modulus).unwrap_or(i64::MAX)
    }

    /// The codebook size `M^dim`.
    #[must_use]
    pub fn codebook(&self) -> u128 {
        self.codebook
    }

    /// The code rate in bits per dimension: `log2(M)`.
    ///
    /// A reporting quantity; the logarithm lives here, off the decision
    /// paths.
    #[must_use]
    pub fn rate(&self) -> f64 {
        (self.modulus as f64).log2()
    }

    /// The residues of a message index, little-endian base `M`, coordinate
    /// `0` first.
    ///
    /// # Errors
    ///
    /// [`CodecError::CosetIndexOutOfRange`] when the index is at or above
    /// the codebook size; [`CodecError::LengthMismatch`] when `out` is not
    /// the dimension.
    pub fn message_residues_into(&self, message: u128, out: &mut [i64]) -> Result<(), CodecError> {
        if out.len() != self.dim {
            return Err(CodecError::LengthMismatch {
                expected: self.dim,
                got: out.len(),
            });
        }
        if message >= self.codebook {
            return Err(CodecError::CosetIndexOutOfRange {
                index: message,
                count: self.codebook,
            });
        }
        let mut rest = message;
        for slot in out.iter_mut() {
            *slot = (rest % self.modulus) as i64;
            rest /= self.modulus;
        }
        Ok(())
    }

    /// The message index of a residue vector.
    ///
    /// # Errors
    ///
    /// [`CodecError::LengthMismatch`] when `residues` is not the dimension,
    /// and [`CodecError::ResidueOutOfRange`] for a residue outside
    /// `[0, M)`.
    pub fn residues_message(&self, residues: &[i64]) -> Result<u128, CodecError> {
        if residues.len() != self.dim {
            return Err(CodecError::LengthMismatch {
                expected: self.dim,
                got: residues.len(),
            });
        }
        let modulus = i128::from(i64::try_from(self.modulus).unwrap_or(i64::MAX));
        let mut index = 0u128;
        let mut place = 1u128;
        for &residue in residues {
            if !(0..modulus).contains(&i128::from(residue)) {
                return Err(CodecError::ResidueOutOfRange {
                    found: residue.unsigned_abs() as u32,
                    modulus: self.modulus() as u32,
                });
            }
            index += u128::try_from(residue).unwrap_or(0) * place;
            place *= self.modulus;
        }
        Ok(index)
    }

    /// The ambient leader of a message's coset: the residue digits laid on
    /// the generator.
    ///
    /// Any coset representative would do — the modulo in
    /// [`encode_into`](VoronoiCodec::encode_into) folds whatever it is
    /// given — so the format picks the cheapest: `t = Σ r_i · B_i`.
    ///
    /// # Errors
    ///
    /// [`CodecError::CosetIndexOutOfRange`] when the index is at or above
    /// the codebook size; [`CodecError::LengthMismatch`] when `out` is not
    /// the dimension. `out` is untouched on failure.
    pub fn coset_leader_into(&self, message: u128, out: &mut [f64]) -> Result<(), CodecError> {
        if out.len() != self.dim {
            return Err(CodecError::LengthMismatch {
                expected: self.dim,
                got: out.len(),
            });
        }
        if message >= self.codebook {
            return Err(CodecError::CosetIndexOutOfRange {
                index: message,
                count: self.codebook,
            });
        }
        out.fill(0.0);
        self.leader_onto(message, out)
    }

    /// The leader computation over a zeroed buffer of the right length.
    fn leader_onto(&self, message: u128, out: &mut [f64]) -> Result<(), CodecError> {
        if message >= self.codebook {
            return Err(CodecError::CosetIndexOutOfRange {
                index: message,
                count: self.codebook,
            });
        }
        let mut rest = message;
        for row in self.generator.chunks_exact(self.dim) {
            let digit = (rest % self.modulus) as f64;
            rest /= self.modulus;
            if digit == 0.0 {
                continue;
            }
            for (dst, &entry) in out.iter_mut().zip(row) {
                *dst += digit * entry;
            }
        }
        Ok(())
    }

    /// Draws one dither vector, uniform over the shaping Voronoi region,
    /// from the stream.
    ///
    /// The stream's unit draws are laid on the shaping parallelepiped
    /// (`u · M · B`, one draw per basis vector, basis order) and folded by
    /// `mod Λ_s`. Draw order is part of the format.
    ///
    /// # Errors
    ///
    /// [`CodecError::Decode`] as the engine's modulo reports it;
    /// [`CodecError::LengthMismatch`] when `out` is not the dimension.
    pub fn dither_into(
        &self,
        stream: &mut DitherStream,
        out: &mut [f64],
        scratch: &mut ModemScratch,
    ) -> Result<(), CodecError> {
        self.check_dim(out.len())?;
        scratch.ensure(self.dim);
        let ModemScratch {
            raw,
            folded,
            engine,
            ..
        } = scratch;
        let raw = &mut raw[..self.dim];
        raw.fill(0.0);
        for row in self.generator.chunks_exact(self.dim) {
            let scaled = stream.next_unit() * self.modulus as f64;
            for (dst, &entry) in raw.iter_mut().zip(row) {
                *dst += scaled * entry;
            }
        }
        self.mod_shaping(raw, &mut folded[..self.dim], engine)?;
        out.copy_from_slice(&folded[..self.dim]);
        Ok(())
    }

    /// Encodes: `x = (t − d) mod Λ_s`.
    ///
    /// # Errors
    ///
    /// [`CodecError::Decode`] as the engine's modulo reports it (non-finite
    /// or out-of-range coordinates), plus the errors of
    /// [`VoronoiCodec::coset_leader_into`]. On failure `out` is untouched.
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
        leader.fill(0.0);
        self.leader_onto(message, leader)?;
        for (slot, &d) in leader.iter_mut().zip(dither) {
            *slot -= d;
        }
        self.mod_shaping(leader, &mut folded[..self.dim], engine)?;
        out.copy_from_slice(&folded[..self.dim]);
        Ok(())
    }

    /// Decodes: `y′ = (α·y + d) mod Λ_s`, `t̂ = Q_Λf(y′)`, message =
    /// `coords(t̂) mod M`.
    ///
    /// `coords_out` receives the decoded lattice point's basis coordinates
    /// (the message's residues are that vector mod `M`), for diagnostics
    /// and format proofs.
    ///
    /// # Errors
    ///
    /// [`CodecError::Decode`] from the engine's modulo or decoder (finite
    /// and range validation happens there), plus the buffer checks. On
    /// failure the outputs are untouched.
    pub fn decode_into(
        &self,
        snr: f64,
        y: &[f64],
        dither: &[f64],
        coords_out: &mut [i64],
        scratch: &mut ModemScratch,
    ) -> Result<u128, CodecError> {
        self.decode_with_alpha_into(mmse_alpha(snr), y, dither, coords_out, scratch)
    }

    /// Decodes with an explicit scaling factor, for sweeps and analysis.
    ///
    /// `alpha = 1` is plain lattice decoding; the MMSE value comes from
    /// [`mmse_alpha`].
    ///
    /// # Errors
    ///
    /// As [`VoronoiCodec::decode_into`]: [`CodecError::Decode`] from the
    /// engine's modulo or decoder, plus the buffer checks. Outputs are
    /// untouched on failure.
    pub fn decode_with_alpha_into(
        &self,
        alpha: f64,
        y: &[f64],
        dither: &[f64],
        coords_out: &mut [i64],
        scratch: &mut ModemScratch,
    ) -> Result<u128, CodecError> {
        self.check_dim(y.len())?;
        self.check_dim(dither.len())?;
        self.check_dim(coords_out.len())?;
        scratch.ensure(self.dim);
        let ModemScratch {
            shifted,
            folded,
            decoded,
            engine,
            ..
        } = scratch;

        for (slot, (&received, &d)) in shifted[..self.dim]
            .iter_mut()
            .zip(y.iter().zip(dither.iter()))
            .take(self.dim)
        {
            *slot = alpha * received + d;
        }
        self.mod_shaping(&shifted[..self.dim], &mut folded[..self.dim], engine)?;
        self.fine
            .nearest(&folded[..self.dim], &mut decoded[..self.dim], engine)
            .map_err(CodecError::from)?;

        // Coordinates and message via the shared, order-fixed reduction, so
        // the batch path is bit-identical to the per-vector one.
        let message = self.coords_and_message(&decoded[..self.dim], coords_out);
        Ok(message)
    }

    /// Decodes a batch of received vectors, routing the fine nearest-point
    /// step through the engine's
    /// [`nearest_batch`] so its kernel
    /// dispatch fires at the engine's crossover (8 vectors). One dispatch
    /// per call, not one per vector.
    ///
    /// `y`, `dither`, and `coords_out` are flat and strided by the
    /// dimension; `messages_out` holds one message per vector. All four must
    /// describe the same vector count.
    ///
    /// # Errors
    ///
    /// [`CodecError::Decode`] from the engine's modulo or decoder, plus
    /// [`CodecError::LengthMismatch`] when the buffers do not agree on a
    /// whole number of dimension-sized vectors. Outputs are untouched on a
    /// length failure; a mid-batch decode failure follows the engine's
    /// partial-write contract.
    pub fn decode_batch_into(
        &self,
        snr: f64,
        y: &[f64],
        dither: &[f64],
        coords_out: &mut [i64],
        messages_out: &mut [u128],
        scratch: &mut ModemScratch,
    ) -> Result<(), CodecError> {
        self.decode_batch_with_alpha_into(
            mmse_alpha(snr),
            y,
            dither,
            coords_out,
            messages_out,
            scratch,
        )
    }

    /// Batch decode with an explicit scaling factor; see
    /// [`decode_batch_into`](VoronoiCodec::decode_batch_into) and
    /// [`decode_with_alpha_into`](VoronoiCodec::decode_with_alpha_into).
    ///
    /// # Errors
    ///
    /// As [`decode_batch_into`](VoronoiCodec::decode_batch_into).
    pub fn decode_batch_with_alpha_into(
        &self,
        alpha: f64,
        y: &[f64],
        dither: &[f64],
        coords_out: &mut [i64],
        messages_out: &mut [u128],
        scratch: &mut ModemScratch,
    ) -> Result<(), CodecError> {
        let dim = self.dim;
        if y.is_empty() || !y.len().is_multiple_of(dim) {
            return Err(CodecError::LengthMismatch {
                expected: dim,
                got: y.len(),
            });
        }
        let count = y.len() / dim;
        let span = count * dim;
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
        scratch.ensure_batch(dim, count);
        let ModemScratch {
            shifted_plane,
            folded_plane,
            decoded_plane,
            engine,
            ..
        } = scratch;
        let shifted = &mut shifted_plane[..span];
        let folded = &mut folded_plane[..span];
        let decoded = &mut decoded_plane[..span];

        for (slot, (&received, &d)) in shifted.iter_mut().zip(y.iter().zip(dither.iter())) {
            *slot = alpha * received + d;
        }
        let shaping = Scaled::new(&self.fine, self.modulus()).map_err(CodecError::Lattice)?;
        for (src, dst) in shifted.chunks_exact(dim).zip(folded.chunks_exact_mut(dim)) {
            mod_lattice(&shaping, src, dst, engine).map_err(CodecError::from)?;
        }

        note_dispatch();
        nearest_batch(&self.fine, folded, decoded, engine).map_err(CodecError::from)?;

        for ((point, coords), message) in decoded
            .chunks_exact(dim)
            .zip(coords_out.chunks_exact_mut(dim))
            .zip(messages_out.iter_mut())
        {
            *message = self.coords_and_message(point, coords);
        }
        Ok(())
    }

    /// Recovers a decoded point's basis coordinates (into `coords_out`) and
    /// its message index, in one fixed operation order shared by the
    /// per-vector and batch paths.
    ///
    /// `decoded` is the engine output `scale · v`; coordinates are
    /// `v · B⁻¹`, rounded with the engine's ties-away rule, and the message
    /// is those coordinates mod `M`, little-endian.
    fn coords_and_message(&self, decoded: &[i64], coords_out: &mut [i64]) -> u128 {
        let scale = self.scale as f64;
        for (j, slot) in coords_out.iter_mut().enumerate() {
            let mut value = 0.0;
            for (k, &component) in decoded.iter().enumerate() {
                value += component as f64 * self.inverse[k * self.dim + j];
            }
            *slot = round_away(value / scale);
        }
        let mut index = 0u128;
        let mut place = 1u128;
        for &coordinate in coords_out.iter() {
            let digit = coordinate.rem_euclid(self.modulus()) as u128;
            index += digit * place;
            place *= self.modulus;
        }
        index
    }

    /// `x mod Λ_s` through the engine, on caller scratch.
    fn mod_shaping(
        &self,
        x: &[f64],
        out: &mut [f64],
        engine: &mut lattice_engine::Scratch,
    ) -> Result<(), CodecError> {
        let shaping = Scaled::new(&self.fine, self.modulus()).map_err(CodecError::Lattice)?;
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

/// Nearest integer, ties away from zero — the engine's rule, implemented
/// the engine's way: truncation, an exact subtraction, a comparison against
/// a half. Never `f64::round`.
fn round_away(value: f64) -> i64 {
    let truncated = value as i64;
    let remainder = value - truncated as f64;
    if remainder >= 0.5 {
        truncated + 1
    } else if remainder <= -0.5 {
        truncated - 1
    } else {
        truncated
    }
}

/// Gauss–Jordan inverse with partial pivoting, or `None` when singular.
fn invert(a: &[f64], dim: usize) -> Option<Vec<f64>> {
    let mut work = a.to_vec();
    let mut inverse = vec![0.0; dim * dim];
    for i in 0..dim {
        inverse[i * dim + i] = 1.0;
    }
    for col in 0..dim {
        let pivot = (col..dim)
            .max_by(|&i, &j| {
                work[i * dim + col]
                    .abs()
                    .total_cmp(&work[j * dim + col].abs())
            })
            .expect("nonempty range");
        if work[pivot * dim + col] == 0.0 {
            return None;
        }
        for j in 0..dim {
            if pivot != col {
                work.swap(col * dim + j, pivot * dim + j);
                inverse.swap(col * dim + j, pivot * dim + j);
            }
        }
        let scale = 1.0 / work[col * dim + col];
        for entry in &mut work[col * dim..(col + 1) * dim] {
            *entry *= scale;
        }
        for entry in &mut inverse[col * dim..(col + 1) * dim] {
            *entry *= scale;
        }
        for row in 0..dim {
            if row == col {
                continue;
            }
            let factor = work[row * dim + col];
            if factor == 0.0 {
                continue;
            }
            for j in 0..dim {
                work[row * dim + j] -= factor * work[col * dim + j];
                inverse[row * dim + j] -= factor * inverse[col * dim + j];
            }
        }
    }
    Some(inverse)
}
