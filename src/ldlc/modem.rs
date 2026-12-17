//! Nested unit-lower-triangular hypercube shaping, recursive `PinnedZero` tail
//! dithering, MMSE scaling, and symbol extraction for LDLC modems.

// Per-coordinate integer constellation sizes convert cleanly to `f64`.
#![allow(clippy::as_conversions, clippy::cast_precision_loss)]

use bp_engine::DecodeError as BpDecodeError;
use bp_engine::continuous::MixtureConfig;
use fgraph::EdgeId;

use super::decode::{DecodeReport, LdlcDecoder, LdlcWorkspace, Schedule};
use super::lattice::TriangularLdlc;
use crate::{CodecError, ConfigError, DitherStream};

#[inline]
fn row_sum_edge(
    graph: &fgraph::topology::TannerGraph,
    weights: &[f64],
    row: usize,
    vec: &[f64],
) -> f64 {
    let row_u32 = u32::try_from(row).expect("row < dim fits u32");
    let range = graph.check_edge_range(row_u32).expect("non-empty tri row");
    let mut sum = 0.0_f64;
    for (edge_idx, &w) in weights
        .iter()
        .enumerate()
        .take(range.end - 1)
        .skip(range.start)
    {
        let edge = EdgeId::new(u32::try_from(edge_idx).expect("edge fits u32"));
        let col = graph.edge_variable(edge).expect("validated edge") as usize;
        sum += w * vec[col];
    }
    sum
}

/// Per-coordinate shaping / constraint behavior in [`LdlcModem`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoordinateSpec {
    /// Carries integer information `b_i ∈ 0..L_i` (`L_i >= 2`) shaped modulo `L_i`.
    Modulo(i64),
    /// Fixed zero symbol (`b_i = 0`) shaped into `[-1/2, 1/2)` modulo `1`.
    ShapedZero,
    /// Fixed linear constraint `(H · λ)_i = 0` with no modulo wrap (decoded via `CheckEnvelope::Localized`).
    PinnedZero,
}

impl CoordinateSpec {
    #[inline]
    fn width(self) -> Option<i64> {
        match self {
            Self::Modulo(l) => Some(l),
            Self::ShapedZero => Some(1),
            Self::PinnedZero => None,
        }
    }
}

/// Reusable scratch buffers for [`LdlcModem`] zero-allocation steady-state operations.
#[derive(Debug, Clone)]
pub struct LdlcScratch {
    dim: usize,
    lambda: Vec<f64>,
    zeros: Vec<f64>,
    obs: Vec<f64>,
    decoded_x: Vec<f64>,
}

impl LdlcScratch {
    /// Allocate modem scratch buffers sized for ambient dimension `dim`.
    #[must_use]
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            lambda: vec![0.0; dim],
            zeros: vec![0.0; dim],
            obs: vec![0.0; dim],
            decoded_x: vec![0.0; dim],
        }
    }

    /// Configured dimension `dim`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }
}

/// Shaped nested-lattice modem built on a [`TriangularLdlc`] parity-check matrix.
///
/// Transmits real points `x_tx = λ - d ∈ [-L_i/2, L_i/2)` on shaped rows so that
/// `(H · λ)_i ≡ b_i (mod L_i)` in `O(d·n)` without matrix inversion.
#[derive(Debug, Clone, PartialEq)]
pub struct LdlcModem {
    lattice: TriangularLdlc,
    specs: Box<[CoordinateSpec]>,
    pinned_flags: Box<[bool]>,
}

impl LdlcModem {
    /// Construct a uniform rate-`log2(modulus)` cubic-shaping modem across all `n` coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::UnsupportedModulus`] if `modulus < 2`.
    pub fn uniform(lattice: TriangularLdlc, modulus: i64) -> Result<Self, ConfigError> {
        if modulus < 2 {
            return Err(ConfigError::UnsupportedModulus { modulus });
        }
        let dim = lattice.dim();
        let specs = vec![CoordinateSpec::Modulo(modulus); dim];
        Self::with_specs(lattice, specs)
    }

    /// Construct a modem with per-coordinate shaping specifications (`specs.len() == n`).
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::DimensionMismatch`] if `specs.len() != lattice.dim()` or
    /// [`ConfigError::UnsupportedModulus`] if any `Modulo(L)` has `L < 2`.
    pub fn with_specs(
        lattice: TriangularLdlc,
        specs: impl Into<Box<[CoordinateSpec]>>,
    ) -> Result<Self, ConfigError> {
        let specs: Box<[CoordinateSpec]> = specs.into();
        if specs.len() != lattice.dim() {
            return Err(ConfigError::DimensionMismatch {
                expected: lattice.dim(),
                got: specs.len(),
            });
        }
        let mut pinned_flags = Vec::with_capacity(specs.len());
        for &spec in &specs {
            match spec {
                CoordinateSpec::Modulo(l) => {
                    if l < 2 {
                        return Err(ConfigError::UnsupportedModulus { modulus: l });
                    }
                    pinned_flags.push(false);
                }
                CoordinateSpec::ShapedZero => pinned_flags.push(false),
                CoordinateSpec::PinnedZero => pinned_flags.push(true),
            }
        }
        Ok(Self {
            lattice,
            specs,
            pinned_flags: pinned_flags.into_boxed_slice(),
        })
    }

    /// Construct a uniform `Modulo(modulus)` modem with `pinned_tail` `PinnedZero` rows
    /// at the end (`0..=dim`).
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::UnsupportedModulus`] if `modulus < 2` or
    /// [`ConfigError::ParameterTooLarge`] if `pinned_tail > lattice.dim()`.
    pub fn with_pinned_tail(
        lattice: TriangularLdlc,
        modulus: i64,
        pinned_tail: usize,
    ) -> Result<Self, ConfigError> {
        let dim = lattice.dim();
        if pinned_tail > dim {
            return Err(ConfigError::ParameterTooLarge {
                value: pinned_tail,
                max: dim,
            });
        }
        if modulus < 2 {
            return Err(ConfigError::UnsupportedModulus { modulus });
        }
        let mut specs = Vec::with_capacity(dim);
        specs.resize(dim - pinned_tail, CoordinateSpec::Modulo(modulus));
        specs.resize(dim, CoordinateSpec::PinnedZero);
        Self::with_specs(lattice, specs)
    }

    /// Borrow the underlying [`TriangularLdlc`] lattice.
    #[must_use]
    pub const fn lattice(&self) -> &TriangularLdlc {
        &self.lattice
    }

    /// Per-coordinate specifications.
    #[must_use]
    pub fn specs(&self) -> &[CoordinateSpec] {
        &self.specs
    }

    /// Ambient dimension `n`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.lattice.dim()
    }

    /// Transmission information rate in bits per channel use: `(1/n) · sum_{Modulo(L)} log2(L)`.
    #[must_use]
    pub fn rate(&self) -> f64 {
        let sum: f64 = self
            .specs
            .iter()
            .filter_map(|&s| match s {
                CoordinateSpec::Modulo(l) => Some((l as f64).log2()),
                CoordinateSpec::ShapedZero | CoordinateSpec::PinnedZero => None,
            })
            .sum();
        sum / (self.dim() as f64)
    }

    /// Exact analytical average transmitted power per coordinate `P = (1/n) sum L_i^2 / 12`.
    ///
    /// Returns `None` when any coordinate uses `CoordinateSpec::PinnedZero`, whose
    /// recursive parity constraint induces graph-dependent tail variance below `P`.
    #[must_use]
    pub fn average_power(&self) -> Option<f64> {
        let mut sum = 0.0_f64;
        for &spec in &self.specs {
            let l = spec.width()? as f64;
            sum += (l * l) / 12.0;
        }
        Some(sum / (self.dim() as f64))
    }

    /// Compute `(alpha_mmse, sigma_eff_sq)` for scalar MMSE scaling when all shaped
    /// (`Modulo`/`ShapedZero`) rows share a common width `L` (including when followed
    /// by `PinnedZero` tail checks, where recursive tail dither cancels MMSE self-noise).
    ///
    /// Returns `Ok(None)` if no shaped rows exist or widths vary across coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::InvalidVariance`] if `sigma_sq` is non-finite or `<= 0.0`.
    pub fn mmse_parameters(&self, sigma_sq: f64) -> Result<Option<(f64, f64)>, CodecError> {
        if !sigma_sq.is_finite() || sigma_sq <= 0.0 {
            return Err(CodecError::InvalidVariance { sigma_sq });
        }
        let mut common_l: Option<i64> = None;
        for &spec in &self.specs {
            if let Some(l) = spec.width() {
                match common_l {
                    None => common_l = Some(l),
                    Some(prev) if prev != l => return Ok(None),
                    Some(_) => {}
                }
            }
        }
        Ok(common_l.map(|l| {
            let lf = l as f64;
            let p = (lf * lf) / 12.0;
            let alpha = p / (p + sigma_sq);
            let sigma_eff_sq = (p * sigma_sq) / (p + sigma_sq);
            (alpha, sigma_eff_sq)
        }))
    }

    /// Allocate matching scratch storage for [`LdlcModem`] encode/decode paths.
    #[must_use]
    pub fn scratch(&self) -> LdlcScratch {
        LdlcScratch::new(self.dim())
    }

    /// Fill `out_dither` from `stream` (`L_i · (u_i - 0.5)`) on `Modulo`/`ShapedZero`
    /// rows and the recursive parity dither `d_i = -sum_{j<i} H_{ij} d_j` on
    /// `PinnedZero` rows.
    ///
    /// Updates `stream` and `out_dither` only after length validation passes.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::LengthMismatch`] if `out_dither.len() != dim` or
    /// `scratch.dim() != dim`.
    pub fn dither_into(
        &self,
        stream: &mut DitherStream,
        out_dither: &mut [f64],
        scratch: &mut LdlcScratch,
    ) -> Result<(), CodecError> {
        let dim = self.dim();
        if out_dither.len() != dim {
            return Err(CodecError::LengthMismatch {
                expected: dim,
                got: out_dither.len(),
            });
        }
        if scratch.dim() != dim {
            return Err(CodecError::LengthMismatch {
                expected: dim,
                got: scratch.dim(),
            });
        }
        let graph = self.lattice.graph();
        let weights = self.lattice.edge_weights();

        for i in 0..dim {
            if let Some(l) = self.specs[i].width() {
                let u = stream.next_unit();
                out_dither[i] = (l as f64) * (u - 0.5);
            } else {
                let sum = row_sum_edge(graph, weights, i, out_dither);
                out_dither[i] = (-sum) + 0.0;
            }
        }
        Ok(())
    }

    /// Encode undithered integer message symbols into shaped real channel vector `out_tx`.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::LengthMismatch`] or [`CodecError::ResidueOutOfRange`].
    pub fn encode_into(
        &self,
        symbols: &[i64],
        out_tx: &mut [f64],
        scratch: &mut LdlcScratch,
    ) -> Result<(), CodecError> {
        self.encode_with_slice(symbols, &scratch.zeros, out_tx, &mut scratch.lambda)
    }

    /// Encode integer message symbols with subtractive dither `dither` into shaped
    /// channel vector `out_tx` (`x_tx = λ - d ∈ [-L_i/2, L_i/2)`).
    ///
    /// Validation errors leave `out_tx` completely untouched.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::LengthMismatch`], [`CodecError::ResidueOutOfRange`], or
    /// [`CodecError::BeliefPropagation`] if `dither` has non-finite values.
    pub fn encode_dithered_into(
        &self,
        symbols: &[i64],
        dither: &[f64],
        out_tx: &mut [f64],
        scratch: &mut LdlcScratch,
    ) -> Result<(), CodecError> {
        self.encode_with_slice(symbols, dither, out_tx, &mut scratch.lambda)
    }

    fn encode_with_slice(
        &self,
        symbols: &[i64],
        dither: &[f64],
        out_tx: &mut [f64],
        lambda: &mut [f64],
    ) -> Result<(), CodecError> {
        let dim = self.dim();
        if symbols.len() != dim {
            return Err(CodecError::LengthMismatch {
                expected: dim,
                got: symbols.len(),
            });
        }
        if dither.len() != dim {
            return Err(CodecError::LengthMismatch {
                expected: dim,
                got: dither.len(),
            });
        }
        if out_tx.len() != dim {
            return Err(CodecError::LengthMismatch {
                expected: dim,
                got: out_tx.len(),
            });
        }
        if lambda.len() != dim {
            return Err(CodecError::LengthMismatch {
                expected: dim,
                got: lambda.len(),
            });
        }

        for (i, (&b_i, &d_i)) in symbols.iter().zip(dither.iter()).enumerate() {
            let modulus = self.specs[i].width().unwrap_or(1);
            if b_i < 0 || b_i >= modulus {
                return Err(CodecError::ResidueOutOfRange {
                    found: b_i,
                    modulus,
                });
            }
            if !d_i.is_finite() {
                return Err(CodecError::BeliefPropagation(
                    BpDecodeError::NumericalFailure { variable: i },
                ));
            }
        }

        let graph = self.lattice.graph();
        let weights = self.lattice.edge_weights();

        for i in 0..dim {
            let sum = row_sum_edge(graph, weights, i, lambda);

            if let Some(l_i64) = self.specs[i].width() {
                let l = l_i64 as f64;
                let base = (symbols[i] as f64) - sum - dither[i];
                let mut k = (base / l + 0.5).floor();
                let mut x = base - l * k;
                let half = 0.5 * l;
                if x >= half {
                    k += 1.0;
                    x = base - l * k;
                } else if x < -half {
                    k -= 1.0;
                    x = base - l * k;
                }
                lambda[i] = x + dither[i];
                out_tx[i] = x;
            } else {
                let lam = -sum;
                lambda[i] = lam;
                out_tx[i] = lam - dither[i];
            }
        }
        Ok(())
    }

    /// Recover symbol vector `out_symbols = (round_away(H · lambda_hat)) mod L_i`
    /// with zero heap allocation.
    ///
    /// Validation errors leave `out_symbols` untouched.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::LengthMismatch`] or [`CodecError::BeliefPropagation`] if
    /// `lambda_hat` contains non-finite values or overflows `i64`.
    pub fn extract_symbols_into(
        &self,
        lambda_hat: &[f64],
        out_symbols: &mut [i64],
    ) -> Result<(), CodecError> {
        let dim = self.dim();
        if lambda_hat.len() != dim {
            return Err(CodecError::LengthMismatch {
                expected: dim,
                got: lambda_hat.len(),
            });
        }
        if out_symbols.len() != dim {
            return Err(CodecError::LengthMismatch {
                expected: dim,
                got: out_symbols.len(),
            });
        }
        self.lattice
            .as_lattice()
            .round_integers_into(lambda_hat, out_symbols)?;
        for (slot, &spec) in out_symbols.iter_mut().zip(self.specs.iter()) {
            match spec {
                CoordinateSpec::Modulo(l) => *slot = slot.rem_euclid(l),
                CoordinateSpec::ShapedZero | CoordinateSpec::PinnedZero => *slot = 0,
            }
        }
        Ok(())
    }

    /// Construct a [`LdlcDecoder`] configured for this modem's [`CoordinateSpec`]
    /// (`PinnedZero` rows use non-periodic [`bp_engine::continuous::CheckEnvelope::Localized`]).
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::BeliefPropagationConfig`] if `schedule` is invalid.
    pub fn decoder(
        &self,
        schedule: Schedule,
        max_iterations: u32,
    ) -> Result<LdlcDecoder<'_>, ConfigError> {
        self.decoder_with_config(schedule, max_iterations, MixtureConfig::default())
    }

    /// Construct a [`LdlcDecoder`] with explicit [`MixtureConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::BeliefPropagationConfig`] on invalid schedule or config.
    pub fn decoder_with_config(
        &self,
        schedule: Schedule,
        max_iterations: u32,
        config: MixtureConfig,
    ) -> Result<LdlcDecoder<'_>, ConfigError> {
        LdlcDecoder::new(
            self.lattice.as_lattice(),
            &self.pinned_flags,
            schedule,
            max_iterations,
            config,
        )
    }

    /// Decode undithered received channel vector `received` at noise variance
    /// `sigma_sq` into `out_symbols`.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::LengthMismatch`], [`CodecError::InvalidVariance`], or
    /// [`CodecError::BeliefPropagation`].
    #[allow(clippy::too_many_arguments)]
    pub fn decode_into(
        &self,
        decoder: &LdlcDecoder<'_>,
        received: &[f64],
        sigma_sq: f64,
        mmse: bool,
        workspace: &mut LdlcWorkspace,
        out_symbols: &mut [i64],
        scratch: &mut LdlcScratch,
    ) -> Result<DecodeReport, CodecError> {
        self.decode_with_slice(
            decoder,
            received,
            &scratch.zeros,
            sigma_sq,
            mmse,
            workspace,
            out_symbols,
            &mut scratch.obs,
            &mut scratch.decoded_x,
        )
    }

    /// Decode dithered received vector `received` under noise variance `sigma_sq`,
    /// applying scalar MMSE scaling `(alpha, sigma_eff_sq)` when `mmse` is `true` and
    /// uniform-width MMSE parameters apply, then extracting modulo-`L_i` symbols.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::LengthMismatch`], [`CodecError::InvalidVariance`], or
    /// [`CodecError::BeliefPropagation`].
    #[allow(clippy::too_many_arguments)]
    pub fn decode_dithered_into(
        &self,
        decoder: &LdlcDecoder<'_>,
        received: &[f64],
        dither: &[f64],
        sigma_sq: f64,
        mmse: bool,
        workspace: &mut LdlcWorkspace,
        out_symbols: &mut [i64],
        scratch: &mut LdlcScratch,
    ) -> Result<DecodeReport, CodecError> {
        self.decode_with_slice(
            decoder,
            received,
            dither,
            sigma_sq,
            mmse,
            workspace,
            out_symbols,
            &mut scratch.obs,
            &mut scratch.decoded_x,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_with_slice(
        &self,
        decoder: &LdlcDecoder<'_>,
        received: &[f64],
        dither: &[f64],
        sigma_sq: f64,
        mmse: bool,
        workspace: &mut LdlcWorkspace,
        out_symbols: &mut [i64],
        obs: &mut [f64],
        decoded_x: &mut [f64],
    ) -> Result<DecodeReport, CodecError> {
        let dim = self.dim();
        if decoder.lattice().dim() != dim {
            return Err(CodecError::LengthMismatch {
                expected: dim,
                got: decoder.lattice().dim(),
            });
        }
        if received.len() != dim {
            return Err(CodecError::LengthMismatch {
                expected: dim,
                got: received.len(),
            });
        }
        if dither.len() != dim {
            return Err(CodecError::LengthMismatch {
                expected: dim,
                got: dither.len(),
            });
        }
        if out_symbols.len() != dim {
            return Err(CodecError::LengthMismatch {
                expected: dim,
                got: out_symbols.len(),
            });
        }
        if obs.len() != dim || decoded_x.len() != dim {
            return Err(CodecError::LengthMismatch {
                expected: dim,
                got: obs.len().min(decoded_x.len()),
            });
        }
        if !sigma_sq.is_finite() || sigma_sq <= 0.0 {
            return Err(CodecError::InvalidVariance { sigma_sq });
        }
        for (i, (&y, &d)) in received.iter().zip(dither.iter()).enumerate() {
            if !y.is_finite() || !d.is_finite() {
                return Err(CodecError::BeliefPropagation(
                    BpDecodeError::NumericalFailure { variable: i },
                ));
            }
        }

        let (alpha, sigma_eff_sq) = if mmse {
            self.mmse_parameters(sigma_sq)?.unwrap_or((1.0, sigma_sq))
        } else {
            (1.0, sigma_sq)
        };

        for ((dst, &y), &d) in obs.iter_mut().zip(received.iter()).zip(dither.iter()) {
            *dst = alpha * y + d;
        }

        let report = decoder.decode_into(obs, sigma_eff_sq, workspace, decoded_x)?;
        self.extract_symbols_into(decoded_x, out_symbols)?;
        Ok(report)
    }
}
