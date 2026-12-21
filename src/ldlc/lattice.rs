//! Sparse LDLC parity-check lattices and wire-pinned deterministic ensembles.

// Exact small/medium dimension conversions and `2^x` scaling formulas use controlled `f64` casts.
#![allow(clippy::as_conversions, clippy::cast_precision_loss)]

use core::f64::consts::{E, PI};
use core::num::NonZeroU32;

use bp_engine::DecodeError as BpDecodeError;
use bp_engine::continuous::MixtureConfig;
use fgraph::EdgeId;
use fgraph::generate::{SplitMix64, distinct_offsets, seed_for};
use fgraph::topology::TannerGraph;

use super::decode::{LdlcDecoder, Schedule};
use super::profile::WeightProfile;
use crate::{CodecError, ConfigError};

/// Frozen domain separator for wire-pinned Latin-square LDLC ensembles.
pub const DOMAIN_LDLC_LATIN: u64 = 0x4C44_4C43_4C41_544E;

/// Frozen domain separator for wire-pinned lower-triangular LDLC ensembles.
pub const DOMAIN_LDLC_TRI: u64 = 0x4C44_4C43_5452_4931;

/// Maximum ambient dimension `n` for which exact dense partial-pivoting LU
/// computes `log2(|det(H)|)` automatically when no determinant is supplied.
pub const LU_DET_MAX_DIM: usize = 1024;

/// Minimum pivot magnitude accepted as non-singular in partial-pivoting LU.
const LU_PIVOT_EPS: f64 = 1e-12;

/// Tolerance for checking unit diagonal `+1.0` weights in triangular ensembles.
const UNIT_WEIGHT_TOL: f64 = 1e-12;

#[inline]
fn idx_u32(val: usize) -> u32 {
    u32::try_from(val).expect("validated index fits u32")
}

#[inline]
fn edge_from_idx(idx: usize) -> EdgeId {
    EdgeId::new(u32::try_from(idx).expect("validated edge index fits u32"))
}

#[inline]
fn edge_var(graph: &TannerGraph, edge_idx: usize) -> usize {
    graph
        .edge_variable(edge_from_idx(edge_idx))
        .expect("validated edge") as usize
}

/// Narrow a finite integer-valued `f64` in `i64` range to `i64`.
#[allow(clippy::cast_possible_truncation)]
fn finite_round_to_i64(val: f64, row: usize) -> Result<i64, CodecError> {
    if !val.is_finite() {
        return Err(CodecError::BeliefPropagation(
            BpDecodeError::NumericalFailure { variable: row },
        ));
    }
    let rounded = val.round();
    if rounded < -9_223_372_036_854_775_808.0 || rounded >= 9_223_372_036_854_775_808.0 {
        return Err(CodecError::BeliefPropagation(
            BpDecodeError::NumericalFailure { variable: row },
        ));
    }
    Ok(rounded as i64)
}

#[inline]
fn shuffle_u32(rng: &mut SplitMix64, slice: &mut [u32]) {
    for i in (1..slice.len()).rev() {
        let span = u32::try_from(i + 1).expect("latin/tri dimension fits u32");
        let j = usize::try_from(rng.below(NonZeroU32::new(span).expect("span >= 2")))
            .expect("index fits usize");
        slice.swap(i, j);
    }
}

#[inline]
fn shuffle_f64(rng: &mut SplitMix64, slice: &mut [f64]) {
    for i in (1..slice.len()).rev() {
        let span = u32::try_from(i + 1).expect("degree fits u32");
        let j = usize::try_from(rng.below(NonZeroU32::new(span).expect("span >= 2")))
            .expect("index fits usize");
        slice.swap(i, j);
    }
}

#[inline]
fn random_sign(rng: &mut SplitMix64) -> f64 {
    if rng.below(NonZeroU32::new(2).expect("2 > 0")) == 0 {
        1.0
    } else {
        -1.0
    }
}

fn validate_and_sort_csr(
    dim: usize,
    row_ptr: &[usize],
    col_idx: &[u32],
    weights: &[f64],
) -> Result<(Vec<u32>, Vec<f64>), ConfigError> {
    if dim == 0 {
        return Err(ConfigError::Degenerate);
    }
    if row_ptr.len() != dim + 1 {
        return Err(ConfigError::DimensionMismatch {
            expected: dim + 1,
            got: row_ptr.len(),
        });
    }
    if col_idx.len() != weights.len() {
        return Err(ConfigError::DimensionMismatch {
            expected: col_idx.len(),
            got: weights.len(),
        });
    }
    if row_ptr[0] != 0 || row_ptr[dim] != col_idx.len() {
        return Err(ConfigError::Graph(fgraph::GraphError::CsrRowRangePastEnd {
            row: dim,
            end: row_ptr[dim],
            len: col_idx.len(),
        }));
    }
    let dim_u32 = u32::try_from(dim).map_err(|_| ConfigError::ParameterTooLarge {
        value: dim,
        max: u32::MAX as usize,
    })?;

    let mut sorted_cols = Vec::with_capacity(col_idx.len());
    let mut sorted_weights = Vec::with_capacity(weights.len());
    let mut row_pairs: Vec<(u32, f64)> = Vec::new();

    for row in 0..dim {
        let start = row_ptr[row];
        let end = row_ptr[row + 1];
        if start > end {
            return Err(ConfigError::Graph(fgraph::GraphError::CsrRowRangePastEnd {
                row,
                end: start,
                len: end,
            }));
        }
        if start == end {
            return Err(ConfigError::Graph(fgraph::GraphError::EmptySupport));
        }
        row_pairs.clear();
        for idx in start..end {
            let col = col_idx[idx];
            let w = weights[idx];
            if col >= dim_u32 {
                return Err(ConfigError::Graph(
                    fgraph::GraphError::CsrColumnOutOfRange {
                        row,
                        column: u64::from(col),
                        columns: u64::from(dim_u32),
                    },
                ));
            }
            if !w.is_finite() || w.abs() <= 0.0 {
                return Err(ConfigError::InvalidWeight);
            }
            row_pairs.push((col, w));
        }
        row_pairs.sort_unstable_by_key(|&(c, _)| c);
        for pair in row_pairs.windows(2) {
            if pair[0].0 == pair[1].0 {
                return Err(ConfigError::Graph(fgraph::GraphError::DuplicateVariable {
                    var: u64::from(pair[0].0),
                }));
            }
        }
        for &(col, w) in &row_pairs {
            sorted_cols.push(col);
            sorted_weights.push(w);
        }
    }

    Ok((sorted_cols, sorted_weights))
}

fn compute_lu_log2_abs_det(
    dim: usize,
    graph: &TannerGraph,
    edge_weights: &[f64],
) -> Result<f64, ConfigError> {
    let mut dense = vec![0.0_f64; dim * dim];
    for row in 0..dim {
        let row_u32 = u32::try_from(row).expect("row <= LU_DET_MAX_DIM fits u32");
        if let Some(range) = graph.check_edge_range(row_u32) {
            for edge_idx in range {
                let edge = EdgeId::new(u32::try_from(edge_idx).expect("edge fits u32"));
                let col = graph.edge_variable(edge).expect("validated edge") as usize;
                dense[row * dim + col] = edge_weights[edge_idx];
            }
        }
    }

    let mut log2_det = 0.0_f64;
    for k in 0..dim {
        let mut pivot_row = k;
        let mut pivot_abs = dense[k * dim + k].abs();
        for r in (k + 1)..dim {
            let abs_val = dense[r * dim + k].abs();
            if abs_val > pivot_abs {
                pivot_abs = abs_val;
                pivot_row = r;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs <= LU_PIVOT_EPS {
            return Err(ConfigError::SingularParityCheck);
        }
        if pivot_row != k {
            for c in k..dim {
                dense.swap(k * dim + c, pivot_row * dim + c);
            }
        }
        let pivot = dense[k * dim + k];
        log2_det += pivot_abs.log2();
        for r in (k + 1)..dim {
            let factor = dense[r * dim + k] / pivot;
            if factor.abs() <= 0.0 {
                continue;
            }
            for c in (k + 1)..dim {
                dense[r * dim + c] -= factor * dense[k * dim + c];
            }
        }
    }
    if !log2_det.is_finite() {
        return Err(ConfigError::SingularParityCheck);
    }
    Ok(log2_det + 0.0)
}

/// Real sparse-graph low-density lattice `Λ(H) = { x ∈ R^n : H·x ∈ Z^n }`.
///
/// The parity-check topology is stored in [`TannerGraph`] canonical check-row
/// order aligned 1-to-1 with finite nonzero edge weights `H[row, col]`.
#[derive(Debug, Clone, PartialEq)]
pub struct LdlcLattice {
    dim: usize,
    graph: TannerGraph,
    edge_weights: Box<[f64]>,
    log2_abs_det: Option<f64>,
}

impl LdlcLattice {
    /// Construct an [`LdlcLattice`] from parity-check CSR slices.
    ///
    /// Duplicate entries are rejected, per-row entries are sorted ascending by
    /// column index to align with `TannerGraph`, and `log2_abs_det` is computed via
    /// partial-pivoting LU automatically when `None` and `dim <= LU_DET_MAX_DIM`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Degenerate`], [`ConfigError::DimensionMismatch`],
    /// [`ConfigError::InvalidWeight`], [`ConfigError::SingularParityCheck`], or
    /// [`ConfigError::Graph`].
    pub fn from_csr(
        dim: usize,
        row_ptr: &[usize],
        col_idx: &[u32],
        weights: &[f64],
        log2_abs_det: Option<f64>,
    ) -> Result<Self, ConfigError> {
        let (sorted_cols, sorted_weights) = validate_and_sort_csr(dim, row_ptr, col_idx, weights)?;
        if let Some(val) = log2_abs_det
            && !val.is_finite()
        {
            return Err(ConfigError::InvalidWeight);
        }
        let dim_u32 = u32::try_from(dim).map_err(|_| ConfigError::ParameterTooLarge {
            value: dim,
            max: u32::MAX as usize,
        })?;
        let graph = TannerGraph::from_csr(dim_u32, row_ptr, &sorted_cols)?;
        let edge_weights: Box<[f64]> = sorted_weights.into_boxed_slice();
        let computed_det = if let Some(val) = log2_abs_det {
            Some(val + 0.0)
        } else if dim <= LU_DET_MAX_DIM {
            Some(compute_lu_log2_abs_det(dim, &graph, &edge_weights)?)
        } else {
            None
        };
        Ok(Self {
            dim,
            graph,
            edge_weights,
            log2_abs_det: computed_det,
        })
    }

    /// Generate a wire-pinned deterministic Latin-square degree-`degree` LDLC ensemble.
    ///
    /// Every row and every column receives exact degree `degree` using permuted
    /// copies of the resolved `profile` weights with random `±1` signs seeded by
    /// `seed` under [`DOMAIN_LDLC_LATIN`]. When `unit_covolume` is `true`, all
    /// weights are scaled by `|det(H)|^(-1/n)` so `log2(|det(H)|) == 0`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Degenerate`], [`ConfigError::InvalidDegree`],
    /// [`ConfigError::InvalidWeight`], [`ConfigError::SingularParityCheck`], or
    /// [`ConfigError::ParameterTooLarge`] (if `unit_covolume` is requested above
    /// `LU_DET_MAX_DIM`).
    pub fn latin_square(
        dim: usize,
        degree: usize,
        profile: &WeightProfile,
        seed: u64,
        unit_covolume: bool,
    ) -> Result<Self, ConfigError> {
        if dim == 0 {
            return Err(ConfigError::Degenerate);
        }
        if degree == 0 || degree > dim {
            return Err(ConfigError::InvalidDegree { degree, max: dim });
        }
        let dim_u32 = u32::try_from(dim).map_err(|_| ConfigError::ParameterTooLarge {
            value: dim,
            max: u32::MAX as usize,
        })?;
        let dim_nz = NonZeroU32::new(dim_u32).ok_or(ConfigError::Degenerate)?;
        let h_seq = profile.resolve(degree)?;
        let mut rng = SplitMix64::new(seed_for(seed, DOMAIN_LDLC_LATIN));

        let mut perms: Vec<Vec<u32>> = Vec::with_capacity(degree);
        if dim >= 2 * degree.saturating_sub(1) {
            for _ in 0..degree {
                let mut p: Vec<u32> = (0..dim_u32).collect();
                shuffle_u32(&mut rng, &mut p);
                perms.push(p);
            }
            for k in 1..degree {
                for i in 0..dim {
                    let v = perms[k][i];
                    if perms[..k].iter().any(|p| p[i] == v) {
                        let start = rng.below(dim_nz) as usize;
                        let mut swapped = false;
                        for step in 0..dim {
                            let r = (start + step) % dim;
                            if r == i {
                                continue;
                            }
                            let cand = perms[k][r];
                            let ok_for_i = !perms[..k].iter().any(|p| p[i] == cand);
                            let ok_for_r = !perms[..k].iter().any(|p| p[r] == v);
                            if ok_for_i && ok_for_r {
                                perms[k].swap(i, r);
                                swapped = true;
                                break;
                            }
                        }
                        debug_assert!(swapped, "pigeonhole repair guaranteed for n >= 2d - 2");
                    }
                }
            }
        } else {
            let mut row_perm: Vec<u32> = (0..dim_u32).collect();
            let mut col_perm: Vec<u32> = (0..dim_u32).collect();
            shuffle_u32(&mut rng, &mut row_perm);
            shuffle_u32(&mut rng, &mut col_perm);
            for k in 0..degree {
                let mut p = vec![0u32; dim];
                for i in 0..dim {
                    let shift = (row_perm[i] as usize + k) % dim;
                    p[i] = col_perm[shift];
                }
                perms.push(p);
            }
        }

        let nnz = dim
            .checked_mul(degree)
            .ok_or(ConfigError::ParameterTooLarge {
                value: dim,
                max: usize::MAX / degree,
            })?;
        let mut row_ptr = Vec::with_capacity(dim + 1);
        let mut col_idx = Vec::with_capacity(nnz);
        let mut weights = Vec::with_capacity(nnz);
        let mut pairs = Vec::with_capacity(degree);
        row_ptr.push(0);

        for i in 0..dim {
            pairs.clear();
            for (perm, &w) in perms.iter().zip(h_seq.iter()) {
                let sign = random_sign(&mut rng);
                pairs.push((perm[i], sign * w));
            }
            pairs.sort_unstable_by_key(|&(c, _)| c);
            for &(c, w) in &pairs {
                col_idx.push(c);
                weights.push(w);
            }
            row_ptr.push(col_idx.len());
        }

        let lat = Self::from_csr(dim, &row_ptr, &col_idx, &weights, None)?;
        if unit_covolume {
            lat.with_unit_covolume()
        } else {
            Ok(lat)
        }
    }

    /// Rescale all parity-check weights by `|det(H)|^(-1/n)` so the lattice has
    /// exact unit covolume (`V = 1`, `log2_covolume = 0`).
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::ParameterTooLarge`] if `log2_abs_det` is unavailable
    /// (dimension above `LU_DET_MAX_DIM` without supplied determinant) or
    /// [`ConfigError::InvalidWeight`] if the rescaled weights overflow/underflow.
    pub fn with_unit_covolume(mut self) -> Result<Self, ConfigError> {
        let Some(log2_det) = self.log2_abs_det else {
            return Err(ConfigError::ParameterTooLarge {
                value: self.dim,
                max: LU_DET_MAX_DIM,
            });
        };
        let scale = 2.0_f64.powf(-log2_det / (self.dim as f64));
        if !scale.is_finite() || scale <= 0.0 {
            return Err(ConfigError::InvalidWeight);
        }
        for w in &mut self.edge_weights {
            let scaled = *w * scale;
            if !scaled.is_finite() || scaled.abs() <= 0.0 {
                return Err(ConfigError::InvalidWeight);
            }
            *w = scaled;
        }
        self.log2_abs_det = Some(0.0);
        Ok(self)
    }

    /// Ambient lattice dimension `n`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Borrow the bidirectional parity-check [`TannerGraph`].
    #[must_use]
    pub const fn graph(&self) -> &TannerGraph {
        &self.graph
    }

    /// Borrow the canonical check-row ordered nonzero weights `H[row, col]`.
    #[must_use]
    pub fn edge_weights(&self) -> &[f64] {
        &self.edge_weights
    }

    /// Binary log of `|det(H)|`, if known or computed via LU.
    #[must_use]
    pub const fn log2_abs_det(&self) -> Option<f64> {
        self.log2_abs_det
    }

    /// Binary log of the lattice fundamental covolume `log2 V(Λ) = -log2 |det(H)|`.
    #[must_use]
    pub fn log2_covolume(&self) -> Option<f64> {
        self.log2_abs_det.map(|v| (-v) + 0.0)
    }

    /// Unshaped Poltyrev critical noise variance `sigma_Poltyrev^2 = V^(2/n) / (2πe)`.
    #[must_use]
    pub fn poltyrev_sigma_sq(&self) -> Option<f64> {
        self.log2_covolume().map(|log2_v| {
            let v_term = 2.0_f64.powf(2.0 * log2_v / (self.dim as f64));
            v_term / (2.0 * PI * E)
        })
    }

    /// Linear volume-to-noise ratio `VNR(sigma_sq) = sigma_Poltyrev^2 / sigma_sq`.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::InvalidVariance`] if `sigma_sq` is non-finite or `<= 0.0`.
    pub fn vnr(&self, sigma_sq: f64) -> Result<Option<f64>, CodecError> {
        if !sigma_sq.is_finite() || sigma_sq <= 0.0 {
            return Err(CodecError::InvalidVariance { sigma_sq });
        }
        Ok(self.poltyrev_sigma_sq().map(|poltyrev| poltyrev / sigma_sq))
    }

    /// Volume-to-noise ratio in decibels, `10 * log10(VNR)`.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::InvalidVariance`] if `sigma_sq` is non-finite or `<= 0.0`.
    pub fn vnr_db(&self, sigma_sq: f64) -> Result<Option<f64>, CodecError> {
        Ok(self.vnr(sigma_sq)?.map(|ratio| 10.0 * ratio.log10()))
    }

    /// Compute the real syndrome vector `out_hx = H · x` without heap allocation.
    ///
    /// Validation errors leave `out_hx` untouched.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::LengthMismatch`] on mismatched slices or
    /// [`CodecError::BeliefPropagation`] if any entry in `x` is non-finite.
    pub fn eval_checks_into(&self, x: &[f64], out_hx: &mut [f64]) -> Result<(), CodecError> {
        if x.len() != self.dim {
            return Err(CodecError::LengthMismatch {
                expected: self.dim,
                got: x.len(),
            });
        }
        if out_hx.len() != self.dim {
            return Err(CodecError::LengthMismatch {
                expected: self.dim,
                got: out_hx.len(),
            });
        }
        for (variable, &val) in x.iter().enumerate() {
            if !val.is_finite() {
                return Err(CodecError::BeliefPropagation(
                    BpDecodeError::NumericalFailure { variable },
                ));
            }
        }
        for (row, slot) in out_hx.iter_mut().enumerate() {
            *slot = self.row_dot(row, x);
        }
        Ok(())
    }

    #[inline]
    fn row_dot(&self, row: usize, x: &[f64]) -> f64 {
        let mut acc = 0.0_f64;
        if let Some(range) = self.graph.check_edge_range(idx_u32(row)) {
            for edge_idx in range {
                let col = edge_var(&self.graph, edge_idx);
                acc += self.edge_weights[edge_idx] * x[col];
            }
        }
        acc
    }

    /// Compute `out_b = round_away(H · x)` cleanly with no heap allocation.
    ///
    /// Validation errors leave `out_b` completely untouched.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::LengthMismatch`] or [`CodecError::BeliefPropagation`] on
    /// non-finite/out-of-`i64`-range residuals.
    pub fn round_integers_into(&self, x: &[f64], out_b: &mut [i64]) -> Result<(), CodecError> {
        if x.len() != self.dim {
            return Err(CodecError::LengthMismatch {
                expected: self.dim,
                got: x.len(),
            });
        }
        if out_b.len() != self.dim {
            return Err(CodecError::LengthMismatch {
                expected: self.dim,
                got: out_b.len(),
            });
        }
        for (variable, &val) in x.iter().enumerate() {
            if !val.is_finite() {
                return Err(CodecError::BeliefPropagation(
                    BpDecodeError::NumericalFailure { variable },
                ));
            }
        }
        match self.dim {
            0..=64 => self.round_integers_staged::<64>(x, out_b),
            65..=256 => self.round_integers_staged::<256>(x, out_b),
            257..=1024 => self.round_integers_staged::<1024>(x, out_b),
            _ => {
                // Zero-allocation transactional fallback above the stack staging limit.
                for row in 0..self.dim {
                    let _ = finite_round_to_i64(self.row_dot(row, x), row)?;
                }
                for (row, dst) in out_b.iter_mut().enumerate() {
                    *dst = finite_round_to_i64(self.row_dot(row, x), row)?;
                }
                Ok(())
            }
        }
    }

    fn round_integers_staged<const N: usize>(
        &self,
        x: &[f64],
        out_b: &mut [i64],
    ) -> Result<(), CodecError> {
        let mut staged = [0i64; N];
        for (row, slot) in staged[..self.dim].iter_mut().enumerate() {
            *slot = finite_round_to_i64(self.row_dot(row, x), row)?;
        }
        out_b.copy_from_slice(&staged[..self.dim]);
        Ok(())
    }

    /// Construct a default unpinned continuous belief-propagation decoder over
    /// all periodic parity checks.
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

    /// Construct an unpinned continuous belief-propagation decoder with explicit
    /// Gaussian-mixture accuracy and early-termination parameters.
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
        let pinned = vec![false; self.dim];
        LdlcDecoder::new(self, &pinned, schedule, max_iterations, config)
    }
}

/// Unit-diagonal lower-triangular sparse LDLC (`H_{ii} = +1`, `H_{ij} = 0` for `j > i`).
///
/// Guarantees `det(H) = 1`, exact unit covolume `V(Λ) = 1` in `O(1)`, and `O(d·n)`
/// exact forward-substitution encoding and shaping via [`super::modem::LdlcModem`].
#[derive(Debug, Clone, PartialEq)]
pub struct TriangularLdlc {
    lattice: LdlcLattice,
}

impl TriangularLdlc {
    /// Construct a [`TriangularLdlc`] from validated CSR lower-triangular slices
    /// (`col <= row` for every entry, with `H[row, row] = +1.0` present on every row).
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::NotLowerTriangular`], [`ConfigError::InvalidWeight`],
    /// or underlying graph construction errors without running LU decomposition.
    pub fn from_lower_csr(
        dim: usize,
        row_ptr: &[usize],
        col_idx: &[u32],
        weights: &[f64],
    ) -> Result<Self, ConfigError> {
        let (sorted_cols, sorted_weights) = validate_and_sort_csr(dim, row_ptr, col_idx, weights)?;
        for row in 0..dim {
            let start = row_ptr[row];
            let end = row_ptr[row + 1];
            let last_col = sorted_cols[end - 1] as usize;
            if last_col > row {
                return Err(ConfigError::NotLowerTriangular);
            }
            if last_col != row || (sorted_weights[end - 1] - 1.0).abs() > UNIT_WEIGHT_TOL {
                return Err(ConfigError::InvalidWeight);
            }
            let _ = start;
        }
        let lattice =
            LdlcLattice::from_csr(dim, row_ptr, &sorted_cols, &sorted_weights, Some(0.0))?;
        Ok(Self { lattice })
    }

    /// Generate a wire-pinned deterministic unit lower-triangular expander LDLC
    /// (`DOMAIN_LDLC_TRI`, unit positive diagonal `H_{ii} = +1`).
    ///
    /// Row `i` receives `r_i = min(i, degree - 1)` distinct off-diagonal columns `j < i`
    /// drawn uniformly without replacement from open columns whose off-diagonal
    /// column degree is `< 2 * (degree - 1)` (provably deadlock-free for all `n, d >= 1`),
    /// weighted by a permuted copy of `profile[1..=r_i]` with random `±1` signs.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Degenerate`], [`ConfigError::InvalidDegree`], or
    /// [`ConfigError::InvalidWeight`] (when `profile[0] != 1.0`).
    pub fn seeded(
        dim: usize,
        degree: usize,
        profile: &WeightProfile,
        seed: u64,
    ) -> Result<Self, ConfigError> {
        if dim == 0 {
            return Err(ConfigError::Degenerate);
        }
        if degree == 0 || degree > dim {
            return Err(ConfigError::InvalidDegree { degree, max: dim });
        }
        let dim_u32 = u32::try_from(dim).map_err(|_| ConfigError::ParameterTooLarge {
            value: dim,
            max: u32::MAX as usize,
        })?;
        let h_seq = profile.resolve(degree)?;
        if (h_seq[0] - 1.0).abs() > UNIT_WEIGHT_TOL {
            return Err(ConfigError::InvalidWeight);
        }

        if degree == 1 {
            let row_ptr: Vec<usize> = (0..=dim).collect();
            let col_idx: Vec<u32> = (0..dim_u32).collect();
            let weights = vec![1.0_f64; dim];
            return Self::from_lower_csr(dim, &row_ptr, &col_idx, &weights);
        }

        let mut rng = SplitMix64::new(seed_for(seed, DOMAIN_LDLC_TRI));
        let cap = 2 * (degree - 1);
        let mut col_off_deg = vec![0usize; dim];
        let mut open_cols: Vec<u32> = Vec::with_capacity(dim);
        let mut picks: Vec<u32> = vec![0u32; degree - 1];
        let mut row_ptr = Vec::with_capacity(dim + 1);
        let mut col_idx = Vec::with_capacity(dim * degree);
        let mut weights = Vec::with_capacity(dim * degree);
        let mut row_pairs: Vec<(u32, f64)> = Vec::with_capacity(degree - 1);
        let mut off_w: Vec<f64> = Vec::with_capacity(degree - 1);

        // Row 0 has diagonal (0, +1.0) only.
        row_ptr.push(0);
        col_idx.push(0);
        weights.push(1.0);
        row_ptr.push(1);

        for row in 1..dim {
            open_cols.push(idx_u32(row - 1));
            let r_i = row.min(degree - 1);
            let open_len_u32 = idx_u32(open_cols.len());
            distinct_offsets(&mut rng, open_len_u32, &mut picks[..r_i])?;

            off_w.clear();
            off_w.extend_from_slice(&h_seq[1..=r_i]);
            shuffle_f64(&mut rng, &mut off_w);

            row_pairs.clear();
            for (k, &pos_u32) in picks[..r_i].iter().enumerate() {
                let col = open_cols[pos_u32 as usize];
                col_off_deg[col as usize] += 1;
                let sign = random_sign(&mut rng);
                row_pairs.push((col, sign * off_w[k]));
            }

            // Retire full columns in descending open-slot order so swap_remove preserves earlier indices.
            picks[..r_i].sort_unstable_by(|a, b| b.cmp(a));
            for &pos_u32 in &picks[..r_i] {
                let col = open_cols[pos_u32 as usize] as usize;
                if col_off_deg[col] >= cap {
                    open_cols.swap_remove(pos_u32 as usize);
                }
            }

            row_pairs.sort_unstable_by_key(|&(c, _)| c);
            for &(c, w) in &row_pairs {
                col_idx.push(c);
                weights.push(w);
            }
            col_idx.push(idx_u32(row));
            weights.push(1.0);
            row_ptr.push(col_idx.len());
        }

        Self::from_lower_csr(dim, &row_ptr, &col_idx, &weights)
    }

    /// Borrow as the general [`LdlcLattice`] view.
    #[must_use]
    pub const fn as_lattice(&self) -> &LdlcLattice {
        &self.lattice
    }

    /// Ambient lattice dimension `n`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.lattice.dim()
    }

    /// Borrow the underlying [`TannerGraph`].
    #[must_use]
    pub const fn graph(&self) -> &TannerGraph {
        self.lattice.graph()
    }

    /// Borrow the edge weights in canonical check-row order.
    #[must_use]
    pub fn edge_weights(&self) -> &[f64] {
        self.lattice.edge_weights()
    }

    /// Encode integer coordinate vector `b ∈ Z^n` directly to `out_x = H^-1 · b`
    /// in `O(d·n)` by forward substitution with zero heap allocation.
    ///
    /// Validation errors leave `out_x` untouched.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::LengthMismatch`] when `b.len() != dim` or `out_x.len() != dim`.
    pub fn encode_lattice_into(&self, b: &[i64], out_x: &mut [f64]) -> Result<(), CodecError> {
        let dim = self.dim();
        if b.len() != dim {
            return Err(CodecError::LengthMismatch {
                expected: dim,
                got: b.len(),
            });
        }
        if out_x.len() != dim {
            return Err(CodecError::LengthMismatch {
                expected: dim,
                got: out_x.len(),
            });
        }
        for i in 0..dim {
            let sum = self.offdiag_dot(i, out_x);
            out_x[i] = (b[i] as f64) - sum;
        }
        Ok(())
    }

    #[inline]
    fn offdiag_dot(&self, row: usize, x: &[f64]) -> f64 {
        let graph = self.lattice.graph();
        let weights = self.lattice.edge_weights();
        let range = graph
            .check_edge_range(idx_u32(row))
            .expect("non-empty tri row");
        let mut sum = 0.0_f64;
        for (edge_idx, &w) in weights
            .iter()
            .enumerate()
            .take(range.end - 1)
            .skip(range.start)
        {
            let col = edge_var(graph, edge_idx);
            sum += w * x[col];
        }
        sum
    }

    /// Construct a default unpinned continuous belief-propagation decoder.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::BeliefPropagationConfig`] if `schedule` is invalid.
    pub fn decoder(
        &self,
        schedule: Schedule,
        max_iterations: u32,
    ) -> Result<LdlcDecoder<'_>, ConfigError> {
        self.lattice.decoder(schedule, max_iterations)
    }

    /// Construct a continuous belief-propagation decoder with explicit mixture parameters.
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
        self.lattice
            .decoder_with_config(schedule, max_iterations, config)
    }
}
