//! Decoder wrapper and reusable Gaussian-mixture workspace for LDLCs.

use core::num::NonZeroU32;

pub use bp_engine::continuous::{CheckEnvelope, Gaussian, MixtureConfig, MixtureView};
use bp_engine::continuous::{Decoder as BpDecoder, LinearPeriodicCheck, Workspace as BpWorkspace};
pub use bp_engine::{DecodeReport, Schedule};

use super::lattice::LdlcLattice;
use crate::{CodecError, ConfigError};

/// Preallocated Gaussian-mixture belief-propagation workspace for [`LdlcDecoder`].
///
/// Once constructed via [`LdlcDecoder::workspace`], steady-state decodes perform
/// zero heap allocations.
#[derive(Debug, Clone)]
pub struct LdlcWorkspace {
    pub(super) inner: BpWorkspace,
}

impl LdlcWorkspace {
    /// Reset all variable/check messages and hard-decision state to initial flat
    /// identities without freeing or reallocating storage.
    pub fn reset(&mut self) {
        self.inner.reset();
    }

    /// Inspect the most recent normalized Gaussian-mixture posterior for `variable`,
    /// if a decode has completed cleanly since the last reset.
    #[must_use]
    pub fn posterior(&self, variable: usize) -> Option<MixtureView<'_>> {
        self.inner.posterior(variable)
    }
}

/// Prepared continuous Gaussian-mixture belief-propagation decoder bound to an [`LdlcLattice`].
#[derive(Debug)]
pub struct LdlcDecoder<'a> {
    lattice: &'a LdlcLattice,
    inner: BpDecoder<'a, LinearPeriodicCheck>,
}

impl<'a> LdlcDecoder<'a> {
    pub(crate) fn new(
        lattice: &'a LdlcLattice,
        pinned_zero: &[bool],
        schedule: Schedule,
        max_iterations: u32,
        config: MixtureConfig,
    ) -> Result<Self, ConfigError> {
        let rule = LinearPeriodicCheck::with_pinned_checks(
            lattice.graph(),
            lattice.edge_weights().into(),
            pinned_zero.into(),
        )
        .map_err(ConfigError::BeliefPropagationConfig)?;
        let inner = BpDecoder::with_config(lattice.graph(), rule, schedule, max_iterations, config)
            .map_err(ConfigError::BeliefPropagationConfig)?;
        Ok(Self { lattice, inner })
    }

    /// Borrow the underlying [`LdlcLattice`].
    #[must_use]
    pub const fn lattice(&self) -> &'a LdlcLattice {
        self.lattice
    }

    /// Active message-passing schedule.
    #[must_use]
    pub const fn schedule(&self) -> Schedule {
        self.inner.schedule()
    }

    /// Replace the active message-passing schedule.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::BeliefPropagationConfig`] if `Schedule::LayeredWindow`
    /// has `span == 0`.
    pub fn set_schedule(&mut self, schedule: Schedule) -> Result<(), ConfigError> {
        self.inner
            .set_schedule(schedule)
            .map_err(ConfigError::BeliefPropagationConfig)
    }

    /// Configured maximum iteration budget.
    #[must_use]
    pub const fn max_iterations(&self) -> u32 {
        self.inner.max_iterations()
    }

    /// Update the maximum iteration budget.
    pub fn set_max_iterations(&mut self, max_iterations: u32) {
        self.inner.set_max_iterations(max_iterations);
    }

    /// Enable or disable early stopping when all checks and step tolerances converge.
    pub fn set_early_termination(&mut self, enabled: bool) {
        self.inner.set_early_termination(enabled);
    }

    /// Set the iteration cadence for evaluating early check satisfaction.
    pub fn set_syndrome_cadence(&mut self, cadence: NonZeroU32) {
        self.inner.set_syndrome_cadence(cadence);
    }

    /// Allocate a [`LdlcWorkspace`] sized for this decoder's graph and mixture configuration.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::BeliefPropagationConfig`] on allocator rejection or
    /// geometry overflow.
    pub fn workspace(&self) -> Result<LdlcWorkspace, ConfigError> {
        let inner = self
            .inner
            .workspace()
            .map_err(ConfigError::BeliefPropagationConfig)?;
        Ok(LdlcWorkspace { inner })
    }

    /// Decode noisy real channel observations `observations` under i.i.d. AWGN
    /// variance `sigma_sq`, writing real lattice estimates `x_hat` into `out`.
    ///
    /// Validation errors leave `workspace` and `out` untouched.
    ///
    /// # Errors
    ///
    /// - [`CodecError::InvalidVariance`] if `sigma_sq` is non-finite or `<= 0.0`.
    /// - [`CodecError::BeliefPropagation`] on mismatched workspace, slice lengths,
    ///   or non-finite observations.
    pub fn decode_into(
        &self,
        observations: &[f64],
        sigma_sq: f64,
        workspace: &mut LdlcWorkspace,
        out: &mut [f64],
    ) -> Result<DecodeReport, CodecError> {
        if !sigma_sq.is_finite() || sigma_sq <= 0.0 {
            return Err(CodecError::InvalidVariance { sigma_sq });
        }
        self.inner
            .decode_into(observations, sigma_sq, &mut workspace.inner, out)
            .map_err(CodecError::BeliefPropagation)
    }

    /// Decode real observations into both real lattice point estimates `out_x`
    /// and rounded integer coordinates `out_b = round_away(H · out_x)`.
    ///
    /// Validation errors leave `out_x` and `out_b` untouched.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::LengthMismatch`], [`CodecError::InvalidVariance`], or
    /// [`CodecError::BeliefPropagation`].
    pub fn decode_integers_into(
        &self,
        observations: &[f64],
        sigma_sq: f64,
        workspace: &mut LdlcWorkspace,
        out_x: &mut [f64],
        out_b: &mut [i64],
    ) -> Result<DecodeReport, CodecError> {
        let dim = self.lattice.dim();
        if out_b.len() != dim {
            return Err(CodecError::LengthMismatch {
                expected: dim,
                got: out_b.len(),
            });
        }
        let report = self.decode_into(observations, sigma_sq, workspace, out_x)?;
        self.lattice.round_integers_into(out_x, out_b)?;
        Ok(report)
    }
}
