//! Generating-sequence weight profiles for regular and lower-triangular LDLCs.

// Degree indices are converted to `f64` for analytic weight formulas.
#![allow(clippy::as_conversions, clippy::cast_precision_loss)]

use crate::ConfigError;

/// Generating-sequence magnitude profile `(h_0, h_1, ..., h_{d-1})` assigned to
/// the `d` non-zero entries of each LDLC parity-check row (before random signs).
///
/// By convention `h_0` carries the largest weight (`1.0` for normalized
/// unit-diagonal triangular ensembles).
#[derive(Debug, Clone, PartialEq)]
pub enum WeightProfile {
    /// Sommer–Feder–Shalvi sequence `(1.0, 1/sqrt(d), ..., 1/sqrt(d))`.
    OneAndInvSqrtD,
    /// Power-law sequence `h_k = (k + 1)^(-exponent)` for `k = 0..d`.
    PowerLaw {
        /// Finite, non-negative decay exponent.
        exponent: f64,
    },
    /// Caller-supplied sequence of strictly positive finite weights.
    Custom(Box<[f64]>),
}

impl WeightProfile {
    /// Resolve concrete row weights for check degree `degree` (`>= 1`).
    ///
    /// # Errors
    ///
    /// - [`ConfigError::Degenerate`] if `degree == 0`.
    /// - [`ConfigError::InvalidDegree`] if `Self::Custom` length does not equal `degree`.
    /// - [`ConfigError::InvalidWeight`] if any weight or power-law exponent is non-finite or non-positive/negative.
    pub fn resolve(&self, degree: usize) -> Result<Box<[f64]>, ConfigError> {
        if degree == 0 {
            return Err(ConfigError::Degenerate);
        }
        match self {
            Self::OneAndInvSqrtD => {
                let mut out = Vec::with_capacity(degree);
                out.push(1.0);
                if degree > 1 {
                    let tail = 1.0 / (degree as f64).sqrt();
                    out.resize(degree, tail);
                }
                Ok(out.into_boxed_slice())
            }
            Self::PowerLaw { exponent } => {
                if !exponent.is_finite() || *exponent < 0.0 {
                    return Err(ConfigError::InvalidWeight);
                }
                let mut out = Vec::with_capacity(degree);
                for k in 0..degree {
                    let w = ((k + 1) as f64).powf(-*exponent);
                    if !w.is_finite() || w <= 0.0 {
                        return Err(ConfigError::InvalidWeight);
                    }
                    out.push(w);
                }
                Ok(out.into_boxed_slice())
            }
            Self::Custom(weights) => {
                if weights.len() != degree {
                    return Err(ConfigError::InvalidDegree {
                        degree: weights.len(),
                        max: degree,
                    });
                }
                for &w in weights {
                    if !w.is_finite() || w <= 0.0 {
                        return Err(ConfigError::InvalidWeight);
                    }
                }
                Ok(weights.clone())
            }
        }
    }
}
