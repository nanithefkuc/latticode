//! Construction A: the `[n, k]` binary code lifted to the lattice
//! `Λ = 2·Z^n + lift(C)`.
//!
//! The generator half comes from `lattica` (`construction_a_basis`, the HNF of
//! the stacked generator over `2·I`); the decode half comes from
//! `lattica-engine` (`ConstructionA<C>` through [`lattica_engine::CodeMembership`],
//! soft costs, maximum-likelihood whenever the code's strategy is). All
//! structural invariants (basis, Gram matrix, covolume, minimum norm) are
//! derived from exact `lattica` computations rather than stored constants.

// Dimensions convert to `f64` only on the reporting path `rate()`.
#![allow(clippy::as_conversions, clippy::cast_precision_loss)]

use lattica::basis::{Basis, Gram};
use lattica::construct::construction_a_basis;
use lattica::int::{IntMatrix, MAX_DIM};
use lattica_engine::ConstructionA;

use crate::ConfigError;
use crate::family::BinaryCode;

/// The Construction A lattice of a binary code.
///
/// Unscaled (`Λ ⊆ Z^n`), so the minimum squared norm is `min(4, d)` and the
/// covolume is `2^(n−k)`; classical unimodular rescalings divide by `√2` where
/// desired.
///
/// # Examples
///
/// ```
/// use latticode::{BinaryCode, LatticeA};
///
/// // Construction A of the [8, 4, 4] extended Hamming code.
/// let lattice = LatticeA::new(BinaryCode::extended_hamming(3).unwrap()).unwrap();
///
/// // Unscaled: covolume 2^4, minimum squared norm min(4, 4) = 4.
/// assert_eq!(lattice.covolume().unwrap(), 16);
/// assert_eq!(lattice.minimum_norm_sq().unwrap(), 4);
/// ```
#[derive(Debug, Clone)]
pub struct LatticeA {
    lattice: ConstructionA<BinaryCode>,
    basis: Basis<i64>,
    gram: Gram<i64>,
}

impl LatticeA {
    /// Lifts a binary code to its Construction A lattice.
    ///
    /// # Errors
    ///
    /// [`ConfigError::ParameterTooLarge`] if `n + k` exceeds
    /// [`lattica::int::MAX_DIM`] (required by HNF of the stacked matrix
    /// `[G; 2·I]`), and [`ConfigError::Lattice`] if the underlying lattice
    /// layers reject the construction.
    pub fn new(code: BinaryCode) -> Result<Self, ConfigError> {
        let stacked_rows = code.length().saturating_add(code.dimension());
        if stacked_rows > MAX_DIM {
            return Err(ConfigError::ParameterTooLarge {
                value: stacked_rows,
                max: MAX_DIM,
            });
        }
        let basis = Self::compute_basis(&code)?;
        let gram = basis
            .gram()
            .map_err(|err| ConfigError::Lattice(lattica::error::LatticeError::from(err)))?;
        let lattice = ConstructionA::new(code).map_err(ConfigError::Lattice)?;
        Ok(Self {
            lattice,
            basis,
            gram,
        })
    }

    /// The code this lattice was built from.
    #[must_use]
    pub fn code(&self) -> &BinaryCode {
        self.lattice.code()
    }

    /// The engine's decode view of this lattice — a `Quantizer`.
    ///
    /// Maximum-likelihood whenever the code's strategy is exhaustive; see
    /// [`BinaryCode::is_maximum_likelihood`].
    #[must_use]
    pub fn quantizer(&self) -> &ConstructionA<BinaryCode> {
        &self.lattice
    }

    /// Whether the decode path provably minimizes cost — the label the
    /// engine's seam contract requires.
    #[must_use]
    pub fn is_maximum_likelihood(&self) -> bool {
        self.code().is_maximum_likelihood()
    }

    /// The exact ambient integer basis computed by `lattica` from the stacked
    /// generator.
    #[must_use]
    pub fn basis(&self) -> &Basis<i64> {
        &self.basis
    }

    /// The lattice's Gram matrix, computed by `lattica` from the stacked
    /// generator.
    #[must_use]
    pub fn gram(&self) -> &Gram<i64> {
        &self.gram
    }

    /// The code rate in bits per dimension, `k / n`.
    #[must_use]
    pub fn rate(&self) -> f64 {
        self.code().dimension() as f64 / self.code().length() as f64
    }

    /// The covolume `2^(n−k)`, from the engine's exact computation.
    ///
    /// # Errors
    ///
    /// [`ConfigError::Lattice`] when `2^(n−k)` overflows `u128` (`n − k ≥ 128`).
    pub fn covolume(&self) -> Result<u128, ConfigError> {
        self.lattice.covolume().map_err(ConfigError::Lattice)
    }

    /// The minimum squared norm, from `lattica`'s exact census after LLL
    /// reduction.
    ///
    /// # Errors
    ///
    /// [`CodecError::Enumeration`](crate::CodecError::Enumeration) if the
    /// census exhausts its node budget or overflows.
    pub fn minimum_norm_sq(&self) -> Result<i64, crate::CodecError> {
        Ok(crate::account::lll_reduced_min_norm_sq(&self.gram)?.unwrap_or(0))
    }

    /// Consumes this Construction A wrapper into its engine quantizer and
    /// exact ambient basis.
    pub(crate) fn into_parts(self) -> (ConstructionA<BinaryCode>, Basis<i64>) {
        (self.lattice, self.basis)
    }

    /// The integer basis matrix for `lattica`'s construction.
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
        construction_a_basis(2, &generator).map_err(ConfigError::Lattice)
    }
}

impl lattica_engine::Quantizer for LatticeA {
    fn dim(&self) -> usize {
        self.lattice.dim()
    }

    fn scale(&self) -> i64 {
        self.lattice.scale()
    }

    fn nearest(
        &self,
        x: &[f64],
        out: &mut [i64],
        scratch: &mut lattica_engine::Scratch,
    ) -> Result<(), lattica_engine::DecodeError> {
        self.lattice.nearest(x, out, scratch)
    }

    fn nearest_batch(
        &self,
        points: &[f64],
        out: &mut [i64],
        scratch: &mut lattica_engine::Scratch,
    ) -> Result<(), lattica_engine::DecodeError> {
        self.lattice.nearest_batch(points, out, scratch)
    }
}
