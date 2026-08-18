//! Construction A: the `[n, k]` binary code lifted to the lattice
//! `Λ = 2·Z^n + lift(C)`.
//!
//! The generator half is `lattica`'s (`construction_a_basis`, the HNF of the
//! stacked generator over `2·I`); the decode half is the engine's
//! (`ConstructionA<C>` through this crate's
//! [`CodeMembership`](lattice_engine::CodeMembership)
//! implementation, soft costs, maximum-likelihood whenever the code's
//! strategy is). This type owns only the pairing, the rate accounting, and
//! the identity facts — computed, never stored (charter I10).

// Dimensions and counts narrow into `f64` on reporting paths (rate), on
// values bounded far below 2^53 by the families' constructors.
#![allow(clippy::as_conversions, clippy::cast_precision_loss)]

use lattica::basis::{Basis, Gram};
use lattica::construct::construction_a_basis;
use lattica::int::IntMatrix;
use lattice_engine::ConstructionA;

use crate::ConfigError;
use crate::family::BinaryCode;

/// The Construction A lattice of a binary code.
///
/// Unscaled (`Λ ⊆ Z^n`), so the minimum squared norm is `min(4, d)` and the
/// covolume is `2^(n−k)`; the classical unimodular rescalings are divisions
/// by `√2` applied by whoever needs them, and the identity tests state them
/// as facts about this lattice's Gram matrix.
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
    code: BinaryCode,
    lattice: ConstructionA<BinaryCode>,
    basis: Basis<i64>,
    gram: Gram<i64>,
}

impl LatticeA {
    /// Lifts a binary code to its Construction A lattice.
    ///
    /// # Errors
    ///
    /// [`ConfigError::Lattice`] if the underlying lattice layers reject the
    /// construction (unreachable for the families this crate ships, which
    /// guarantee a nonzero length and modulus two).
    pub fn new(code: BinaryCode) -> Result<Self, ConfigError> {
        let lattice = ConstructionA::new(code.clone()).map_err(ConfigError::Lattice)?;
        let basis = Self::compute_basis(&code)?;
        let gram = basis
            .gram()
            .map_err(|err| ConfigError::Lattice(lattica::error::LatticeError::from(err)))?;
        Ok(Self {
            code,
            lattice,
            basis,
            gram,
        })
    }

    /// The code this lattice was built from.
    #[must_use]
    pub fn code(&self) -> &BinaryCode {
        &self.code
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
        self.code.is_maximum_likelihood()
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
        self.code.dimension() as f64 / self.code.length() as f64
    }

    /// The covolume `2^(n−k)`, from the engine's exact computation.
    ///
    /// # Errors
    ///
    /// [`ConfigError::Lattice`] on `q^n` overflow of `u128` — beyond any
    /// dimension this crate's families reach.
    pub fn covolume(&self) -> Result<u128, ConfigError> {
        self.lattice.covolume().map_err(ConfigError::Lattice)
    }

    /// The minimum squared norm, from `lattica`'s exact census.
    ///
    /// # Errors
    ///
    /// [`CodecError::Decode`](crate::CodecError::Decode) if the census
    /// exhausts its node budget.
    pub fn minimum_norm_sq(&self) -> Result<i64, crate::CodecError> {
        let census = lattica::shortvec::census(&self.gram, lattica::shortvec::DEFAULT_NODE_BUDGET)
            .map_err(crate::CodecError::from)?;
        Ok(census.min_norm_sq.unwrap_or(0))
    }

    /// The lattice's real generator, one basis vector per row, row-major
    /// `n × n`.
    ///
    /// This is the ambient integer basis `lattica` builds for the
    /// construction (`construction_a_basis`), returned as `f64` for the
    /// [`VoronoiCodec`](crate::VoronoiCodec) to lay coset leaders and dither
    /// on. The rows span the same lattice the engine's
    /// [`quantizer`](LatticeA::quantizer) decodes, so a modem built from this
    /// generator and that quantizer agree on coordinates.
    #[must_use]
    pub fn real_generator(&self) -> Vec<f64> {
        let matrix = self.basis.as_matrix();
        let (rows, cols) = (matrix.rows(), matrix.cols());
        let mut out = Vec::with_capacity(rows * cols);
        for i in 0..rows {
            for j in 0..cols {
                out.push(matrix.get(i, j) as f64);
            }
        }
        out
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
