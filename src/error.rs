//! The codec error vocabulary.
//!
//! Two enums split configuration errors from runtime failures.
//! [`ConfigError`] is raised at construction when a code family, lattice lift,
//! or modem configuration violates a mathematical or bounded-resource limit.
//! [`CodecError`] is raised during encoding, decoding, dither generation, or
//! gain computation, wrapping upstream errors from [`lattica`] and
//! [`lattica_engine`] without flattening their identity, alongside this
//! crate's message-format, range, and lattice-certification failures.

use core::fmt;

#[cfg(feature = "ldlc")]
use bp_engine::DecodeError as BpDecodeError;
#[cfg(feature = "ldlc")]
use fgraph::GraphError;
use lattica::error::{EnumerationError, LatticeError};
use lattica_engine::DecodeError;

/// A construction-time failure: the configuration cannot describe a valid codec.
///
/// The offending value and the limit it violated travel in the variant, so a
/// caller's error report names the exact defect.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConfigError {
    /// Two parts of a configuration disagree on a dimension.
    DimensionMismatch {
        /// The dimension the rest of the configuration implies.
        expected: usize,
        /// The dimension the offending part supplied.
        got: usize,
    },
    /// A zero length, zero dimension, or rank below the family minimum.
    Degenerate,
    /// A modulus outside the supported set (below 2, or not a power of two).
    UnsupportedModulus {
        /// The offending modulus.
        modulus: i64,
    },
    /// A quantizer output scale that is non-positive, not a power of two, or
    /// inconsistent with the scaled basis denominator.
    UnsupportedScale {
        /// The quantizer's reported output scale.
        scale: i64,
        /// The basis's squared denominator.
        denominator_sq: i64,
    },
    /// An exhaustive maximum-likelihood decoder was requested for a codebook
    /// larger than the fixed ceiling.
    CodebookTooLarge {
        /// The code's codeword count.
        codewords: u128,
        /// The exhaustive strategy's fixed ceiling.
        ceiling: u128,
    },
    /// Exhaustive codeword work (`length * 2^dimension`) exceeds the fixed
    /// exhaustive work budget.
    WorkBudgetTooLarge {
        /// The computed symbol-evaluation work product.
        work: u128,
        /// The fixed exhaustive work ceiling.
        ceiling: u128,
    },
    /// A modem's maximum coset-leader numerator magnitude (`M * S`) exceeds the
    /// supported exact binary64 envelope.
    LeaderBoundExceeded {
        /// The computed `M * S` bound.
        bound: u128,
        /// The supported maximum `M * S`.
        max: u128,
    },
    /// Exact Voronoi shaping requires a maximum-likelihood Construction A code,
    /// not a bounded-distance syndrome configuration.
    RequiresMaximumLikelihood,
    /// A named family's order parameter is outside the accepted range.
    UnsupportedOrder {
        /// The requested order.
        order: u32,
        /// The largest accepted order.
        max: u32,
    },
    /// A configuration quantity exceeded the largest value its layer accepts.
    ParameterTooLarge {
        /// The offending value.
        value: usize,
        /// The largest accepted value.
        max: usize,
    },
    /// Syndrome decoding was requested for a family whose coset-leader table is
    /// not provided; it is available for the Hamming families only.
    StrategyUnavailable,
    /// A dither stream was seeded with zero.
    ZeroSeed,
    /// A nonzero `(seed, usage)` pair mixed to the forbidden zero generator
    /// state.
    ZeroDitherState,
    /// The underlying bit-matrix layer rejected a geometry capacity request.
    Capacity(gfm::CapacityError),
    /// The lattice layers rejected a construction.
    Lattice(LatticeError),
    /// Construction B requires every codeword to have even Hamming weight.
    RequiresEvenWeight,
    /// Construction D requires each code to be contained in the next level.
    NotNested {
        /// The lowest level index `j` where `C_j ⊈ C_{j+1}`.
        level: usize,
    },
    /// An LDLC row degree or weight-profile length fell outside the supported bounds.
    #[cfg(feature = "ldlc")]
    #[cfg_attr(docsrs, doc(cfg(feature = "ldlc")))]
    InvalidDegree {
        /// The supplied or requested degree.
        degree: usize,
        /// The maximum (or expected) degree.
        max: usize,
    },
    /// An LDLC edge weight was non-finite, non-positive, or violated a unit-diagonal requirement.
    #[cfg(feature = "ldlc")]
    #[cfg_attr(docsrs, doc(cfg(feature = "ldlc")))]
    InvalidWeight,
    /// A parity-check matrix supplied as lower-triangular had an upper-triangular entry (`col > row`).
    #[cfg(feature = "ldlc")]
    #[cfg_attr(docsrs, doc(cfg(feature = "ldlc")))]
    NotLowerTriangular,
    /// A parity-check matrix had a numerically singular diagonal pivot during determinant evaluation.
    #[cfg(feature = "ldlc")]
    #[cfg_attr(docsrs, doc(cfg(feature = "ldlc")))]
    SingularParityCheck,
    /// The underlying sparse-graph layer rejected an LDLC topology or CSR slice.
    #[cfg(feature = "ldlc")]
    #[cfg_attr(docsrs, doc(cfg(feature = "ldlc")))]
    Graph(GraphError),
    /// The continuous belief-propagation engine rejected a decoder or mixture configuration.
    #[cfg(feature = "ldlc")]
    #[cfg_attr(docsrs, doc(cfg(feature = "ldlc")))]
    BeliefPropagationConfig(BpDecodeError),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch { expected, got } => {
                write!(f, "dimension mismatch: expected {expected}, got {got}")
            }
            Self::Degenerate => {
                write!(f, "degenerate configuration: empty or below minimum rank")
            }
            Self::UnsupportedModulus { modulus } => write!(f, "unsupported modulus {modulus}"),
            Self::UnsupportedScale {
                scale,
                denominator_sq,
            } => write!(
                f,
                "unsupported scale {scale} for squared denominator {denominator_sq}"
            ),
            Self::CodebookTooLarge { codewords, ceiling } => write!(
                f,
                "codebook of {codewords} codewords exceeds the exhaustive ceiling of {ceiling}"
            ),
            Self::WorkBudgetTooLarge { work, ceiling } => write!(
                f,
                "exhaustive decode work {work} exceeds the ceiling of {ceiling}"
            ),
            Self::LeaderBoundExceeded { bound, max } => {
                write!(f, "leader bound {bound} exceeds the maximum {max}")
            }
            Self::RequiresMaximumLikelihood => write!(
                f,
                "voronoi shaping requires a maximum-likelihood Construction A code"
            ),
            Self::UnsupportedOrder { order, max } => {
                write!(f, "order {order} outside the supported range (max {max})")
            }
            Self::ParameterTooLarge { value, max } => {
                write!(f, "value {value} exceeds the representable maximum {max}")
            }
            Self::StrategyUnavailable => write!(
                f,
                "syndrome decoding is available only for the Hamming families"
            ),
            Self::ZeroSeed => write!(f, "dither seed must be nonzero"),
            Self::ZeroDitherState => write!(f, "mixed dither state must be nonzero"),
            Self::Capacity(err) => write!(f, "bit-matrix capacity rejected: {err}"),
            Self::Lattice(err) => write!(f, "lattice construction rejected: {err}"),
            Self::RequiresEvenWeight => {
                write!(f, "construction B requires an even-weight binary code")
            }
            Self::NotNested { level } => {
                write!(f, "construction D chain is not nested at level {level}")
            }
            #[cfg(feature = "ldlc")]
            Self::InvalidDegree { degree, max } => {
                write!(f, "LDLC degree {degree} outside valid range (max {max})")
            }
            #[cfg(feature = "ldlc")]
            Self::InvalidWeight => write!(f, "invalid LDLC edge or diagonal weight"),
            #[cfg(feature = "ldlc")]
            Self::NotLowerTriangular => {
                write!(f, "LDLC matrix is not lower-triangular (entry col > row)")
            }
            #[cfg(feature = "ldlc")]
            Self::SingularParityCheck => write!(f, "LDLC parity-check matrix is singular"),
            #[cfg(feature = "ldlc")]
            Self::Graph(err) => write!(f, "sparse graph construction rejected: {err}"),
            #[cfg(feature = "ldlc")]
            Self::BeliefPropagationConfig(err) => {
                write!(f, "belief-propagation configuration rejected: {err}")
            }
        }
    }
}

impl std::error::Error for ConfigError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Capacity(err) => Some(err),
            Self::Lattice(err) => Some(err),
            #[cfg(feature = "ldlc")]
            Self::Graph(err) => Some(err),
            #[cfg(feature = "ldlc")]
            Self::BeliefPropagationConfig(err) => Some(err),
            _ => None,
        }
    }
}

#[cfg(feature = "ldlc")]
impl From<GraphError> for ConfigError {
    fn from(err: GraphError) -> Self {
        Self::Graph(err)
    }
}

impl From<gfm::CapacityError> for ConfigError {
    fn from(err: gfm::CapacityError) -> Self {
        Self::Capacity(err)
    }
}

impl From<LatticeError> for ConfigError {
    fn from(err: LatticeError) -> Self {
        Self::Lattice(err)
    }
}

/// A runtime codec failure.
///
/// Wraps upstream [`DecodeError`], [`EnumerationError`], and [`LatticeError`]
/// values while preserving their identity, and reports runtime codec parameter
/// and message-format errors without panicking on caller slice mismatches.
///
/// Not `Eq`, because wrapped decode errors and parameter errors carry `f64`
/// payloads without total equality.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum CodecError {
    /// A decode-path failure from the lattice engine, including budget
    /// exhaustion and non-finite or out-of-range coordinates.
    Decode(DecodeError),
    /// An exact structural enumeration failure from `lattica`.
    Enumeration(EnumerationError),
    /// A lattice-arithmetic failure surfaced through a codec operation.
    Lattice(LatticeError),
    /// A quantizer emitted an integer point outside the configured fine lattice
    /// basis.
    NotInLattice,
    /// An SNR parameter was negative, `-inf`, or `NaN`.
    InvalidSnr {
        /// The rejected SNR value.
        snr: f64,
    },
    /// An explicit MMSE scaling factor was non-finite (`NaN` or infinite).
    InvalidAlpha {
        /// The rejected scaling factor.
        alpha: f64,
    },
    /// A buffer disagrees with the length the codec expects.
    LengthMismatch {
        /// The expected slice length.
        expected: usize,
        /// The supplied slice length.
        got: usize,
    },
    /// A message index lies outside the codebook.
    CosetIndexOutOfRange {
        /// The requested index.
        index: u128,
        /// The codebook size.
        count: u128,
    },
    /// A residue is outside the canonical range of the code or modem modulus.
    ResidueOutOfRange {
        /// The offending residue.
        found: i64,
        /// The modulus it must lie within (`0..modulus`).
        modulus: i64,
    },
    /// A message carried a set bit at or above the code's dimension.
    MessageBits {
        /// The lowest offending bit position.
        bit: usize,
        /// The code's dimension.
        dimension: usize,
    },
    /// A construction-time failure surfaced through a runtime path.
    Config(ConfigError),
    /// A residue vector failed the code's parity checks.
    NotACodeword,
    /// An AWGN noise variance was non-finite or not strictly positive (`<= 0`).
    #[cfg(feature = "ldlc")]
    #[cfg_attr(docsrs, doc(cfg(feature = "ldlc")))]
    InvalidVariance {
        /// The rejected noise variance.
        sigma_sq: f64,
    },
    /// The continuous belief-propagation engine failed while decoding an LDLC frame.
    #[cfg(feature = "ldlc")]
    #[cfg_attr(docsrs, doc(cfg(feature = "ldlc")))]
    BeliefPropagation(BpDecodeError),
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Decode(err) => write!(f, "decode failed: {err}"),
            Self::Enumeration(err) => write!(f, "enumeration failed: {err}"),
            Self::Lattice(err) => write!(f, "lattice arithmetic failed: {err}"),
            Self::NotInLattice => write!(
                f,
                "decoded point does not lie in the configured fine lattice basis"
            ),
            Self::InvalidSnr { snr } => {
                write!(f, "invalid SNR {snr}: must be non-negative and not NaN")
            }
            Self::InvalidAlpha { alpha } => {
                write!(f, "invalid scaling factor {alpha}: must be finite")
            }
            Self::LengthMismatch { expected, got } => {
                write!(f, "length mismatch: expected {expected}, got {got}")
            }
            Self::CosetIndexOutOfRange { index, count } => {
                write!(f, "coset index {index} out of range for {count} codewords")
            }
            Self::ResidueOutOfRange { found, modulus } => {
                write!(f, "residue {found} out of range for modulus {modulus}")
            }
            Self::MessageBits { bit, dimension } => {
                write!(f, "message bit {bit} at or above the dimension {dimension}")
            }
            Self::Config(err) => write!(f, "invalid configuration: {err}"),
            Self::NotACodeword => write!(f, "residue vector is not a codeword"),
            #[cfg(feature = "ldlc")]
            Self::InvalidVariance { sigma_sq } => {
                write!(
                    f,
                    "invalid noise variance {sigma_sq}: must be finite and > 0"
                )
            }
            #[cfg(feature = "ldlc")]
            Self::BeliefPropagation(err) => write!(f, "belief-propagation decode failed: {err}"),
        }
    }
}

impl std::error::Error for CodecError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decode(err) => Some(err),
            Self::Enumeration(err) => Some(err),
            Self::Lattice(err) => Some(err),
            Self::Config(err) => Some(err),
            #[cfg(feature = "ldlc")]
            Self::BeliefPropagation(err) => Some(err),
            _ => None,
        }
    }
}

#[cfg(feature = "ldlc")]
impl From<BpDecodeError> for CodecError {
    fn from(err: BpDecodeError) -> Self {
        Self::BeliefPropagation(err)
    }
}

impl From<DecodeError> for CodecError {
    fn from(err: DecodeError) -> Self {
        Self::Decode(err)
    }
}

impl From<EnumerationError> for CodecError {
    fn from(err: EnumerationError) -> Self {
        Self::Enumeration(err)
    }
}

impl From<LatticeError> for CodecError {
    fn from(err: LatticeError) -> Self {
        Self::Lattice(err)
    }
}

impl From<ConfigError> for CodecError {
    fn from(err: ConfigError) -> Self {
        Self::Config(err)
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use super::*;

    #[test]
    fn config_errors_display_details_and_preserve_sources() {
        let cap =
            gfm::bits::BitMatrix::zeros(usize::try_from(isize::MAX).unwrap(), 64).unwrap_err();
        let cap_err = ConfigError::from(cap.clone());
        assert!(cap_err.to_string().contains("capacity"));
        assert!(cap_err.source().is_some());

        let lat_err = ConfigError::from(LatticeError::Singular);
        assert!(lat_err.to_string().contains("singular"));
        assert!(lat_err.source().is_some());

        let cases = [
            (
                ConfigError::DimensionMismatch {
                    expected: 8,
                    got: 7,
                },
                "dimension mismatch: expected 8, got 7",
            ),
            (
                ConfigError::Degenerate,
                "degenerate configuration: empty or below minimum rank",
            ),
            (
                ConfigError::UnsupportedModulus { modulus: 3 },
                "unsupported modulus 3",
            ),
            (
                ConfigError::UnsupportedScale {
                    scale: 3,
                    denominator_sq: 4,
                },
                "unsupported scale 3 for squared denominator 4",
            ),
            (
                ConfigError::CodebookTooLarge {
                    codewords: 1_048_577,
                    ceiling: 1_048_576,
                },
                "codebook of 1048577 codewords exceeds the exhaustive ceiling of 1048576",
            ),
            (
                ConfigError::WorkBudgetTooLarge {
                    work: 40_000_000,
                    ceiling: 33_554_432,
                },
                "exhaustive decode work 40000000 exceeds the ceiling of 33554432",
            ),
            (
                ConfigError::LeaderBoundExceeded {
                    bound: 1u128 << 50,
                    max: 1u128 << 48,
                },
                "leader bound 1125899906842624 exceeds the maximum 281474976710656",
            ),
            (
                ConfigError::RequiresMaximumLikelihood,
                "voronoi shaping requires a maximum-likelihood Construction A code",
            ),
            (
                ConfigError::UnsupportedOrder { order: 9, max: 6 },
                "order 9 outside the supported range (max 6)",
            ),
            (
                ConfigError::ParameterTooLarge { value: 64, max: 63 },
                "value 64 exceeds the representable maximum 63",
            ),
            (
                ConfigError::StrategyUnavailable,
                "syndrome decoding is available only for the Hamming families",
            ),
            (ConfigError::ZeroSeed, "dither seed must be nonzero"),
            (
                ConfigError::ZeroDitherState,
                "mixed dither state must be nonzero",
            ),
            (
                ConfigError::RequiresEvenWeight,
                "construction B requires an even-weight binary code",
            ),
            (
                ConfigError::NotNested { level: 1 },
                "construction D chain is not nested at level 1",
            ),
        ];

        for (err, expected) in cases {
            assert_eq!(err.to_string(), expected);
            assert!(err.source().is_none());
        }
    }

    #[test]
    fn codec_errors_display_details_and_preserve_sources() {
        let decode = CodecError::from(DecodeError::NonFinite { index: 2 });
        assert_eq!(
            decode.to_string(),
            "decode failed: coordinate 2 is not finite"
        );
        assert!(decode.source().is_some());

        let enum_err = CodecError::from(EnumerationError::NotALattice);
        assert_eq!(
            enum_err.to_string(),
            "enumeration failed: form is not positive definite"
        );
        assert!(enum_err.source().is_some());

        let lattice = CodecError::from(LatticeError::BadModulus);
        assert_eq!(
            lattice.to_string(),
            "lattice arithmetic failed: modulus is out of range"
        );
        assert!(lattice.source().is_some());

        let config = CodecError::from(ConfigError::ZeroSeed);
        assert_eq!(
            config.to_string(),
            "invalid configuration: dither seed must be nonzero"
        );
        assert!(config.source().is_some());

        let leaf_cases = [
            (
                CodecError::NotInLattice,
                "decoded point does not lie in the configured fine lattice basis",
            ),
            (
                CodecError::InvalidSnr { snr: -1.0 },
                "invalid SNR -1: must be non-negative and not NaN",
            ),
            (
                CodecError::InvalidAlpha {
                    alpha: f64::INFINITY,
                },
                "invalid scaling factor inf: must be finite",
            ),
            (
                CodecError::LengthMismatch {
                    expected: 8,
                    got: 7,
                },
                "length mismatch: expected 8, got 7",
            ),
            (
                CodecError::CosetIndexOutOfRange {
                    index: 300,
                    count: 256,
                },
                "coset index 300 out of range for 256 codewords",
            ),
            (
                CodecError::ResidueOutOfRange {
                    found: -1,
                    modulus: 4,
                },
                "residue -1 out of range for modulus 4",
            ),
            (
                CodecError::MessageBits {
                    bit: 7,
                    dimension: 4,
                },
                "message bit 7 at or above the dimension 4",
            ),
            (CodecError::NotACodeword, "residue vector is not a codeword"),
        ];

        for (err, expected) in leaf_cases {
            assert_eq!(err.to_string(), expected);
            assert!(err.source().is_none());
        }
    }

    #[cfg(feature = "ldlc")]
    #[test]
    fn ldlc_errors_preserve_sources_and_format_details() {
        let g_err = ConfigError::from(GraphError::EmptySupport);
        assert!(g_err.to_string().contains("sparse graph"));
        assert!(g_err.source().is_some());

        let bp_cfg = ConfigError::BeliefPropagationConfig(BpDecodeError::InvalidMixtureConfig);
        assert!(bp_cfg.to_string().contains("belief-propagation"));
        assert!(bp_cfg.source().is_some());

        for err in [
            ConfigError::InvalidDegree { degree: 9, max: 7 },
            ConfigError::InvalidWeight,
            ConfigError::NotLowerTriangular,
            ConfigError::SingularParityCheck,
        ] {
            assert_ne!(err.to_string(), "");
            assert!(err.source().is_none());
        }

        let var_err = CodecError::InvalidVariance { sigma_sq: 0.0 };
        assert!(var_err.to_string().contains('0'));
        assert!(var_err.source().is_none());

        let bp_rt = CodecError::from(BpDecodeError::InvalidNoiseVariance);
        assert!(bp_rt.to_string().contains("belief-propagation"));
        assert!(bp_rt.source().is_some());
    }
}
