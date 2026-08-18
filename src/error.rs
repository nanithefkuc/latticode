//! The codec error vocabulary.
//!
//! Two small enums, one per failure moment. [`ConfigError`] is raised at
//! construction, when a code family or construction is handed geometry it
//! cannot honor — odd-weight codes to Construction B, non-nested chains to
//! Construction D, codebooks above the exhaustive ceiling. [`CodecError`] is
//! raised at runtime, wrapping the shared [`lattica`] error vocabulary
//! rather than forking it, plus the message-format failures that have no
//! upstream analogue.
//!
//! Upstream failures keep their identity: budget exhaustion arrives as
//! `DecodeError::BudgetExhausted` inside [`CodecError::Decode`] and is never
//! flattened into a generic variant — a caller distinguishing "the channel
//! was too bad" from "the configuration was wrong" depends on that
//! difference.

use core::fmt;

// Every variant carries its numbers inline; nothing here allocates.
use lattica::error::{DecodeError, LatticeError};

/// A construction-time failure: the configuration cannot describe a codec.
///
/// The offending value and the limit it violated travel in the variant, so a
/// caller's error report names the exact defect. Construction is the only
/// fallible moment for geometry; runtime decode failures are
/// [`CodecError`].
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
    /// A zero length or empty level list; there is no code, so no codec.
    Degenerate,
    /// Construction B requires every codeword to have even weight; row `row`
    /// of the supplied generator has weight `weight`.
    OddWeightCode {
        /// The offending generator row index.
        row: usize,
        /// Its Hamming weight.
        weight: usize,
    },
    /// Construction D requires a nested chain `C_0 ⊆ … ⊆ C_{a-1}`; the code
    /// at `level` is not contained in its successor.
    ChainNotNested {
        /// The first level whose containment in the next level fails.
        level: usize,
    },
    /// A `q = 2^m` family was supplied through a representation map whose
    /// lifted codeword set is not closed under addition — the lift cannot be
    /// a lattice, whatever the downstream construction does with it.
    NotAdditive,
    /// A modulus outside the supported set (below 2, or not a power of two
    /// where the construction's residue arithmetic requires one).
    UnsupportedModulus {
        /// The offending modulus.
        q: u32,
    },
    /// An exhaustive maximum-likelihood decoder was requested for a
    /// codebook larger than the fixed ceiling; the strategy refuses rather
    /// than silently becoming slow.
    CodebookTooLarge {
        /// The code's codeword count.
        codewords: u128,
        /// The exhaustive strategy's fixed ceiling.
        ceiling: u128,
    },
    /// A named family's order parameter is outside the accepted range (the
    /// Hamming order `r`, or the Reed–Muller order `m`).
    UnsupportedOrder {
        /// The requested order.
        order: u32,
        /// The largest accepted order.
        max: u32,
    },
    /// A quantity exceeded the largest value its carrier can represent —
    /// for example a code dimension above the `u64` cardinality range.
    ParameterTooLarge {
        /// The offending value.
        value: usize,
        /// The largest accepted value.
        max: usize,
    },
    /// Syndrome decoding was requested for a family whose coset-leader
    /// table is not known in closed form; it is provided for the Hamming
    /// families only.
    StrategyUnavailable,
    /// The underlying bit-matrix layer rejected a geometry (a size product
    /// overflow); the offending numbers are in the wrapped error.
    Geometry(gfm::GeometryError),
    /// A dither stream was seeded with zero, the one state the generator
    /// cannot use.
    ZeroSeed,
    /// The lattice layers rejected a construction; the offending numbers
    /// are in the wrapped error.
    Lattice(lattica::error::LatticeError),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch { expected, got } => {
                write!(f, "dimension mismatch: expected {expected}, got {got}")
            }
            Self::Degenerate => write!(f, "degenerate configuration: no code to build from"),
            Self::OddWeightCode { row, weight } => write!(
                f,
                "construction B needs even-weight codewords: row {row} has weight {weight}"
            ),
            Self::ChainNotNested { level } => write!(
                f,
                "construction D needs a nested chain: level {level} is not contained in its successor"
            ),
            Self::NotAdditive => write!(
                f,
                "representation map is not additively closed: the lift cannot be a lattice"
            ),
            Self::UnsupportedModulus { q } => write!(f, "unsupported modulus {q}"),
            Self::CodebookTooLarge { codewords, ceiling } => write!(
                f,
                "codebook of {codewords} codewords exceeds the exhaustive ceiling of {ceiling}"
            ),
            Self::UnsupportedOrder { order, max } => {
                write!(f, "order {order} outside the supported range (max {max})")
            }
            Self::ParameterTooLarge { value, max } => {
                write!(f, "value {value} exceeds the representable maximum {max}")
            }
            Self::StrategyUnavailable => {
                write!(
                    f,
                    "syndrome decoding is available only for the Hamming families"
                )
            }
            Self::Geometry(err) => write!(f, "bit-matrix geometry rejected: {err}"),
            Self::ZeroSeed => write!(f, "dither seed must be nonzero"),
            Self::Lattice(err) => write!(f, "lattice construction rejected: {err}"),
        }
    }
}

impl std::error::Error for ConfigError {}

/// A runtime codec failure.
///
/// Wraps the shared lattice error vocabulary — [`DecodeError`] from the
/// decode paths, [`LatticeError`] from construction arithmetic — and adds
/// the message-format failures (buffer lengths, coset indices) that are this
/// crate's own.
///
/// Not `Eq`, for the same reason [`DecodeError`] is not: budget exhaustion
/// carries the squared radius that was in effect, and a float has no total
/// equality.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum CodecError {
    /// A decode-path failure, including budget exhaustion and coordinate
    /// range violations. Kept whole; see the module documentation.
    Decode(DecodeError),
    /// A lattice-arithmetic failure surfaced through a codec operation.
    Lattice(LatticeError),
    /// A buffer disagrees with the dimension the codec is configured for.
    LengthMismatch {
        /// The configured dimension.
        expected: usize,
        /// The supplied length.
        got: usize,
    },
    /// A message index lies outside the codebook; there is no such coset.
    CosetIndexOutOfRange {
        /// The requested index.
        index: u128,
        /// The codebook size.
        count: u128,
    },
    /// A residue is outside the canonical range of the code's modulus.
    ResidueOutOfRange {
        /// The offending residue.
        found: u32,
        /// The modulus it must lie below.
        modulus: u32,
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
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Decode(err) => write!(f, "decode failed: {err}"),
            Self::Lattice(err) => write!(f, "lattice arithmetic failed: {err}"),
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
        }
    }
}

impl std::error::Error for CodecError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decode(err) => Some(err),
            Self::Lattice(err) => Some(err),
            Self::Config(err) => Some(err),
            _ => None,
        }
    }
}

impl From<DecodeError> for CodecError {
    fn from(err: DecodeError) -> Self {
        Self::Decode(err)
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
    use super::*;

    #[test]
    fn config_messages_name_the_offending_value_and_limit() {
        let err = ConfigError::DimensionMismatch {
            expected: 8,
            got: 7,
        };
        assert_eq!(err.to_string(), "dimension mismatch: expected 8, got 7");

        let err = ConfigError::CodebookTooLarge {
            codewords: 1_048_577,
            ceiling: 1_048_576,
        };
        assert!(
            err.to_string().contains("1048577") && err.to_string().contains("1048576"),
            "message should carry both numbers: {err}"
        );

        let err = ConfigError::UnsupportedOrder { order: 9, max: 6 };
        assert_eq!(
            err.to_string(),
            "order 9 outside the supported range (max 6)"
        );
    }

    #[test]
    fn upstream_failures_keep_their_identity() {
        let err = CodecError::from(DecodeError::NotInLattice);
        assert!(matches!(err, CodecError::Decode(DecodeError::NotInLattice)));
        assert_eq!(
            err.to_string(),
            "decode failed: point is not in the lattice"
        );
        assert!(std::error::Error::source(&err).is_some());
    }

    #[test]
    fn codec_message_names_index_and_count() {
        let err = CodecError::CosetIndexOutOfRange {
            index: 300,
            count: 256,
        };
        assert_eq!(
            err.to_string(),
            "coset index 300 out of range for 256 codewords"
        );
    }

    #[test]
    fn config_wraps_through_the_codec_error() {
        let err = CodecError::from(ConfigError::ZeroSeed);
        assert!(matches!(err, CodecError::Config(ConfigError::ZeroSeed)));
        assert_eq!(
            err.to_string(),
            "invalid configuration: dither seed must be nonzero"
        );
        assert!(std::error::Error::source(&err).is_some());
    }

    #[test]
    fn message_bits_names_the_bit_and_dimension() {
        let err = CodecError::MessageBits {
            bit: 7,
            dimension: 4,
        };
        assert_eq!(err.to_string(), "message bit 7 at or above the dimension 4");
    }
}
