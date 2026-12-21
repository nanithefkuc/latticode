//! Binary linear codes: the families that feed lattice constructions.
//!
//! All GF(2) algebra is [`gfm`]'s — the generator and parity matrices are
//! [`BitMatrix`] and every rank fact comes from its one elimination. This
//! module owns the families (zero, repetition, full, single-parity-check,
//! Hamming, extended Hamming, general Reed–Muller, extended Golay, caller
//! generators), the frozen generator conventions, the message↔codeword map,
//! and the [`CodeMembership`] implementation the lattice layers consume.

// Construction narrows small bounded counts (orders r <= 6, lengths <= 1024,
// shifts on k <= 63) between integer types; every conversion below is exact
// for every value the constructors admit.
#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]

use core::num::NonZeroU32;

use gfm::bits::{BitMatrix, Ple, PleScratch};
use lattica_engine::{CodeMembership, DecodeError};

use super::decode::{self, EXHAUSTIVE_CEILING, Strategy, SyndromeTable, WagnerKind};
use crate::wire;
use crate::{CodecError, ConfigError};

/// Largest order the Hamming constructors accept.
///
/// The engine's [`CodeMembership::cardinality`] returns a `u64`, so a code's
/// dimension is representable only below 64; Hamming order 7 already has
/// dimension 120, and the ceiling lands at `r = 6` (dimension 57, length 64).
pub const HAMMING_MAX_ORDER: u32 = 6;

/// Largest order the first-order Reed–Muller constructor accepts.
///
/// Bounded by [`BINARY_MAX_LENGTH`] (`2^10 = 1024`). Note that `RM(1, 10)` is
/// valid as a binary code whereas Construction A requires `n + k <= MAX_DIM`
/// (`1024`), so lifting to [`LatticeA`](crate::LatticeA) tops out at `m = 9`.
pub const REED_MULLER_MAX_ORDER: u32 = 10;

/// Largest code length (and caller generator row count) admitted by
/// [`BinaryCode`].
pub const BINARY_MAX_LENGTH: usize = 1024;

/// A binary linear code `[n, k]`, ready to be lifted to Construction A.
///
/// The generator is full-rank `k × n`; the parity matrix is `(n − k) × n`
/// spanning the dual code, so membership is `H·xᵀ = 0` with no elimination and
/// no allocation at query time. Hamming families additionally carry their
/// syndrome table.
///
/// # Examples
///
/// ```
/// use lattica_engine::{CodeMembership, ConstructionA};
/// use latticode::BinaryCode;
///
/// // The [8, 4, 4] extended Hamming code, exhaustive decode.
/// let code = BinaryCode::extended_hamming(3)
///     .unwrap()
///     .with_strategy_exhaustive()
///     .unwrap();
/// assert_eq!(code.length(), 8);
/// assert_eq!(code.dimension(), 4);
/// assert_eq!(code.cardinality(), 16);
/// assert!(code.is_maximum_likelihood());
///
/// // It is a valid member of the Construction A seam.
/// let lattice = ConstructionA::new(code).unwrap();
/// assert!(lattice.contains(&[0, 1, 1, 0, 1, 1, 0, 0]).unwrap());
/// # Ok::<(), lattica::error::LatticeError>(())
/// ```
#[derive(Debug, Clone)]
pub struct BinaryCode {
    generator: BitMatrix,
    parity: BitMatrix,
    pivots: Vec<usize>,
    pivot_inv: BitMatrix,
    syndrome: Option<SyndromeTable>,
    wagner: Option<WagnerKind>,
    rm_params: Option<(u32, u32)>,
    known_min_distance: Option<usize>,
    strategy: Strategy,
}

impl BinaryCode {
    /// The Hamming `[2^r − 1, 2^r − 1 − r, 3]` code, syndrome decoding.
    ///
    /// The frozen generator convention: positions `0..k` are information
    /// positions carrying the non-power-of-two check values in ascending
    /// order, positions `k..n` carry the powers of two `1, 2, 4, …`, and
    /// `G = [I | Aᵀ]` in that coordinate system.
    ///
    /// # Errors
    ///
    /// [`ConfigError::UnsupportedOrder`] unless `2 ≤ r ≤ 6`, and
    /// [`ConfigError::Capacity`] if the underlying allocator rejects the
    /// geometry.
    pub fn hamming(r: u32) -> Result<Self, ConfigError> {
        Self::hamming_family(r, false)
    }

    /// The extended Hamming `[2^r, 2^r − r − 1, 4]` code, syndrome decoding.
    ///
    /// Built from [`BinaryCode::hamming`] by appending the overall-parity
    /// column that makes every generator row even-weight.
    ///
    /// # Errors
    ///
    /// As [`BinaryCode::hamming`].
    pub fn extended_hamming(r: u32) -> Result<Self, ConfigError> {
        Self::hamming_family(r, true)
    }

    /// The zero `[n, 0]` binary code containing only the all-zero codeword,
    /// exhaustive decoding.
    ///
    /// # Errors
    ///
    /// [`ConfigError::Degenerate`] when `n == 0`,
    /// [`ConfigError::ParameterTooLarge`] when `n > BINARY_MAX_LENGTH`, and
    /// [`ConfigError::Capacity`] on allocator rejection.
    pub fn zero(n: usize) -> Result<Self, ConfigError> {
        check_length(n, BINARY_MAX_LENGTH)?;
        let generator = BitMatrix::zeros(0, n)?;
        let parity = BitMatrix::identity(n)?;
        let (pivots, pivot_inv) = build_message_decoder(&generator)?;
        Ok(Self {
            generator,
            parity,
            pivots,
            pivot_inv,
            syndrome: None,
            wagner: None,
            rm_params: None,
            known_min_distance: None,
            strategy: Strategy::Exhaustive,
        })
    }

    /// The `[n, 1, n]` repetition binary code, exhaustive decoding.
    ///
    /// # Errors
    ///
    /// [`ConfigError::Degenerate`] when `n == 0`,
    /// [`ConfigError::ParameterTooLarge`] when `n > BINARY_MAX_LENGTH`, and
    /// [`ConfigError::Capacity`] on allocator rejection.
    pub fn repetition(n: usize) -> Result<Self, ConfigError> {
        check_length(n, BINARY_MAX_LENGTH)?;
        let mut generator = BitMatrix::zeros(1, n)?;
        for t in 0..n {
            generator.set(0, t, true);
        }
        let parity = dual_of(&generator)?;
        let (pivots, pivot_inv) = build_message_decoder(&generator)?;
        Ok(Self {
            generator,
            parity,
            pivots,
            pivot_inv,
            syndrome: None,
            wagner: if n == 1 { Some(WagnerKind::Full) } else { None },
            rm_params: None,
            known_min_distance: Some(n),
            strategy: Strategy::Exhaustive,
        })
    }

    /// The `[n, n, 1]` full-space binary code, exact Wagner decoding.
    ///
    /// # Errors
    ///
    /// [`ConfigError::Degenerate`] when `n == 0`,
    /// [`ConfigError::ParameterTooLarge`] when `n > 63`, and
    /// [`ConfigError::Capacity`] on allocator rejection.
    pub fn full(n: usize) -> Result<Self, ConfigError> {
        check_length(n, 63)?;
        let generator = BitMatrix::identity(n)?;
        let parity = BitMatrix::zeros(0, n)?;
        let pivots: Vec<usize> = (0..n).collect();
        let pivot_inv = BitMatrix::identity(n)?;
        Ok(Self {
            generator,
            parity,
            pivots,
            pivot_inv,
            syndrome: None,
            wagner: Some(WagnerKind::Full),
            rm_params: None,
            known_min_distance: Some(1),
            strategy: Strategy::Wagner,
        })
    }

    /// The `[n, n - 1, 2]` even-weight single-parity-check binary code (or
    /// `[1, 0]` zero code at `n == 1`), exact Wagner decoding for `n >= 2`.
    ///
    /// Frozen generator convention for `n >= 2`: `[I_{n - 1} | 1]`.
    ///
    /// # Errors
    ///
    /// [`ConfigError::Degenerate`] when `n == 0`,
    /// [`ConfigError::ParameterTooLarge`] when `n > 64`, and
    /// [`ConfigError::Capacity`] on allocator rejection.
    pub fn single_parity_check(n: usize) -> Result<Self, ConfigError> {
        check_length(n, 64)?;
        if n == 1 {
            return Self::zero(1);
        }
        let k = n - 1;
        let mut generator = BitMatrix::zeros(k, n)?;
        for i in 0..k {
            generator.set(i, i, true);
            generator.set(i, k, true);
        }
        let mut parity = BitMatrix::zeros(1, n)?;
        for t in 0..n {
            parity.set(0, t, true);
        }
        let pivots: Vec<usize> = (0..k).collect();
        let pivot_inv = BitMatrix::identity(k)?;
        Ok(Self {
            generator,
            parity,
            pivots,
            pivot_inv,
            syndrome: None,
            wagner: Some(WagnerKind::SingleParityCheck),
            rm_params: None,
            known_min_distance: Some(2),
            strategy: Strategy::Wagner,
        })
    }

    /// The `r`-th order Reed–Muller `[2^m, Σ_{d=0}^r C(m, d), 2^(m - r)]` code.
    ///
    /// Rows are ordered by ascending degree `d = 0..=r` and lexicographic
    /// variable-index tuples within each degree; at `r = 1`, this matches
    /// [`BinaryCode::reed_muller1`] bit-for-bit, and every chain `RM(r_0, m) ⊆
    /// RM(r_1, m)` is naturally row-nested.
    ///
    /// Default decode strategy: [`Strategy::Exhaustive`] for `r <= 1`
    /// (accelerated by an exact Fast Walsh–Hadamard Transform at `r == 1`),
    /// [`Strategy::Wagner`] for `r >= 2` when `r >= m - 1`, and
    /// [`Strategy::Plotkin`] for `2 <= r <= m - 2`. Callers requiring exact
    /// maximum-likelihood decoding for `2 <= r <= m - 2` within the exhaustive
    /// budget may opt in via [`BinaryCode::with_strategy_exhaustive`].
    ///
    /// # Errors
    ///
    /// [`ConfigError::UnsupportedOrder`] unless `1 <= m <= REED_MULLER_MAX_ORDER`
    /// and `r <= m`, [`ConfigError::ParameterTooLarge`] when the dimension
    /// exceeds `63`, and [`ConfigError::Capacity`] on allocator rejection.
    pub fn reed_muller(r: u32, m: u32) -> Result<Self, ConfigError> {
        if !(1..=REED_MULLER_MAX_ORDER).contains(&m) {
            return Err(ConfigError::UnsupportedOrder {
                order: m,
                max: REED_MULLER_MAX_ORDER,
            });
        }
        if r > m {
            return Err(ConfigError::UnsupportedOrder { order: r, max: m });
        }
        let m_usize = m as usize;
        let r_usize = r as usize;
        let length = 1usize << m_usize;
        let mut masks = Vec::new();
        for degree in 0..=r_usize {
            push_degree_masks(m_usize, degree, 0, 0, &mut masks);
        }
        let dimension = masks.len();
        if dimension > 63 {
            return Err(ConfigError::ParameterTooLarge {
                value: dimension,
                max: 63,
            });
        }
        let mut generator = BitMatrix::zeros(dimension, length)?;
        for (row, &mask) in masks.iter().enumerate() {
            for t in 0..length {
                if (t & mask) == mask {
                    generator.set(row, t, true);
                }
            }
        }
        let parity = dual_of(&generator)?;
        let (pivots, pivot_inv) = build_message_decoder(&generator)?;
        let wagner = if r == m {
            Some(WagnerKind::Full)
        } else if r + 1 == m {
            Some(WagnerKind::SingleParityCheck)
        } else {
            None
        };
        let strategy = if r <= 1 {
            Strategy::Exhaustive
        } else if r >= m - 1 {
            Strategy::Wagner
        } else {
            Strategy::Plotkin
        };
        Ok(Self {
            generator,
            parity,
            pivots,
            pivot_inv,
            syndrome: None,
            wagner,
            rm_params: Some((r, m)),
            known_min_distance: Some(1usize << (m_usize - r_usize)),
            strategy,
        })
    }

    /// The extended binary Golay `[24, 12, 8]` self-dual doubly-even code,
    /// exhaustive decoding.
    ///
    /// Frozen systematic generator `G = [I_12 | B]`, where rows `0..11` of `B`
    /// carry the `11 × 11` Paley quadratic-residue circulant supported on
    /// `{0, 1, 3, 4, 5, 9} mod 11` plus an overall-parity bit, and row `11` of
    /// `B` is `[1^{11}, 0]`.
    ///
    /// # Errors
    ///
    /// [`ConfigError::Capacity`] on allocator rejection.
    pub fn extended_golay24() -> Result<Self, ConfigError> {
        const QR_SUPPORT: [usize; 6] = [0, 1, 3, 4, 5, 9];
        let mut generator = BitMatrix::zeros(12, 24)?;
        for i in 0..11 {
            generator.set(i, i, true);
            for &shift in &QR_SUPPORT {
                generator.set(i, 12 + (i + shift) % 11, true);
            }
            generator.set(i, 23, true);
        }
        generator.set(11, 11, true);
        for j in 0..11 {
            generator.set(11, 12 + j, true);
        }
        let parity = dual_of(&generator)?;
        let (pivots, pivot_inv) = build_message_decoder(&generator)?;
        Ok(Self {
            generator,
            parity,
            pivots,
            pivot_inv,
            syndrome: None,
            wagner: None,
            rm_params: None,
            known_min_distance: Some(8),
            strategy: Strategy::Exhaustive,
        })
    }

    /// The first-order Reed–Muller `[2^m, m + 1, 2^(m−1)]` code, exhaustive
    /// decoding.
    ///
    /// The frozen generator convention: row `0` is all-ones; row `i` takes,
    /// at coordinate `t`, bit `i − 1` of `t` read as an `m`-bit integer.
    ///
    /// # Errors
    ///
    /// [`ConfigError::UnsupportedOrder`] unless `1 ≤ m ≤ 10`, and
    /// [`ConfigError::Capacity`] on allocator rejection.
    pub fn reed_muller1(m: u32) -> Result<Self, ConfigError> {
        Self::reed_muller(1, m)
    }

    /// A code from a caller-supplied generator matrix, exhaustive decoding.
    ///
    /// The generator may have dependent or duplicated rows; it is reduced to
    /// a full-rank basis first (the code is the row space, which rank
    /// reduction preserves), and the reduced basis is what
    /// [`BinaryCode::generator`] returns and what the frozen message↔row
    /// convention refers to.
    ///
    /// # Errors
    ///
    /// [`ConfigError::Degenerate`] for zero columns,
    /// [`ConfigError::ParameterTooLarge`] when columns or rows exceed
    /// [`BINARY_MAX_LENGTH`] or the rank exceeds 63,
    /// [`ConfigError::CodebookTooLarge`] when the codebook exceeds the
    /// exhaustive ceiling, [`ConfigError::WorkBudgetTooLarge`] when
    /// `length * 2^rank` exceeds
    /// [`EXHAUSTIVE_WORK_CEILING`](super::EXHAUSTIVE_WORK_CEILING), and
    /// [`ConfigError::Capacity`] on allocator rejection.
    pub fn from_generator(generator: BitMatrix) -> Result<Self, ConfigError> {
        let (rows, cols) = (generator.rows(), generator.cols());
        if cols == 0 {
            return Err(ConfigError::Degenerate);
        }
        if cols > BINARY_MAX_LENGTH {
            return Err(ConfigError::ParameterTooLarge {
                value: cols,
                max: BINARY_MAX_LENGTH,
            });
        }
        if rows > BINARY_MAX_LENGTH {
            return Err(ConfigError::ParameterTooLarge {
                value: rows,
                max: BINARY_MAX_LENGTH,
            });
        }
        let mut scratch = PleScratch::new();
        let ple = Ple::decompose(generator, &mut scratch);
        let rank = ple.rank();
        if rank > 63 {
            return Err(ConfigError::ParameterTooLarge {
                value: rank,
                max: 63,
            });
        }
        check_exhaustive_budget(cols, rank)?;

        // Reduce to the full-rank basis in reduced row echelon form.
        let mut eliminated = BitMatrix::zeros(rows, cols)?;
        ple.rref_into(&mut eliminated);
        let row_bytes = cols.div_ceil(8);
        let mut packed = Vec::with_capacity(rank * row_bytes);
        for row in 0..rank {
            packed.extend_from_slice(eliminated.row(row));
        }
        let generator = BitMatrix::from_rows(rank, cols, &packed)?;
        let parity = dual_of(&generator)?;
        let (pivots, pivot_inv) = build_message_decoder(&generator)?;
        Ok(Self {
            generator,
            parity,
            pivots,
            pivot_inv,
            syndrome: None,
            wagner: None,
            rm_params: None,
            known_min_distance: None,
            strategy: Strategy::Exhaustive,
        })
    }

    /// Switches to exhaustive, maximum-likelihood decoding.
    ///
    /// # Errors
    ///
    /// [`ConfigError::CodebookTooLarge`] or [`ConfigError::WorkBudgetTooLarge`]
    /// when the code exceeds the exhaustive ceilings.
    pub fn with_strategy_exhaustive(mut self) -> Result<Self, ConfigError> {
        check_exhaustive_budget(self.length(), self.dimension())?;
        self.strategy = Strategy::Exhaustive;
        Ok(self)
    }

    /// Switches to syndrome, bounded-distance decoding.
    ///
    /// # Errors
    ///
    /// [`ConfigError::StrategyUnavailable`]: the coset-leader table is provided
    /// only for the Hamming families.
    pub fn with_strategy_syndrome(mut self) -> Result<Self, ConfigError> {
        if self.syndrome.is_none() {
            return Err(ConfigError::StrategyUnavailable);
        }
        self.strategy = Strategy::Syndrome;
        Ok(self)
    }

    /// Switches to `O(n)` exact Wagner maximum-likelihood decoding.
    ///
    /// # Errors
    ///
    /// [`ConfigError::StrategyUnavailable`] unless the code is a full-space,
    /// single-parity-check, or `RM(m - 1, m)` / `RM(m, m)` family.
    pub fn with_strategy_wagner(mut self) -> Result<Self, ConfigError> {
        if self.wagner.is_none() {
            return Err(ConfigError::StrategyUnavailable);
        }
        self.strategy = Strategy::Wagner;
        Ok(self)
    }

    /// Switches to `O(n log n)` recursive soft min-sum Plotkin decoding.
    ///
    /// # Errors
    ///
    /// [`ConfigError::StrategyUnavailable`] unless the code is a Reed–Muller
    /// family constructed with [`BinaryCode::reed_muller`] or
    /// [`BinaryCode::reed_muller1`].
    pub fn with_strategy_plotkin(mut self) -> Result<Self, ConfigError> {
        if self.rm_params.is_none() {
            return Err(ConfigError::StrategyUnavailable);
        }
        self.strategy = Strategy::Plotkin;
        Ok(self)
    }

    /// The code length `n`.
    #[must_use]
    pub const fn length(&self) -> usize {
        self.generator.cols()
    }

    /// The code dimension `k`.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.generator.rows()
    }

    /// The active decode strategy.
    #[must_use]
    pub const fn strategy(&self) -> Strategy {
        self.strategy
    }

    /// Whether the active decoder provably minimizes the cost table — the
    /// maximum-likelihood label of the engine's seam contract.
    #[must_use]
    pub const fn is_maximum_likelihood(&self) -> bool {
        matches!(self.strategy, Strategy::Exhaustive | Strategy::Wagner)
    }

    /// Whether every codeword has even Hamming weight.
    #[must_use]
    pub fn is_even_weight(&self) -> bool {
        (0..self.dimension()).all(|row| row_weight(self.generator.row(row)).is_multiple_of(2))
    }

    /// Whether every codeword has Hamming weight divisible by `4` (doubly even).
    ///
    /// Uses the polarization identity `w(u ^ v) = w(u) + w(v) - 2 w(u & v)`:
    /// a linear code is doubly even if and only if every generator row has
    /// weight divisible by `4` and every pair of generator rows has even
    /// bitwise-AND overlap.
    #[must_use]
    pub fn is_doubly_even(&self) -> bool {
        let k = self.dimension();
        for r in 0..k {
            let row_r = self.generator.row(r);
            if !row_weight(row_r).is_multiple_of(4) {
                return false;
            }
            for s in (r + 1)..k {
                if !row_pair_overlap(row_r, self.generator.row(s)).is_multiple_of(2) {
                    return false;
                }
            }
        }
        true
    }

    /// The minimum Hamming distance of nonzero codewords.
    ///
    /// Returns the known distance directly for structured families and falls
    /// back to Gray-order enumeration for caller generators. Returns
    /// `Ok(None)` for the zero code (`dimension == 0`), which has no nonzero
    /// codeword.
    ///
    /// # Errors
    ///
    /// [`ConfigError::CodebookTooLarge`] or [`ConfigError::WorkBudgetTooLarge`]
    /// if a caller-supplied code is beyond the exhaustive ceilings.
    pub fn minimum_distance(&self) -> Result<Option<usize>, ConfigError> {
        let (k, n) = (self.dimension(), self.length());
        if k == 0 {
            return Ok(None);
        }
        if let Some(d) = self.known_min_distance {
            return Ok(Some(d));
        }
        check_exhaustive_budget(n, k)?;
        let mut codeword = vec![0u8; n.div_ceil(8)];
        let mut minimum = n;
        let codewords = 1usize << k;
        for step in 1..codewords {
            let row = step.trailing_zeros() as usize;
            for (dst, &src) in codeword.iter_mut().zip(self.generator.row(row)) {
                *dst ^= src;
            }
            let weight: usize = codeword.iter().map(|byte| byte.count_ones() as usize).sum();
            minimum = minimum.min(weight);
        }
        Ok(Some(minimum))
    }

    /// The full-rank generator matrix, `k × n`, one codeword basis vector
    /// per row.
    #[must_use]
    pub const fn generator(&self) -> &BitMatrix {
        &self.generator
    }

    /// The parity-check matrix, `(n − k) × n`, rows spanning the dual code.
    #[must_use]
    pub const fn parity(&self) -> &BitMatrix {
        &self.parity
    }

    /// Encodes a message — a little-endian bit integer in `u64` words — to
    /// its codeword, written as canonical residues.
    ///
    /// `message` must hold exactly `k.div_ceil(64)` words with every bit at
    /// or above `k` clear; both are format invariants, so violations are
    /// errors, not truncations.
    ///
    /// # Errors
    ///
    /// [`CodecError::LengthMismatch`] when `message` or `out` has the wrong
    /// length, and [`CodecError::MessageBits`] when a bit at or above the
    /// dimension is set. Nothing is written on failure.
    ///
    /// # Examples
    ///
    /// ```
    /// use latticode::BinaryCode;
    ///
    /// let code = BinaryCode::hamming(3).unwrap();
    /// let mut out = vec![0u32; 7];
    /// code.encode_into(&[0b101], &mut out).unwrap();
    ///
    /// // Message 0b101 selects generator rows 0 and 2: e_0 plus the check
    /// // bits of value 3, XOR e_2 plus the check bits of value 6.
    /// assert_eq!(out, vec![1, 0, 1, 0, 1, 0, 1]);
    /// ```
    pub fn encode_into(&self, message: &[u64], out: &mut [u32]) -> Result<(), CodecError> {
        let dim = self.dimension();
        let len = self.length();
        let words_needed = dim.div_ceil(64);
        if message.len() != words_needed {
            return Err(CodecError::LengthMismatch {
                expected: words_needed,
                got: message.len(),
            });
        }
        if out.len() != len {
            return Err(CodecError::LengthMismatch {
                expected: len,
                got: out.len(),
            });
        }
        for (word_index, &word) in message.iter().enumerate() {
            let base = word_index * 64;
            let top = (dim - base).min(64);
            if top < 64 {
                let stray = word >> top;
                if stray != 0 {
                    let bit = base + top + stray.trailing_zeros() as usize;
                    return Err(CodecError::MessageBits {
                        bit,
                        dimension: dim,
                    });
                }
            }
        }
        out.fill(0);
        for row in 0..dim {
            if message[row / 64] >> (row % 64) & 1 == 1 {
                decode::xor_row_into(&self.generator, row, out);
            }
        }
        Ok(())
    }

    /// Encodes a message given as a single `u128`, validating all 128 bits.
    ///
    /// Any set bit at or above [`dimension`](Self::dimension) — including bits
    /// `64..128` when `dimension <= 64`, or any nonzero `message` when
    /// `dimension == 0` — is rejected with [`CodecError::MessageBits`] without
    /// modifying `out`.
    ///
    /// # Errors
    ///
    /// [`CodecError::LengthMismatch`] when `out` has the wrong length, and
    /// [`CodecError::MessageBits`] for any set bit at or above `dimension`.
    pub fn encode_u128(&self, message: u128, out: &mut [u32]) -> Result<(), CodecError> {
        let dim = self.dimension();
        let len = self.length();
        if out.len() != len {
            return Err(CodecError::LengthMismatch {
                expected: len,
                got: out.len(),
            });
        }
        let stray = message >> dim;
        if stray != 0 {
            let bit = dim + stray.trailing_zeros() as usize;
            return Err(CodecError::MessageBits {
                bit,
                dimension: dim,
            });
        }
        let words = [message as u64, (message >> 64) as u64];
        self.encode_into(&words[..dim.div_ceil(64)], out)
    }

    /// Extracts the little-endian `u64`-word message `u` of a canonical binary
    /// `codeword` (`u · G == codeword`).
    ///
    /// Validates `codeword` and `out` lengths, binary residue bounds, and code
    /// membership before clearing and writing `out`. On failure, `out` is
    /// untouched.
    ///
    /// # Errors
    ///
    /// - [`CodecError::LengthMismatch`] when `codeword.len() != length()` or
    ///   `out.len() != dimension().div_ceil(64)`.
    /// - [`CodecError::ResidueOutOfRange`] when any entry of `codeword` exceeds `1`.
    /// - [`CodecError::NotACodeword`] when `codeword` fails parity checks.
    pub fn decode_message_into(&self, codeword: &[u32], out: &mut [u64]) -> Result<(), CodecError> {
        let len = self.length();
        if codeword.len() != len {
            return Err(CodecError::LengthMismatch {
                expected: len,
                got: codeword.len(),
            });
        }
        let dim = self.dimension();
        let words_needed = dim.div_ceil(64);
        if out.len() != words_needed {
            return Err(CodecError::LengthMismatch {
                expected: words_needed,
                got: out.len(),
            });
        }
        if let Some(&residue) = codeword.iter().find(|&&r| r > 1) {
            return Err(CodecError::ResidueOutOfRange {
                found: i64::from(residue),
                modulus: 2,
            });
        }
        if !self.contains(codeword) {
            return Err(CodecError::NotACodeword);
        }
        out.fill(0);
        if dim > 0 {
            out[0] = solve_message_word(&self.pivots, &self.pivot_inv, codeword);
        }
        Ok(())
    }

    /// The Hamming families' shared construction.
    fn hamming_family(r: u32, extended: bool) -> Result<Self, ConfigError> {
        if !(2..=HAMMING_MAX_ORDER).contains(&r) {
            return Err(ConfigError::UnsupportedOrder {
                order: r,
                max: HAMMING_MAX_ORDER,
            });
        }
        let r = r as usize;
        let n_plain = (1 << r) - 1;
        let k = n_plain - r;

        // Check values: the non-powers-of-two ascending over information
        // positions, then the powers of two over the check positions.
        let mut values = Vec::with_capacity(n_plain);
        for value in 1..=n_plain as u32 {
            if value & value.wrapping_sub(1) != 0 {
                values.push(value);
            }
        }
        for check in 0..r {
            values.push(1 << check);
        }
        debug_assert_eq!(values.len(), n_plain);

        // G = [I | A^T]: row i carries e_i and the bits of its check value.
        let mut generator = BitMatrix::zeros(k, n_plain)?;
        for (i, &value) in values.iter().enumerate().take(k) {
            generator.set(i, i, true);
            for bit in 0..r {
                if value >> bit & 1 == 1 {
                    generator.set(i, k + bit, true);
                }
            }
        }

        // H = [A | I]: one row per check bit.
        let mut parity = BitMatrix::zeros(r, n_plain)?;
        for (t, &value) in values.iter().enumerate() {
            for bit in 0..r {
                if value >> bit & 1 == 1 {
                    parity.set(bit, t, true);
                }
            }
        }

        let (pivots, pivot_inv) = build_message_decoder(&generator)?;
        if !extended {
            return Ok(Self {
                generator,
                parity,
                pivots,
                pivot_inv,
                syndrome: Some(SyndromeTable {
                    extended: false,
                    checks: r,
                    values,
                }),
                wagner: None,
                rm_params: None,
                known_min_distance: Some(3),
                strategy: Strategy::Syndrome,
            });
        }

        // Extended: overall-parity column on G, all-ones row on H, a zero
        // check value at the last position.
        let n_ext = n_plain + 1;
        let mut ext_generator = BitMatrix::zeros(k, n_ext)?;
        let mut ext_parity = BitMatrix::zeros(r + 1, n_ext)?;
        for (i, &value) in values.iter().enumerate().take(k) {
            let mut weight = 0u32;
            for bit in 0..r {
                let set = value >> bit & 1 == 1;
                ext_generator.set(i, k + bit, set);
                weight += u32::from(set);
            }
            ext_generator.set(i, i, true);
            weight += 1;
            ext_generator.set(i, n_plain, weight % 2 == 1);
        }
        for bit in 0..r {
            for t in 0..n_plain {
                ext_parity.set(bit, t, parity.get(bit, t));
            }
        }
        for t in 0..n_ext {
            ext_parity.set(r, t, true);
        }
        let mut ext_values = values;
        ext_values.push(0);
        let (pivots, pivot_inv) = build_message_decoder(&ext_generator)?;
        Ok(Self {
            generator: ext_generator,
            parity: ext_parity,
            pivots,
            pivot_inv,
            syndrome: Some(SyndromeTable {
                extended: true,
                checks: r,
                values: ext_values,
            }),
            wagner: None,
            rm_params: None,
            known_min_distance: Some(4),
            strategy: Strategy::Syndrome,
        })
    }
}

impl CodeMembership for BinaryCode {
    fn modulus(&self) -> NonZeroU32 {
        wire::binary_modulus()
    }

    fn length(&self) -> usize {
        self.length()
    }

    fn cardinality(&self) -> u64 {
        debug_assert!(self.dimension() <= 63);
        1 << self.dimension()
    }

    fn contains(&self, residues: &[u32]) -> bool {
        if residues.len() != self.length() || residues.iter().any(|&r| r > 1) {
            return false;
        }
        // Membership is H · x^T == 0 evaluated directly over prepared
        // dual rows: zero heap allocation and no elimination at query time.
        for row in 0..self.parity.rows() {
            let mut parity = 0u32;
            for (byte_index, &byte) in self.parity.row(row).iter().enumerate() {
                let mut bits = byte;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    parity ^= residues[byte_index * 8 + bit];
                    bits &= bits - 1;
                }
            }
            if parity != 0 {
                return false;
            }
        }
        true
    }

    fn decode_costs(&self, costs: &[f64], out: &mut [u32]) -> Result<(), DecodeError> {
        match self.strategy {
            Strategy::Exhaustive => {
                if let Some((1, m)) = self.rm_params {
                    decode::rm1_fwht(m, costs, out)
                } else {
                    decode::exhaustive(&self.generator, costs, out)
                }
            }
            Strategy::Syndrome => {
                let table = self
                    .syndrome
                    .as_ref()
                    .expect("syndrome strategy implies a table, enforced at construction");
                decode::syndrome(table, costs, out)
            }
            Strategy::Wagner => {
                let kind = self
                    .wagner
                    .expect("wagner strategy implies a rule kind, enforced at construction");
                decode::wagner(self.length(), kind, costs, out)
            }
            Strategy::Plotkin => {
                let (r, m) = self.rm_params.expect(
                    "plotkin strategy implies Reed-Muller parameters, enforced at construction",
                );
                decode::plotkin(r, m, costs, out)
            }
        }
    }
}

impl CodeMembership for &BinaryCode {
    fn modulus(&self) -> NonZeroU32 {
        (*self).modulus()
    }

    fn length(&self) -> usize {
        (*self).length()
    }

    fn cardinality(&self) -> u64 {
        (*self).cardinality()
    }

    fn contains(&self, residues: &[u32]) -> bool {
        (*self).contains(residues)
    }

    fn decode_costs(&self, costs: &[f64], out: &mut [u32]) -> Result<(), DecodeError> {
        (*self).decode_costs(costs, out)
    }
}

fn check_length(n: usize, max: usize) -> Result<(), ConfigError> {
    if n == 0 {
        return Err(ConfigError::Degenerate);
    }
    if n > max {
        return Err(ConfigError::ParameterTooLarge { value: n, max });
    }
    Ok(())
}

fn push_degree_masks(
    m: usize,
    degree: usize,
    start: usize,
    current_mask: usize,
    masks: &mut Vec<usize>,
) {
    if degree == 0 {
        masks.push(current_mask);
        return;
    }
    for i in start..=(m - degree) {
        push_degree_masks(m, degree - 1, i + 1, current_mask | (1usize << i), masks);
    }
}

fn row_weight(row: &[u8]) -> u32 {
    row.iter().map(|byte| byte.count_ones()).sum()
}

fn row_pair_overlap(a: &[u8], b: &[u8]) -> u32 {
    a.iter().zip(b).map(|(&x, &y)| (x & y).count_ones()).sum()
}

pub(crate) fn build_message_decoder(
    generator: &BitMatrix,
) -> Result<(Vec<usize>, BitMatrix), ConfigError> {
    let k = generator.rows();
    if k == 0 {
        return Ok((Vec::new(), BitMatrix::zeros(0, 0)?));
    }
    let mut scratch = PleScratch::new();
    let ple = Ple::decompose(generator.clone(), &mut scratch);
    debug_assert_eq!(ple.rank(), k, "generator must have full row rank");
    let pivots = ple.col_rank_profile().to_vec();
    let mut sub = BitMatrix::zeros(k, k)?;
    for row in 0..k {
        for (col, &pivot_col) in pivots.iter().enumerate() {
            if generator.get(row, pivot_col) {
                sub.set(row, col, true);
            }
        }
    }
    let ple_sub = Ple::decompose(sub, &mut scratch);
    let mut inv = BitMatrix::zeros(k, k)?;
    ple_sub
        .inverse_into(&mut inv)
        .expect("column rank profile guarantees invertible submatrix");
    Ok((pivots, inv))
}

pub(crate) fn solve_message_word(pivots: &[usize], pivot_inv: &BitMatrix, codeword: &[u32]) -> u64 {
    let k = pivots.len();
    debug_assert!(k <= 63);
    let mut msg = 0u64;
    for (j, &pivot_col) in pivots.iter().enumerate() {
        if codeword[pivot_col] == 1 {
            let row_bytes = pivot_inv.row(j);
            let mut buf = [0u8; 8];
            buf[..row_bytes.len()].copy_from_slice(row_bytes);
            msg ^= u64::from_le_bytes(buf);
        }
    }
    msg
}

pub(crate) fn check_exhaustive_budget(length: usize, dimension: usize) -> Result<(), ConfigError> {
    if dimension > decode::EXHAUSTIVE_CEILING_LOG as usize {
        let codewords = 1u128 << dimension;
        return Err(ConfigError::CodebookTooLarge {
            codewords,
            ceiling: EXHAUSTIVE_CEILING,
        });
    }
    let codewords = 1u128 << dimension;
    let work = (length as u128).saturating_mul(codewords);
    if work > decode::EXHAUSTIVE_WORK_CEILING {
        return Err(ConfigError::WorkBudgetTooLarge {
            work,
            ceiling: decode::EXHAUSTIVE_WORK_CEILING,
        });
    }
    Ok(())
}

/// The dual code of a full-rank `k × n` generator, as `(n − k) × n` rows.
///
/// The right-kernel basis comes from `gfm`'s one elimination (one basis vector
/// per kernel *column*); transposing gives the parity rows.
fn dual_of(generator: &BitMatrix) -> Result<BitMatrix, ConfigError> {
    let (rows, cols) = (generator.rows(), generator.cols());
    let mut scratch = PleScratch::new();
    let ple = Ple::decompose(generator.clone(), &mut scratch);
    debug_assert_eq!(ple.rank(), rows, "generator is full rank by construction");
    let mut kernel = BitMatrix::zeros(cols, cols - rows)?;
    ple.right_kernel_into(&mut kernel);
    let mut dual = BitMatrix::zeros(cols - rows, cols)?;
    for column in 0..(cols - rows) {
        for i in 0..cols {
            if kernel.get(i, column) {
                dual.set(column, i, true);
            }
        }
    }
    Ok(dual)
}
