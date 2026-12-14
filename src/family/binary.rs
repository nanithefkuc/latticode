//! Binary linear codes: the families that feed Construction A.
//!
//! All GF(2) algebra is [`gfm`]'s — the generator and parity matrices are
//! [`BitMatrix`] and every rank fact comes from its one elimination. This
//! module owns the families (Hamming, extended Hamming, first-order
//! Reed–Muller, caller generators), the frozen generator conventions, the
//! message↔codeword map, and the [`CodeMembership`] implementation the
//! lattice layers consume.

// Construction narrows small bounded counts (orders r <= 6, lengths <= 1024,
// shifts on k <= 63) between integer types; every conversion below is exact
// for every value the constructors admit.
#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]

use core::num::NonZeroU32;

use gfm::bits::{BitMatrix, Ple, PleScratch};
use lattica_engine::{CodeMembership, DecodeError};

use super::decode::{self, EXHAUSTIVE_CEILING, Strategy, SyndromeTable};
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
    syndrome: Option<SyndromeTable>,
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
        if !(1..=REED_MULLER_MAX_ORDER).contains(&m) {
            return Err(ConfigError::UnsupportedOrder {
                order: m,
                max: REED_MULLER_MAX_ORDER,
            });
        }
        let length = 1usize << m;
        let dimension = m as usize + 1;
        let mut generator = BitMatrix::zeros(dimension, length)?;
        for t in 0..length {
            generator.set(0, t, true);
            for i in 1..=m as usize {
                generator.set(i, t, (t >> (i - 1)) & 1 == 1);
            }
        }
        let parity = dual_of(&generator)?;
        Ok(Self {
            generator,
            parity,
            syndrome: None,
            strategy: Strategy::Exhaustive,
        })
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
        Ok(Self {
            generator,
            parity,
            syndrome: None,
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
        matches!(self.strategy, Strategy::Exhaustive)
    }

    /// The minimum Hamming distance of nonzero codewords, computed by Gray-order
    /// enumeration.
    ///
    /// Returns `Ok(None)` for the zero code (`dimension == 0`), which has no
    /// nonzero codeword.
    ///
    /// # Errors
    ///
    /// [`ConfigError::CodebookTooLarge`] or [`ConfigError::WorkBudgetTooLarge`]
    /// if the code is beyond the exhaustive ceilings.
    pub fn minimum_distance(&self) -> Result<Option<usize>, ConfigError> {
        let (k, n) = (self.dimension(), self.length());
        check_exhaustive_budget(n, k)?;
        if k == 0 {
            return Ok(None);
        }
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

        if !extended {
            return Ok(Self {
                generator,
                parity,
                syndrome: Some(SyndromeTable {
                    extended: false,
                    checks: r,
                    values,
                }),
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
        Ok(Self {
            generator: ext_generator,
            parity: ext_parity,
            syndrome: Some(SyndromeTable {
                extended: true,
                checks: r,
                values: ext_values,
            }),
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
            Strategy::Exhaustive => decode::exhaustive(&self.generator, costs, out),
            Strategy::Syndrome => {
                let table = self
                    .syndrome
                    .as_ref()
                    .expect("syndrome strategy implies a table, enforced at construction");
                decode::syndrome(table, costs, out)
            }
        }
    }
}

fn check_exhaustive_budget(length: usize, dimension: usize) -> Result<(), ConfigError> {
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
