//! Independent oracles: written once, never optimized, and sharing no code
//! with the crate's implementations.
//!
//! These enumerate codewords and minimize costs with plain loops over
//! packed words — no `gfm`, no crate internals — so agreement between them
//! and the crate is a differential result, not a tautology.

#![allow(dead_code)]
#![allow(clippy::missing_panics_doc, clippy::must_use_candidate)]
#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]

use latticode::BinaryCode;

/// Converts `gfm` byte-packed rows into `n.div_ceil(64)` little-endian `u64`
/// words per row.
pub fn packed_generator_words(code: &BinaryCode) -> Vec<u64> {
    let (k, n) = (code.dimension(), code.length());
    let words_per_row = n.div_ceil(64);
    let mut words = Vec::with_capacity(k * words_per_row);
    for row in 0..k {
        let bytes = code.generator().row(row);
        for chunk in bytes.chunks(8) {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            words.push(u64::from_le_bytes(buf));
        }
    }
    words
}

/// Converts `rows` rows of `cols.div_ceil(64)` little-endian `u64` words into
/// `rows * cols.div_ceil(8)` LSB-first byte rows for `gfm::bits::BitMatrix`.
pub fn pack_u64_rows_to_bytes(rows: usize, cols: usize, words: &[u64]) -> Vec<u8> {
    let words_per_row = cols.div_ceil(64);
    let bytes_per_row = cols.div_ceil(8);
    assert_eq!(words.len(), rows * words_per_row);
    let mut out = Vec::with_capacity(rows * bytes_per_row);
    for row in 0..rows {
        let mut row_bytes = Vec::with_capacity(words_per_row * 8);
        for &word in &words[row * words_per_row..(row + 1) * words_per_row] {
            row_bytes.extend_from_slice(&word.to_le_bytes());
        }
        out.extend_from_slice(&row_bytes[..bytes_per_row]);
    }
    out
}

/// Enumerates every codeword of a packed generator, message `u` at index
/// `u`, with `u` read as a little-endian bit integer.
pub fn codewords(k: usize, n: usize, words: &[u64]) -> Vec<Vec<u32>> {
    let per_row = n.div_ceil(64);
    assert_eq!(words.len(), k * per_row, "packed generator shape");
    let mut list = Vec::with_capacity(1_usize << k);
    for message in 0..(1_u64 << k) {
        let mut codeword = vec![0_u32; n];
        for row in 0..k {
            if message >> row & 1 == 1 {
                for t in 0..n {
                    if words[row * per_row + t / 64] >> (t % 64) & 1 == 1 {
                        codeword[t] ^= 1;
                    }
                }
            }
        }
        list.push(codeword);
    }
    list
}

/// The cost minimum over a codeword list, ties to the lowest message index.
pub fn argmin(codewords: &[Vec<u32>], costs: &[f64]) -> usize {
    assert!(!codewords.is_empty(), "oracle needs a codebook");
    assert!(
        costs.iter().all(|c| c.is_finite()),
        "oracle costs must be finite"
    );
    let mut best = 0;
    let mut best_cost = cost_of(&codewords[0], costs);
    for (index, codeword) in codewords.iter().enumerate().skip(1) {
        let candidate = cost_of(codeword, costs);
        if candidate < best_cost {
            best_cost = candidate;
            best = index;
        }
    }
    best
}

/// `Σ_t costs[2t + c_t]` in ascending coordinate order.
fn cost_of(codeword: &[u32], costs: &[f64]) -> f64 {
    let mut total = 0.0;
    for (t, &bit) in codeword.iter().enumerate() {
        total += costs[2 * t + bit as usize];
    }
    total
}

/// Deterministic cost fill: xorshift64 over `u64`, mapped to dyadic values
/// in `[0, 4)` so every cost is exactly representable and every run is
/// reproducible.
pub struct CostRng(u64);

impl CostRng {
    /// A generator from a nonzero seed.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    /// The next raw word.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Fills `costs` with deterministic values.
    pub fn fill(&mut self, costs: &mut [f64]) {
        for cost in costs.iter_mut() {
            *cost = f64::from((self.next_u64() % 4096) as u32) / 1024.0;
        }
    }
}
