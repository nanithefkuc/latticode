//! Independent oracles: written once, never optimized, and sharing no code
//! with the crate's implementations.
//!
//! These enumerate codewords and minimize costs with plain loops over
//! packed words — no `gfm`, no crate internals — so agreement between them
//! and the crate is a differential result, not a tautology.

// Test-support code: the panics are assertion failures against corrupt
// fixtures, and functions are consumed by the batteries that include this
// module (not necessarily all of them by each).
#![allow(dead_code)]
#![allow(clippy::missing_panics_doc, clippy::must_use_candidate)]
#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]

/// Enumerates every codeword of a packed generator, message `u` at index
/// `u`, with `u` read as a little-endian bit integer.
///
/// `words` is row-major with `n.div_ceil(64)` words per row, bit `t` of a
/// row in bit `t % 64` of word `t / 64` — the stack-wide packing
/// convention, implemented here from scratch.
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

/// `Σ_t costs[2t + c_t]` in ascending coordinate order — the same
/// summation order the crate's decoder promises.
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
