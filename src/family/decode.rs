//! The two `decode_costs` strategies, and nothing else.
//!
//! Both write a *codeword* — residues the code contains — never a raw hard
//! decision; the lattice layer lifts whatever arrives, so a non-codeword
//! residue vector would silently leave the lattice.
//!
//! The exhaustive strategy provably minimizes `Σ_i costs[i·q + c_i]` and is
//! the only one entitled to the maximum-likelihood label. The syndrome
//! strategy is bounded-distance with a complete coset-leader table — correct
//! within `(d − 1) / 2`, deterministic beyond it, and honest about which it
//! is being at any moment.
//!
//! Arithmetic discipline: costs are only added (fixed coordinate order) and
//! compared; every other quantity here is an integer. Two peers on
//! different architectures run these functions bit-identically.

// Index arithmetic narrows `u32` shift results into `usize` on values bounded
// by the code length and the generator's word count; every conversion is
// exact for every reachable input.
#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]

use gfm::bits::BitMatrix;
use lattica::error::DecodeError;

/// How a binary code decodes a cost table.
///
/// The split is the honesty contract: a [`Strategy::Exhaustive`] code is
/// maximum-likelihood through
/// [`ConstructionA`](lattice_engine::ConstructionA); a
/// [`Strategy::Syndrome`] code is bounded-distance with radius
/// `(d − 1) / 2`, and every surface that reports which kind of decoder ran
/// reads it from here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strategy {
    /// Enumerate all codewords in Gray order and keep the cost minimum;
    /// ties keep the smallest message index. Provably minimizing, so
    /// maximum-likelihood. Available only below the codebook ceiling.
    Exhaustive,
    /// Hard-decision residues, syndrome, and a complete coset-leader lookup.
    /// Correct within `(d − 1) / 2`; beyond that, a deterministic codeword
    /// that is *not* claimed to be the cost minimum. Available only for the
    /// Hamming families, whose coset leaders are the weight-≤1 vectors.
    Syndrome,
}

/// `log2` of the largest codebook the exhaustive strategy will enumerate.
pub const EXHAUSTIVE_CEILING_LOG: u32 = 20;

/// The ceiling itself, as a codeword count.
pub const EXHAUSTIVE_CEILING: u128 = 1 << EXHAUSTIVE_CEILING_LOG;

/// The per-position syndrome table of a Hamming family.
///
/// `values[t]` is the check value position `t` contributes when its bit is
/// set. Positions `0..information` are information positions carrying the
/// non-power-of-two check values in ascending order; the `checks` positions
/// after them carry the powers of two; the extended family's overall-parity
/// position is last, with check value `0`, matched by the implicit all-ones
/// check row.
#[derive(Debug, Clone)]
pub(crate) struct SyndromeTable {
    pub(crate) extended: bool,
    /// The count `r` of power-of-two check positions (the extended family's
    /// parity position is not counted here).
    pub(crate) checks: usize,
    /// One check value per coordinate, in coordinate order.
    pub(crate) values: Vec<u32>,
}

/// Exhaustive maximum-likelihood decode of a binary cost table.
///
/// `out` doubles as the running codeword buffer during the sweep and holds
/// the winning codeword on success; the only error paths validate lengths
/// before anything is written.
///
/// Ties keep the codeword of the smallest message index. A NaN cost never
/// wins a comparison and never propagates: it is treated as strictly worse
/// than everything.
///
/// # Errors
///
/// [`DecodeError::LengthMismatch`] when `costs` is not `2 · n` entries or
/// `out` is not `n` entries; nothing is written in that case.
pub(crate) fn exhaustive(
    generator: &BitMatrix,
    costs: &[f64],
    out: &mut [u32],
) -> Result<(), DecodeError> {
    let k = generator.rows();
    let n = generator.cols();
    validate(costs, out, n)?;

    // The zero codeword seeds the sweep; `out` is the Gray-running codeword.
    out.fill(0);
    let mut best = cost_of(costs, out);
    let mut best_message = 0u64;

    // Gray order: step i flips generator row ntz(i), and the running
    // codeword is always the codeword of the message i ^ (i >> 1).
    let codewords = 1usize << k;
    for step in 1..codewords {
        let row = step.trailing_zeros() as usize;
        xor_row_into(generator, row, out);
        let message = (step ^ (step >> 1)) as u64;
        let cost = cost_of(costs, out);
        let wins = match cost.partial_cmp(&best) {
            Some(core::cmp::Ordering::Less) => true,
            Some(core::cmp::Ordering::Equal) => message < best_message,
            _ => false,
        };
        if wins {
            best = cost;
            best_message = message;
        }
    }

    out.fill(0);
    for row in 0..k {
        if best_message >> row & 1 == 1 {
            xor_row_into(generator, row, out);
        }
    }
    Ok(())
}

/// Syndrome bounded-distance decode of a Hamming-family cost table.
///
/// - plain Hamming: syndrome `s ≠ 0` flips `pos(s)`; `s = 0` corrects
///   nothing.
/// - extended Hamming: an odd pattern with `s ≠ 0` flips `pos(s)` (single
///   error); odd with `s = 0` flips the parity position; even with `s ≠ 0`
///   flips the two positions `a` and `pos(values[a] XOR s)`, where `a` is
///   the lowest position with `values[a] XOR s ≠ 0` — the frozen weight-2
///   leader of that syndrome class; even with `s = 0` corrects nothing.
///
/// The syndrome is the XOR of the set positions' check values (with a
/// single error it coincides with the integer sum; beyond that the two
/// differ, and only the XOR is the check). The leader table is complete, so
/// the output is always a codeword.
///
/// # Errors
///
/// [`DecodeError::LengthMismatch`] under the same conditions as
/// [`exhaustive`]; nothing is written in that case.
pub(crate) fn syndrome(
    table: &SyndromeTable,
    costs: &[f64],
    out: &mut [u32],
) -> Result<(), DecodeError> {
    let n = table.values.len();
    validate(costs, out, n)?;

    // Hard decision, ties to zero.
    for (t, slot) in out.iter_mut().enumerate() {
        *slot = u32::from(costs[2 * t] > costs[2 * t + 1]);
    }

    let mut syndrome = 0u32;
    let mut parity = false;
    for (t, &bit) in out.iter().enumerate() {
        if bit == 1 {
            syndrome ^= table.values[t];
            parity = !parity;
        }
    }

    // The information positions come first; a power-of-two syndrome points
    // at one of the r check positions appended after them.
    let information = n - table.checks - usize::from(table.extended);

    if table.extended {
        let last = n - 1;
        if parity {
            if syndrome == 0 {
                flip(last, out);
            } else {
                flip(position_of(syndrome, information), out);
            }
        } else if syndrome != 0 {
            // The frozen weight-2 leader of the even-syndrome class: the
            // lowest position whose value XOR the syndrome is a different
            // nonzero value, paired with that value's position. Every
            // nonzero r-bit value occurs among the Hamming positions, so
            // the pair always exists and its own syndrome is exactly `s`.
            let first = (0..last)
                .find(|&t| table.values[t] ^ syndrome != 0)
                .expect("syndrome nonzero implies some position differs");
            let other = position_of(table.values[first] ^ syndrome, information);
            debug_assert_ne!(first, other);
            flip(first, out);
            flip(other, out);
        }
    } else if syndrome != 0 {
        flip(position_of(syndrome, information), out);
    }
    Ok(())
}

/// The position whose check value is `s`, for `s ≠ 0`.
///
/// Check values are ordered: every non-power-of-two value ascending over
/// the information positions, then the powers of two over the `r` check
/// positions. `s − 2 − floor(log2 s)` is the rank of a non-power-of-two
/// value in that ascending sequence, and a power of two lands at
/// `information + log2 s`.
fn position_of(s: u32, information: usize) -> usize {
    if s & s.wrapping_sub(1) == 0 {
        information + s.trailing_zeros() as usize
    } else {
        (s - 2 - (31 - s.leading_zeros())) as usize
    }
}

/// Flips one residue of `out`.
fn flip(position: usize, out: &mut [u32]) {
    out[position] ^= 1;
}

/// Length validation shared by both strategies, before anything is written.
fn validate(costs: &[f64], out: &[u32], n: usize) -> Result<(), DecodeError> {
    if costs.len() != 2 * n {
        return Err(DecodeError::LengthMismatch {
            expected: 2 * n,
            found: costs.len(),
        });
    }
    if out.len() != n {
        return Err(DecodeError::LengthMismatch {
            expected: n,
            found: out.len(),
        });
    }
    Ok(())
}

/// `Σ_t costs[2t + c_t]`, coordinates in ascending order — the fixed
/// summation order that makes two peers bit-identical.
fn cost_of(costs: &[f64], codeword: &[u32]) -> f64 {
    let mut total = 0.0;
    for (t, &bit) in codeword.iter().enumerate() {
        total += costs[2 * t + bit as usize];
    }
    total
}

/// XORs one generator row's set bits into a residue buffer.
pub(crate) fn xor_row_into(generator: &BitMatrix, row: usize, out: &mut [u32]) {
    for (w, &word) in generator.row(row).iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            out[w * 64 + bit] ^= 1;
            bits &= bits - 1;
        }
    }
}
