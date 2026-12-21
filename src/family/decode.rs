//! The `decode_costs` strategies, and nothing else.
//!
//! Every strategy writes a *codeword* — residues the code contains — never a
//! raw hard decision; the lattice layer lifts whatever arrives, so a
//! non-codeword residue vector would silently leave the lattice.
//!
//! [`Strategy::Exhaustive`] and [`Strategy::Wagner`] provably minimize
//! `Σ_t costs[2t + c_t]` and are the strategies entitled to the
//! maximum-likelihood label. [`Strategy::Syndrome`] and [`Strategy::Plotkin`]
//! are bounded-distance strategies — honest about not guaranteeing the global
//! cost minimum across all inputs.
//!
//! Arithmetic discipline: costs are only added, subtracted, compared, and
//! negated (fixed coordinate order); every other quantity here is an integer.
//! Two peers on different architectures run these functions bit-identically.

// Index arithmetic narrows `u32` shift results into `usize` on values bounded
// by the code length and byte count; every conversion is exact for every
// reachable input.
#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]

use gfm::bits::BitMatrix;
use lattica_engine::DecodeError;

/// How a binary code decodes a cost table.
///
/// The split is the honesty contract: [`Strategy::Exhaustive`] and
/// [`Strategy::Wagner`] are maximum-likelihood through
/// [`ConstructionA`](lattica_engine::ConstructionA); [`Strategy::Syndrome`]
/// and [`Strategy::Plotkin`] are bounded-distance decoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Strategy {
    /// Enumerate all codewords in Gray order and keep the cost minimum; ties
    /// keep the smallest message index. Provably minimizing, so
    /// maximum-likelihood. Available only below the codebook and work ceilings.
    Exhaustive,
    /// Hard-decision residues, syndrome, and a complete coset-leader lookup.
    /// Correct within `(d − 1) / 2`; beyond that, a deterministic codeword
    /// that is *not* claimed to be the cost minimum. Available only for the
    /// Hamming families (weight `<= 1` leaders for plain Hamming; weight `<= 2`
    /// frozen leaders for extended Hamming).
    Syndrome,
    /// Exact `O(n)` Wagner maximum-likelihood decoding for full-space and
    /// single-parity-check codes. Ties go to zero and then to the lowest
    /// coordinate index; provably minimizing, so maximum-likelihood.
    Wagner,
    /// Recursive soft min-sum Plotkin `(u | u ^ v)` decoding for Reed–Muller
    /// codes `RM(r, m)`. Runs in `O(n log n)` with full Euclidean packing
    /// radius `sqrt(2^(m - r)) / 2`, without claiming global ML optimality.
    Plotkin,
}

/// Which `O(n)` exact ML rule [`Strategy::Wagner`] executes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WagnerKind {
    Full,
    SingleParityCheck,
}

/// `log2` of the largest codebook the exhaustive strategy will enumerate.
pub const EXHAUSTIVE_CEILING_LOG: u32 = 20;

/// The codebook ceiling itself, as a codeword count.
pub const EXHAUSTIVE_CEILING: u128 = 1 << EXHAUSTIVE_CEILING_LOG;

/// Largest symbol-evaluation work product `length * 2^dimension` admitted by
/// exhaustive decoders and [`BinaryCode::minimum_distance`](super::BinaryCode::minimum_distance).
pub const EXHAUSTIVE_WORK_CEILING: u128 = 1 << 25;

/// The per-position syndrome table of a Hamming family.
///
/// `values[t]` is the check value position `t` contributes when its bit is set.
/// Positions `0..information` are information positions carrying the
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
/// Ties keep the codeword of the smallest message index. Non-finite costs and
/// cost sums that overflow `f64` are rejected before `out` is modified.
///
/// # Errors
///
/// - [`DecodeError::LengthMismatch`] when `costs` is not `2 · n` entries or
///   `out` is not `n` entries.
/// - [`DecodeError::NonFinite`] when any cost is `NaN` or infinite.
/// - [`DecodeError::CoordinateOutOfRange`] when the worst-case codeword cost
///   sum could overflow `f64`.
///
/// A rejected call leaves `out` untouched.
pub(crate) fn exhaustive(
    generator: &BitMatrix,
    costs: &[f64],
    out: &mut [u32],
) -> Result<(), DecodeError> {
    let k = generator.rows();
    let n = generator.cols();
    validate(costs, out, n)?;

    // Reject potential finite-sum overflow before mutating `out` so every error
    // path leaves `out` untouched and finite comparison stays well-defined.
    let mut worst_abs_sum = 0.0_f64;
    for t in 0..n {
        let c0 = costs[2 * t].abs();
        let c1 = costs[2 * t + 1].abs();
        worst_abs_sum += c0.max(c1);
        if !worst_abs_sum.is_finite() {
            let index = if c1 > c0 { 2 * t + 1 } else { 2 * t };
            return Err(DecodeError::CoordinateOutOfRange { index });
        }
    }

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
        let wins = match cost.total_cmp(&best) {
            core::cmp::Ordering::Less => true,
            core::cmp::Ordering::Equal => message < best_message,
            core::cmp::Ordering::Greater => false,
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
/// - plain Hamming: syndrome `s ≠ 0` flips `pos(s)`; `s = 0` corrects nothing.
/// - extended Hamming: an odd pattern with `s ≠ 0` flips `pos(s)` (single
///   error); odd with `s = 0` flips the parity position; even with `s ≠ 0`
///   flips the two positions `a` and `pos(values[a] XOR s)`, where `a` is the
///   lowest position with `values[a] XOR s ≠ 0` — the frozen weight-2 leader of
///   that syndrome class; even with `s = 0` corrects nothing.
///
/// The leader table is complete, so the output is always a codeword.
///
/// # Errors
///
/// [`DecodeError::LengthMismatch`] and [`DecodeError::NonFinite`] under the
/// same conditions as [`exhaustive`]; nothing is written in either case.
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

/// Exact `O(n)` Wagner maximum-likelihood decode for `full` and
/// `single_parity_check` codes.
///
/// Ties go to `0`; for single parity check, parity-flip ties go to the lowest
/// coordinate index.
///
/// # Errors
///
/// - [`DecodeError::LengthMismatch`] when `costs` is not `2 · n` or `out` is
///   not `n`.
/// - [`DecodeError::NonFinite`] when any cost is `NaN` or infinite.
/// - [`DecodeError::CoordinateOutOfRange`] when any cost difference overflows
///   `f64`.
///
/// A rejected call leaves `out` untouched.
pub(crate) fn wagner(
    n: usize,
    kind: WagnerKind,
    costs: &[f64],
    out: &mut [u32],
) -> Result<(), DecodeError> {
    validate(costs, out, n)?;

    match kind {
        WagnerKind::Full => {
            for (t, slot) in out.iter_mut().enumerate() {
                *slot = u32::from(costs[2 * t] > costs[2 * t + 1]);
            }
        }
        WagnerKind::SingleParityCheck => {
            for t in 0..n {
                if !(costs[2 * t + 1] - costs[2 * t]).is_finite() {
                    return Err(DecodeError::CoordinateOutOfRange { index: 2 * t });
                }
            }
            let mut parity = 0u32;
            let mut best_t = 0usize;
            let mut best_penalty = f64::INFINITY;
            for (t, slot) in out.iter_mut().enumerate() {
                let bit = u32::from(costs[2 * t] > costs[2 * t + 1]);
                *slot = bit;
                parity ^= bit;
                let penalty = (costs[2 * t + 1] - costs[2 * t]).abs();
                if penalty < best_penalty {
                    best_penalty = penalty;
                    best_t = t;
                }
            }
            if parity == 1 {
                out[best_t] ^= 1;
            }
        }
    }
    Ok(())
}

/// Exact maximum-likelihood decode for `RM(1, m)` via an in-place Fast
/// Walsh–Hadamard Transform.
///
/// Matches the frozen `RM(1, m)` generator convention (`row 0` all-ones,
/// `row i` bit `i - 1` of coordinate `t`), so codeword bits satisfy
/// `c(t) = a_0 ^ popcount(u & t) mod 2` for message `msg = 2*u + a_0`.
/// Ties keep the codeword of the smallest message index.
///
/// Uses sized stack buckets bounded by `BINARY_MAX_LENGTH` (`1024`) with zero
/// heap allocation.
///
/// # Errors
///
/// - [`DecodeError::LengthMismatch`] when `costs` is not `2 · n` or `out` is
///   not `n`.
/// - [`DecodeError::NonFinite`] when any cost is `NaN` or infinite.
/// - [`DecodeError::CoordinateOutOfRange`] when any cost difference or
///   worst-case sum could overflow `f64`.
///
/// A rejected call leaves `out` untouched.
pub(crate) fn rm1_fwht(m: u32, costs: &[f64], out: &mut [u32]) -> Result<(), DecodeError> {
    let n = 1usize << m;
    validate(costs, out, n)?;
    match n {
        0..=32 => rm1_fwht_with::<32>(n, costs, out),
        33..=64 => rm1_fwht_with::<64>(n, costs, out),
        65..=256 => rm1_fwht_with::<256>(n, costs, out),
        _ => rm1_fwht_with::<{ super::BINARY_MAX_LENGTH }>(n, costs, out),
    }
}

fn rm1_fwht_with<const N: usize>(
    n: usize,
    costs: &[f64],
    out: &mut [u32],
) -> Result<(), DecodeError> {
    let mut work = [0.0_f64; N];
    let mut worst_abs_sum = 0.0_f64;
    let mut worst_diff_sum = 0.0_f64;
    for (t, slot) in work[..n].iter_mut().enumerate() {
        let c0 = costs[2 * t];
        let c1 = costs[2 * t + 1];
        let a0 = c0.abs();
        let a1 = c1.abs();
        worst_abs_sum += a0.max(a1);
        if !worst_abs_sum.is_finite() {
            let index = if a1 > a0 { 2 * t + 1 } else { 2 * t };
            return Err(DecodeError::CoordinateOutOfRange { index });
        }
        let diff = c1 - c0;
        if !diff.is_finite() {
            return Err(DecodeError::CoordinateOutOfRange { index: 2 * t });
        }
        worst_diff_sum += diff.abs();
        if !worst_diff_sum.is_finite() {
            return Err(DecodeError::CoordinateOutOfRange { index: 2 * t });
        }
        *slot = diff;
    }

    let spectrum = &mut work[..n];
    let mut step = 1usize;
    while step < n {
        for chunk in spectrum.chunks_exact_mut(step * 2) {
            let (lo, hi) = chunk.split_at_mut(step);
            for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
                let x = *a;
                let y = *b;
                *a = x + y;
                *b = x - y;
            }
        }
        step *= 2;
    }

    // Iterate `u` ascending so strict `>` keeps the smallest message index `2*u + a_0`.
    let mut best_mag = -1.0_f64;
    let mut best_u = 0usize;
    let mut best_a0 = 0u32;
    for (u, &val) in spectrum.iter().enumerate() {
        let mag = val.abs();
        if mag > best_mag {
            best_mag = mag;
            best_u = u;
            best_a0 = u32::from(val < 0.0);
        }
    }

    for (t, slot) in out.iter_mut().enumerate() {
        *slot = best_a0 ^ ((t & best_u).count_ones() & 1);
    }
    Ok(())
}

/// Recursive soft min-sum Plotkin `(u | u ^ v)` decoder for `RM(r, m)`.
///
/// Uses sized stack workspaces bounded by `1 << 10 = 1024` coordinates, zero
/// heap allocation, and deterministic `K4`-compliant arithmetic.
///
/// # Errors
///
/// - [`DecodeError::LengthMismatch`] when `costs` is not `2 · n` or `out` is
///   not `n`.
/// - [`DecodeError::NonFinite`] when any cost is `NaN` or infinite.
/// - [`DecodeError::CoordinateOutOfRange`] when any cost difference or
///   worst-case LLR sum could overflow `f64`.
///
/// A rejected call leaves `out` untouched.
pub(crate) fn plotkin(r: u32, m: u32, costs: &[f64], out: &mut [u32]) -> Result<(), DecodeError> {
    let n = 1usize << m;
    validate(costs, out, n)?;
    match n {
        0..=32 => plotkin_with::<32>(r, m, n, costs, out),
        33..=64 => plotkin_with::<64>(r, m, n, costs, out),
        65..=256 => plotkin_with::<256>(r, m, n, costs, out),
        _ => plotkin_with::<{ super::BINARY_MAX_LENGTH }>(r, m, n, costs, out),
    }
}

fn plotkin_with<const N: usize>(
    r: u32,
    m: u32,
    n: usize,
    costs: &[f64],
    out: &mut [u32],
) -> Result<(), DecodeError> {
    let mut llr = [0.0_f64; N];
    let mut worst_abs_sum = 0.0_f64;
    for (t, slot) in llr[..n].iter_mut().enumerate() {
        let diff = costs[2 * t + 1] - costs[2 * t];
        if !diff.is_finite() {
            return Err(DecodeError::CoordinateOutOfRange { index: 2 * t });
        }
        worst_abs_sum += diff.abs();
        if !worst_abs_sum.is_finite() {
            return Err(DecodeError::CoordinateOutOfRange { index: 2 * t });
        }
        *slot = diff;
    }

    let mut work = [0.0_f64; N];
    plotkin_rec(r, m, &llr[..n], &mut work[..n], out);
    Ok(())
}

/// Recursive min-sum Plotkin core over pre-validated finite LLRs (`cost(1) - cost(0)`).
fn plotkin_rec(r: u32, m: u32, llr: &[f64], work: &mut [f64], out: &mut [u32]) {
    let len = llr.len();
    if r == 0 {
        let mut sum = 0.0_f64;
        for &val in llr {
            sum += val;
        }
        out.fill(u32::from(sum < 0.0));
        return;
    }
    if r == m {
        for (slot, &val) in out.iter_mut().zip(llr) {
            *slot = u32::from(val < 0.0);
        }
        return;
    }
    if r + 1 == m {
        let mut parity = 0u32;
        let mut best_t = 0usize;
        let mut best_abs = f64::INFINITY;
        for (t, (slot, &val)) in out.iter_mut().zip(llr).enumerate() {
            let bit = u32::from(val < 0.0);
            *slot = bit;
            parity ^= bit;
            let mag = val.abs();
            if mag < best_abs {
                best_abs = mag;
                best_t = t;
            }
        }
        if parity == 1 {
            out[best_t] ^= 1;
        }
        return;
    }

    let half = len / 2;
    let (cur_work, child_work) = work.split_at_mut(half);
    let (out_u, out_v) = out.split_at_mut(half);

    for (t, slot) in cur_work.iter_mut().enumerate() {
        let a = llr[t];
        let b = llr[t + half];
        let mag = a.abs().min(b.abs());
        let neg = (a < 0.0) ^ (b < 0.0);
        *slot = if neg { -mag } else { mag };
    }
    plotkin_rec(r - 1, m - 1, cur_work, child_work, out_v);

    for (t, slot) in cur_work.iter_mut().enumerate() {
        *slot = if out_v[t] == 0 {
            llr[t] + llr[t + half]
        } else {
            llr[t] - llr[t + half]
        };
    }
    plotkin_rec(r, m - 1, cur_work, child_work, out_u);

    for (v_slot, &u_bit) in out_v.iter_mut().zip(out_u.iter()) {
        *v_slot ^= u_bit;
    }
}

/// The position whose check value is `s`, for `s ≠ 0`.
fn position_of(s: u32, information: usize) -> usize {
    if s & s.wrapping_sub(1) == 0 {
        information + s.trailing_zeros() as usize
    } else {
        (s - 2 - s.ilog2()) as usize
    }
}

/// Flips one residue of `out`.
fn flip(position: usize, out: &mut [u32]) {
    out[position] ^= 1;
}

/// Length and finiteness validation shared by both strategies, before anything
/// is written to `out`.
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
    if let Some(index) = costs.iter().position(|cost| !cost.is_finite()) {
        return Err(DecodeError::NonFinite { index });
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

/// XORs one byte-packed generator row's set bits into a residue buffer.
pub(crate) fn xor_row_into(generator: &BitMatrix, row: usize, out: &mut [u32]) {
    for (byte_index, &byte) in generator.row(row).iter().enumerate() {
        let mut bits = byte;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            out[byte_index * 8 + bit] ^= 1;
            bits &= bits - 1;
        }
    }
}
