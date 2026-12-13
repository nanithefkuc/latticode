//! Construction A acceptance: the identity gates.
//!
//! `E_8` must fall out of the `[8,4,4]` extended Hamming code, the Golay
//! must give the Niemeier lattice (not the Leech), decode must agree with
//! brute force, and every number is recomputed by `lattica` — none stored.

// Test indices and packed values are bounded by the families under test.
// Tie detection compares exactly-dyadic sums bit-for-bit on purpose: the
// inputs are dyadic, so the sums are exact and equality is meaningful.
#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]
#![allow(clippy::cast_precision_loss, clippy::cast_sign_loss, clippy::float_cmp)]

use crate::oracles;

use lattice_engine::{CodeMembership, Quantizer};
use latticode::{BinaryCode, LatticeA, nominal_coding_gain};

use crate::oracles::CostRng;

/// `E_8` scaled by `√2` has the doubled Cartan matrix; the Construction A
/// Gram must equal it entry for entry, and the census must recompute
/// determinant 256, minimum norm 4, kissing 240 — the unscaled forms of
/// `E_8`'s 1 / 2 / 240.
#[test]
fn construction_a_of_extended_hamming_3_is_eight_times_root_e8() {
    let lattice = LatticeA::new(BinaryCode::extended_hamming(3).unwrap()).unwrap();
    let gram = lattice.gram();

    // Gram matrices are basis-dependent (this one comes from the HNF), so
    // the identity is stated through invariants — and the invariants are
    // decisive: dividing by sqrt(2) makes the lattice even unimodular of
    // rank 8 with minimum norm 2, and E_8 is the unique such lattice.
    // Unscaled, that is determinant 256, minimum norm 4, kissing 240.
    assert_eq!(gram.det().unwrap(), 256);
    let census = lattica::shortvec::census(gram, lattica::shortvec::DEFAULT_NODE_BUDGET).unwrap();
    assert_eq!(census.min_norm_sq, Some(4));
    assert_eq!(census.kissing_number, 240);
    assert_eq!(lattice.covolume().unwrap(), 16);
    assert_eq!(lattice.minimum_norm_sq().unwrap(), 4);
    assert!((lattice.rate() - 0.5).abs() < 1e-12);
}

/// The binary Golay `[24,12,8]` gives the Niemeier lattice with root system
/// `24 A_1` — **not** the Leech. The folklore that Construction A of the
/// Golay produces the Leech is false (the Leech needs `Z_4`/ternary codes
/// or the three-level construction); the recomputed kissing number is the
/// difference: 48 minimal vectors here, 196560 for the Leech.
#[test]
fn construction_a_of_the_golay_is_the_niemeier_not_the_leech() {
    let golay = BinaryCode::from_generator(golay_generator()).unwrap();
    assert_eq!(golay.length(), 24);
    assert_eq!(golay.dimension(), 12);
    // The construction is self-verifying: if the Paley matrix were wrong,
    // the minimum distance would not be 8.
    assert_eq!(golay.minimum_distance().unwrap(), 8);

    let lattice = LatticeA::new(golay).unwrap();
    let gram = lattice.gram();
    assert_eq!(gram.det().unwrap(), 1 << 24);
    let census = lattica::shortvec::census(gram, lattica::shortvec::DEFAULT_NODE_BUDGET).unwrap();
    assert_eq!(census.min_norm_sq, Some(4));
    // ±2e_i for i in 0..24: the root system 24 A_1, unscaled.
    assert_eq!(census.kissing_number, 48);
    assert_ne!(census.kissing_number, 196_560);
}

/// The quadratic-residue generator of the extended Golay code: the cyclic
/// span of the incidence vector of the residues `{1,2,3,4,6,8,9,12,13,16,18}`
/// mod 23 is the `[23,12,7]` perfect code, extended by the overall-parity
/// bit to `[24,12,8]`. Both parameters are re-checked by the caller, so a
/// wrong residue set fails loudly rather than freezing a wrong fixture.
fn golay_generator() -> gfm::bits::BitMatrix {
    const RESIDUES: [u32; 11] = [1, 2, 3, 4, 6, 8, 9, 12, 13, 16, 18];
    let mut seed = 0_u32;
    for &residue in &RESIDUES {
        seed |= 1 << residue;
    }

    // The 23 cyclic shifts of the seed span the [23, 12, 7] code.
    let mut shifts = Vec::with_capacity(23);
    let mut current = seed;
    for _ in 0..23 {
        let low = current & 1;
        current = (current >> 1) | (low << 22);
        shifts.push(u64::from(current));
    }
    let code =
        BinaryCode::from_generator(gfm::bits::BitMatrix::from_rows(23, 23, &shifts).unwrap())
            .unwrap();
    assert_eq!(code.dimension(), 12);
    assert_eq!(code.minimum_distance().unwrap(), 7);

    // Extend by the overall-parity bit: every codeword even-weight.
    let mut extended = vec![0_u64; code.dimension()];
    for (row, slot) in extended.iter_mut().enumerate() {
        let mut parity = 0_u64;
        for &word in code.generator().row(row) {
            parity ^= word;
        }
        let bit = u64::from(parity.count_ones() % 2);
        *slot = parity | (bit << 23);
    }
    gfm::bits::BitMatrix::from_rows(extended.len(), 24, &extended).unwrap()
}

/// The engine decode agrees with a brute-force box search over the
/// codeword cosets, including deliberate Voronoi-boundary points.
#[test]
fn decode_agrees_with_brute_force() {
    let cases = [
        BinaryCode::hamming(3)
            .unwrap()
            .with_strategy_exhaustive()
            .unwrap(),
        BinaryCode::extended_hamming(3)
            .unwrap()
            .with_strategy_exhaustive()
            .unwrap(),
    ];
    let mut rng = CostRng::new(0xA11_CE5);
    let mut scratch = lattice_engine::Scratch::default();

    for code in cases {
        let lattice = LatticeA::new(code.clone()).unwrap();
        let n = lattice.code().length();
        let codewords = crate_codewords(&code);
        let mut out = vec![0_i64; n];
        let mut rounds = 0;
        while rounds < 64 {
            // Dyadic targets in (-3, 3): near enough that a small box
            // around the hard decision contains the nearest lift.
            let target: Vec<f64> = (0..n)
                .map(|_| (rng.next_u64() % 49) as f64 / 8.0 - 3.0)
                .collect();
            // The brute-force oracle, exact over each coset: the nearest
            // point of `c + 2Z^n` to `x` is decided coordinatewise, so the
            // coset distance is the sum of per-coordinate distances
            // `min(delta, 2 - delta)` from `(x_t - c_t) mod 2`.
            let mut best = f64::INFINITY;
            let mut second = f64::INFINITY;
            for codeword in &codewords {
                let distance: f64 = (0..n)
                    .map(|t| {
                        let delta = (target[t] - f64::from(codeword[t])).rem_euclid(2.0);
                        let nearest = delta.min(2.0 - delta);
                        nearest * nearest
                    })
                    .sum();
                if distance < best {
                    second = best;
                    best = distance;
                } else if distance < second {
                    second = distance;
                }
            }
            // Skip exact ties: the brute force cannot reproduce the engine's
            // frozen tie rules, only the distance.
            if best == second {
                continue;
            }
            rounds += 1;
            lattice
                .quantizer()
                .nearest(&target, &mut out, &mut scratch)
                .unwrap();
            let got: f64 = (0..n).map(|t| (target[t] - out[t] as f64).powi(2)).sum();
            assert!(
                (got - best).abs() < 1e-12,
                "decode distance {got} vs brute force {best} at {target:?}"
            );
            // And the returned point is a lattice member.
            let residues: Vec<u32> = out.iter().map(|&v| (v & 1) as u32).collect();
            assert!(code.contains(&residues));
        }
    }
}

/// The engine's covolume against independent exponentiation, every family.
#[test]
fn covolume_is_two_to_the_redundancy() {
    let cases = [
        (2, BinaryCode::hamming(2).unwrap()),
        (3, BinaryCode::hamming(3).unwrap()),
        (4, BinaryCode::hamming(4).unwrap()),
        (3, BinaryCode::extended_hamming(3).unwrap()),
        (4, BinaryCode::extended_hamming(4).unwrap()),
        (3, BinaryCode::reed_muller1(3).unwrap()),
    ];
    for (r, code) in cases {
        let lattice = LatticeA::new(code).unwrap();
        let expected: u128 = 1_u128 << (lattice.code().length() - lattice.code().dimension());
        assert_eq!(lattice.covolume().unwrap(), expected, "r={r}");
    }
}

/// The nominal coding gain of the named lattices reproduces Forney's table,
/// computed, and Construction A of `[8,4,4]` inherits `E_8`'s 3.01 dB —
/// rescaling a lattice does not change `γ_c`.
#[test]
fn nominal_coding_gains_reproduce_the_published_table() {
    let table = [
        ("Z^8", lattica::named::zn::<i64>(8).unwrap(), 1.0),
        (
            "D_4",
            lattica::named::d_n::<i64>(4).unwrap(),
            2.0_f64.sqrt(),
        ),
        ("E_8", lattica::named::e8::<i64>().unwrap(), 2.0),
        (
            "BW_16",
            lattica::named::bw16::<i64>().unwrap(),
            2.0 * 2.0_f64.sqrt(),
        ),
        ("Leech", lattica::named::leech24::<i64>().unwrap(), 4.0),
    ];
    for (name, gram, expected) in table {
        let gains = nominal_coding_gain(&gram).unwrap();
        assert!(
            (gains.nominal_coding_gain - expected).abs() < 1e-9,
            "{name}: γ_c {} vs {expected}",
            gains.nominal_coding_gain
        );
        let expected_db = 10.0 * expected.log10();
        assert!(
            (gains.nominal_coding_gain_db - expected_db).abs() < 1e-9,
            "{name}: dB {} vs {expected_db}",
            gains.nominal_coding_gain_db
        );
    }

    // The D_n family across several ranks: γ_c = 2^(1 − 2/n), computed from
    // the formula and recomputed from lattica's Gram, never tabulated.
    for n in [5usize, 6, 8, 12] {
        let gram = lattica::named::d_n::<i64>(n).unwrap();
        let gains = nominal_coding_gain(&gram).unwrap();
        let expected = 2.0_f64.powf(1.0 - 2.0 / n as f64);
        assert!(
            (gains.nominal_coding_gain - expected).abs() < 1e-9,
            "D_{n}: γ_c {} vs {expected}",
            gains.nominal_coding_gain
        );
    }

    let lattice = LatticeA::new(BinaryCode::extended_hamming(3).unwrap()).unwrap();
    let gains = nominal_coding_gain(lattice.gram()).unwrap();
    let e8 = nominal_coding_gain(&lattica::named::e8::<i64>().unwrap()).unwrap();
    assert!(
        (gains.nominal_coding_gain - e8.nominal_coding_gain).abs() < 1e-12,
        "γ_c is not scale-invariant: {} vs {}",
        gains.nominal_coding_gain,
        e8.nominal_coding_gain
    );
}

/// The code's full codeword list, via the oracle's plain enumeration.
fn crate_codewords(code: &BinaryCode) -> Vec<Vec<u32>> {
    let (k, n) = (code.dimension(), code.length());
    let per_row = n.div_ceil(64);
    let mut words = Vec::with_capacity(k * per_row);
    for row in 0..k {
        words.extend_from_slice(code.generator().row(row));
    }
    oracles::codewords(k, n, &words)
}
