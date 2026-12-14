//! Construction A acceptance: the identity gates, gain accounting, and limits.

#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]
#![allow(clippy::cast_precision_loss, clippy::cast_sign_loss, clippy::float_cmp)]

use lattica::basis::Gram;
use lattica::error::EnumerationError;
use lattica_engine::{CodeMembership, Quantizer};
use latticode::{BinaryCode, CodecError, ConfigError, LatticeA, nominal_coding_gain};

use crate::oracles::{self, CostRng, pack_u64_rows_to_bytes, packed_generator_words};

#[test]
fn construction_a_of_extended_hamming_3_is_eight_times_root_e8() {
    let lattice = LatticeA::new(BinaryCode::extended_hamming(3).unwrap()).unwrap();
    let gram = lattice.gram();

    assert_eq!(gram.det().unwrap(), 256);
    let census = lattica::shortvec::census(gram, lattica::shortvec::DEFAULT_NODE_BUDGET).unwrap();
    assert_eq!(census.min_norm_sq, Some(4));
    assert_eq!(census.kissing_number, 240);
    assert_eq!(lattice.covolume().unwrap(), 16);
    assert_eq!(lattice.minimum_norm_sq().unwrap(), 4);
    assert_eq!(&lattice.basis().gram().unwrap(), gram);
    assert!((lattice.rate() - 0.5).abs() < 1e-12);
}

#[test]
fn construction_a_of_the_golay_is_the_niemeier_not_the_leech() {
    let golay = BinaryCode::from_generator(golay_generator()).unwrap();
    assert_eq!(golay.length(), 24);
    assert_eq!(golay.dimension(), 12);
    assert_eq!(golay.minimum_distance().unwrap(), Some(8));

    let lattice = LatticeA::new(golay).unwrap();
    let gram = lattice.gram();
    assert_eq!(gram.det().unwrap(), 1 << 24);
    let census = lattica::shortvec::census(gram, lattica::shortvec::DEFAULT_NODE_BUDGET).unwrap();
    assert_eq!(census.min_norm_sq, Some(4));
    assert_eq!(census.kissing_number, 48);
    assert_ne!(census.kissing_number, 196_560);
}

fn golay_generator() -> gfm::bits::BitMatrix {
    const RESIDUES: [u32; 11] = [1, 2, 3, 4, 6, 8, 9, 12, 13, 16, 18];
    let mut seed = 0_u32;
    for &residue in &RESIDUES {
        seed |= 1 << residue;
    }

    let mut shifts = Vec::with_capacity(23);
    let mut current = seed;
    for _ in 0..23 {
        let low = current & 1;
        current = (current >> 1) | (low << 22);
        shifts.push(u64::from(current));
    }
    let bytes23 = pack_u64_rows_to_bytes(23, 23, &shifts);
    let code =
        BinaryCode::from_generator(gfm::bits::BitMatrix::from_rows(23, 23, &bytes23).unwrap())
            .unwrap();
    assert_eq!(code.dimension(), 12);
    assert_eq!(code.minimum_distance().unwrap(), Some(7));

    let mut extended = vec![0_u64; code.dimension()];
    for (row, slot) in extended.iter_mut().enumerate() {
        let row_bytes = code.generator().row(row);
        let mut word_bytes = [0u8; 8];
        word_bytes[..row_bytes.len()].copy_from_slice(row_bytes);
        let word = u64::from_le_bytes(word_bytes);
        let bit = u64::from(word.count_ones() % 2);
        *slot = word | (bit << 23);
    }
    let bytes24 = pack_u64_rows_to_bytes(extended.len(), 24, &extended);
    gfm::bits::BitMatrix::from_rows(extended.len(), 24, &bytes24).unwrap()
}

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
    let mut scratch = lattica_engine::Scratch::default();

    for code in cases {
        let lattice = LatticeA::new(code.clone()).unwrap();
        let n = lattice.code().length();
        let words = packed_generator_words(&code);
        let codewords = oracles::codewords(code.dimension(), n, &words);
        let mut out = vec![0_i64; n];
        let mut rounds = 0;
        while rounds < 64 {
            let target: Vec<f64> = (0..n)
                .map(|_| (rng.next_u64() % 49) as f64 / 8.0 - 3.0)
                .collect();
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
            let residues: Vec<u32> = out.iter().map(|&v| (v & 1) as u32).collect();
            assert!(code.contains(&residues));
        }
    }
}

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
        let gains = nominal_coding_gain(&gram).unwrap().unwrap();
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

    for n in [5usize, 6, 8, 12] {
        let gram = lattica::named::d_n::<i64>(n).unwrap();
        let gains = nominal_coding_gain(&gram).unwrap().unwrap();
        let expected = 2.0_f64.powf(1.0 - 2.0 / n as f64);
        assert!(
            (gains.nominal_coding_gain - expected).abs() < 1e-9,
            "D_{n}: γ_c {} vs {expected}",
            gains.nominal_coding_gain
        );
    }

    let lattice = LatticeA::new(BinaryCode::extended_hamming(3).unwrap()).unwrap();
    let gains = nominal_coding_gain(lattice.gram()).unwrap().unwrap();
    let e8 = nominal_coding_gain(&lattica::named::e8::<i64>().unwrap())
        .unwrap()
        .unwrap();
    assert!(
        (gains.nominal_coding_gain - e8.nominal_coding_gain).abs() < 1e-12,
        "γ_c is not scale-invariant: {} vs {}",
        gains.nominal_coding_gain,
        e8.nominal_coding_gain
    );
}

#[test]
fn nominal_coding_gain_handles_rank_zero_and_non_pd_forms() {
    let empty = Gram::<i64>::from_rows(0, &[]).unwrap();
    assert_eq!(nominal_coding_gain(&empty).unwrap(), None);

    let indefinite = Gram::<i64>::from_rows(2, &[1, 2, 2, 1]).unwrap();
    assert_eq!(
        nominal_coding_gain(&indefinite).unwrap_err(),
        CodecError::Enumeration(EnumerationError::NotALattice)
    );

    let singular = Gram::<i64>::from_rows(2, &[1, 1, 1, 1]).unwrap();
    assert_eq!(
        nominal_coding_gain(&singular).unwrap_err(),
        CodecError::Enumeration(EnumerationError::NotALattice)
    );
}

#[test]
fn lattice_a_enforces_stacked_max_dim() {
    let rm9 = BinaryCode::reed_muller1(9).unwrap();
    let lat9 = LatticeA::new(rm9).unwrap();
    assert_eq!(lat9.code().length(), 512);
    assert_eq!(lat9.basis().ambient_dim(), 512);

    let rm10 = BinaryCode::reed_muller1(10).unwrap();
    assert_eq!(
        LatticeA::new(rm10).unwrap_err(),
        ConfigError::ParameterTooLarge {
            value: 1035,
            max: lattica::int::MAX_DIM
        }
    );
}
