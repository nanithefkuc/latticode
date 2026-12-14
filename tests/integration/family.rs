//! The binary-family acceptance battery: decode agreement against the
//! independent oracle, the syndrome/exhaustive radius contract, coset-leader
//! completeness, membership against rank, closure, published family
//! parameters, resource limits, and strategy labeling.

#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]

use gfm::bits::{BitMatrix, Ple, PleScratch};
use lattica_engine::{CodeMembership, DecodeError};
use latticode::{BinaryCode, CodecError, ConfigError, Strategy};

use crate::oracles::{CostRng, argmin, codewords, pack_u64_rows_to_bytes, packed_generator_words};

/// A random full-rank `[I | R]` generator: `k` identity columns keep the
/// rank at `k` for any random tail.
fn random_generator(rng: &mut CostRng, k: usize, tail: usize) -> BitMatrix {
    let n = k + tail;
    let row_bytes = n.div_ceil(8);
    let mut bytes = vec![0_u8; k * row_bytes];
    for row in 0..k {
        bytes[row * row_bytes + row / 8] |= 1 << (row % 8);
        for t in k..n {
            if rng.next_bit() {
                bytes[row * row_bytes + t / 8] |= 1 << (t % 8);
            }
        }
    }
    BitMatrix::from_rows(k, n, &bytes).expect("packed shape matches")
}

impl CostRng {
    fn next_bit(&mut self) -> bool {
        self.next_u64() & 1 == 1
    }
}

/// Every family instance the decode battery covers.
fn instances() -> Vec<(String, BinaryCode)> {
    let mut list = Vec::new();
    for r in 2..=4 {
        list.push((
            format!("hamming{r}"),
            BinaryCode::hamming(r)
                .unwrap()
                .with_strategy_exhaustive()
                .unwrap(),
        ));
        list.push((
            format!("extended{r}"),
            BinaryCode::extended_hamming(r)
                .unwrap()
                .with_strategy_exhaustive()
                .unwrap(),
        ));
    }
    for m in 1..=4 {
        list.push((format!("rm{m}"), BinaryCode::reed_muller1(m).unwrap()));
    }
    list
}

#[test]
fn exhaustive_decode_matches_the_oracle_on_random_costs() {
    for (name, code) in instances() {
        let (k, n) = (code.dimension(), code.length());
        let words = packed_generator_words(&code);
        let list = codewords(k, n, &words);
        let mut rng = CostRng::new(0xC0DE_0000 | k as u64);
        for round in 0..16 {
            let mut costs = vec![0.0_f64; 2 * n];
            rng.fill(&mut costs);
            let mut out = vec![0_u32; n];
            code.decode_costs(&costs, &mut out).unwrap();
            assert_eq!(out, list[argmin(&list, &costs)], "{name} round {round}");
        }
    }
}

#[test]
fn exhaustive_decode_matches_the_oracle_for_random_generators() {
    let mut rng = CostRng::new(0x5EED_0042);
    for k in 1..=8_usize {
        for tail in 0..=8_usize {
            for _round in 0..4 {
                let generator = random_generator(&mut rng, k, tail);
                let n = generator.cols();
                let code = BinaryCode::from_generator(generator).unwrap();
                let words = packed_generator_words(&code);
                let list = codewords(code.dimension(), n, &words);
                let mut costs = vec![0.0_f64; 2 * n];
                rng.fill(&mut costs);
                let mut out = vec![0_u32; n];
                code.decode_costs(&costs, &mut out).unwrap();
                assert_eq!(out, list[argmin(&list, &costs)], "k={k} tail={tail}");
            }
        }
    }
}

#[test]
fn encode_matches_the_oracle_codeword_list() {
    for (name, code) in instances() {
        let (k, n) = (code.dimension(), code.length());
        let words = packed_generator_words(&code);
        let list = codewords(k, n, &words);
        for message in 0..(1_u64 << k) {
            let mut out = vec![0_u32; n];
            code.encode_u128(u128::from(message), &mut out).unwrap();
            assert_eq!(out, list[message as usize], "{name} message {message}");
        }
    }
}

#[test]
fn syndrome_agrees_with_exhaustive_within_the_correction_radius() {
    for r in 2..=4u32 {
        for extended in [false, true] {
            let syndrome_code = if extended {
                BinaryCode::extended_hamming(r).unwrap()
            } else {
                BinaryCode::hamming(r).unwrap()
            };
            let exhaustive = syndrome_code.clone().with_strategy_exhaustive().unwrap();
            assert_eq!(syndrome_code.strategy(), Strategy::Syndrome);
            assert!(!syndrome_code.is_maximum_likelihood());
            assert!(exhaustive.is_maximum_likelihood());

            let (k, n) = (syndrome_code.dimension(), syndrome_code.length());
            let mut rng = CostRng::new(0x1234_0000 | u64::from(r));
            for _round in 0..64 {
                let message = rng.next_u64() & ((1 << k) - 1);
                let mut sent = vec![0_u32; n];
                syndrome_code
                    .encode_u128(u128::from(message), &mut sent)
                    .unwrap();
                let mut received = sent.clone();
                if rng.next_bit() {
                    let position = (rng.next_u64() as usize) % n;
                    received[position] ^= 1;
                }
                let mut costs = vec![0.0_f64; 2 * n];
                for t in 0..n {
                    costs[2 * t + received[t] as usize] = 0.0;
                    costs[2 * t + (1 - received[t] as usize)] = 1.0;
                }
                let mut via_syndrome = vec![0_u32; n];
                syndrome_code
                    .decode_costs(&costs, &mut via_syndrome)
                    .unwrap();
                let mut via_exhaustive = vec![0_u32; n];
                exhaustive
                    .decode_costs(&costs, &mut via_exhaustive)
                    .unwrap();
                assert_eq!(via_syndrome, sent, "corrected, r={r} extended={extended}");
                assert_eq!(
                    via_syndrome, via_exhaustive,
                    "strategies agree within radius, r={r} extended={extended}"
                );
            }
        }
    }
}

#[test]
fn every_syndrome_class_has_a_distinct_leader() {
    let decode_pattern = |code: &BinaryCode, y: u128, n: usize| -> Vec<u32> {
        let mut costs = vec![1.0_f64; 2 * n];
        for t in 0..n {
            if y >> t & 1 == 1 {
                costs[2 * t + 1] = 0.0;
                costs[2 * t] = 1.0;
            } else {
                costs[2 * t] = 0.0;
                costs[2 * t + 1] = 1.0;
            }
        }
        let mut out = vec![0_u32; n];
        code.decode_costs(&costs, &mut out).unwrap();
        out
    };

    for r in 2..=4u32 {
        let code = BinaryCode::hamming(r).unwrap();
        let n = code.length();
        let mut leaders = Vec::new();
        for y in 0..(1_u128 << n) {
            let out = decode_pattern(&code, y, n);
            assert!(code.contains(&out), "r={r}: output must be a codeword");
            let leader: Vec<u32> = (0..n)
                .map(|t| u32::from((y >> t & 1) as u8) ^ out[t])
                .collect();
            let weight: u32 = leader.iter().sum();
            assert!(weight <= 1, "r={r}: leader weight {weight} at y={y}");
            if !leaders.contains(&leader) {
                leaders.push(leader);
            }
        }
        assert_eq!(leaders.len(), 1 << r, "r={r}: leader table size");
    }

    for r in 2..=4u32 {
        let code = BinaryCode::extended_hamming(r).unwrap();
        let n = code.length();
        let mut leaders = Vec::new();
        for y in 0..(1_u128 << n) {
            let out = decode_pattern(&code, y, n);
            assert!(code.contains(&out), "r={r}: output must be a codeword");
            let leader: Vec<u32> = (0..n)
                .map(|t| u32::from((y >> t & 1) as u8) ^ out[t])
                .collect();
            let weight: u32 = leader.iter().sum();
            assert!(weight <= 2, "r={r}: leader weight {weight} at y={y}");
            if !leaders.contains(&leader) {
                leaders.push(leader);
            }
        }
        assert_eq!(leaders.len(), 1 << (r + 1), "r={r}: leader table size");
    }
}

#[test]
fn membership_agrees_with_rank_augmentation() {
    let mut rng = CostRng::new(0x9E5_EED01);
    for (name, code) in instances() {
        let (k, n) = (code.dimension(), code.length());
        let row_bytes = n.div_ceil(8);
        let mut base_bytes = Vec::with_capacity(k * row_bytes);
        for row in 0..k {
            base_bytes.extend_from_slice(code.generator().row(row));
        }
        for _round in 0..32 {
            let mut x_bytes = vec![0_u8; row_bytes];
            for t in 0..n {
                if rng.next_bit() {
                    x_bytes[t / 8] |= 1 << (t % 8);
                }
            }
            let mut augmented = base_bytes.clone();
            augmented.extend_from_slice(&x_bytes);
            let matrix = BitMatrix::from_rows(k + 1, n, &augmented).unwrap();
            let mut scratch = PleScratch::new();
            let rank = Ple::decompose(matrix, &mut scratch).rank();
            let residues: Vec<u32> = (0..n)
                .map(|t| u32::from((x_bytes[t / 8] >> (t % 8)) & 1))
                .collect();
            assert_eq!(
                code.contains(&residues),
                rank == k,
                "{name} disagreement at {residues:?}"
            );
        }
    }
}

#[test]
fn lifted_codewords_are_additively_closed() {
    let mut rng = CostRng::new(0xC10_5EED);
    for (name, code) in instances() {
        let (k, n) = (code.dimension(), code.length());
        for _round in 0..64 {
            let u1 = rng.next_u64() & ((1 << k) - 1);
            let u2 = rng.next_u64() & ((1 << k) - 1);
            let (mut c1, mut c2) = (vec![0_u32; n], vec![0_u32; n]);
            code.encode_u128(u128::from(u1), &mut c1).unwrap();
            code.encode_u128(u128::from(u2), &mut c2).unwrap();
            let sum: Vec<u32> = c1.iter().zip(&c2).map(|(&a, &b)| a ^ b).collect();
            assert!(code.contains(&sum), "{name}: lift not closed under XOR");
            let mut expected = vec![0_u32; n];
            code.encode_u128(u128::from(u1 ^ u2), &mut expected)
                .unwrap();
            assert_eq!(sum, expected, "{name}: XOR is not the message XOR");
        }
    }
}

#[test]
fn named_families_reproduce_the_published_parameters() {
    for r in 2..=6u32 {
        let n = (1 << r) - 1;
        let code = BinaryCode::hamming(r).unwrap();
        assert_eq!(code.length(), n, "hamming({r}) length");
        assert_eq!(code.dimension(), n - r as usize, "hamming({r}) dimension");
        assert_eq!(code.cardinality(), 1 << (n - r as usize));
        assert!(!code.parity().is_square() || code.parity().rows() == code.parity().cols());

        let ext = BinaryCode::extended_hamming(r).unwrap();
        assert_eq!(ext.length(), 1 << r, "extended({r}) length");
        assert_eq!(
            ext.dimension(),
            (1 << r) - r as usize - 1,
            "extended({r}) dim"
        );

        if r <= 4 {
            assert_eq!(
                code.minimum_distance().unwrap(),
                Some(3),
                "hamming({r}) distance"
            );
            assert_eq!(
                ext.minimum_distance().unwrap(),
                Some(4),
                "extended({r}) distance"
            );
        } else {
            assert!(matches!(
                code.minimum_distance(),
                Err(ConfigError::CodebookTooLarge { .. })
            ));
        }
    }
    for m in 1..=5u32 {
        let code = BinaryCode::reed_muller1(m).unwrap();
        assert_eq!(code.length(), 1 << m, "rm({m}) length");
        assert_eq!(code.dimension(), m as usize + 1, "rm({m}) dimension");
        assert_eq!(
            code.minimum_distance().unwrap(),
            Some(1 << (m - 1)),
            "rm({m}) distance"
        );
    }

    let rm10 = BinaryCode::reed_muller1(10).unwrap();
    assert_eq!(rm10.length(), 1024);
    assert_eq!(rm10.dimension(), 11);
}

#[test]
fn extended_hamming_rows_are_even_weight() {
    for r in 2..=6u32 {
        let code = BinaryCode::extended_hamming(r).unwrap();
        for row in 0..code.dimension() {
            let weight: u32 = code
                .generator()
                .row(row)
                .iter()
                .map(|byte| byte.count_ones())
                .sum();
            assert_eq!(weight % 2, 0, "extended({r}) row {row} is odd-weight");
        }
    }
}

#[test]
fn from_generator_normalizes_dependent_rows() {
    let bytes = pack_u64_rows_to_bytes(2, 2, &[0b11, 0b11]);
    let duplicated = BitMatrix::from_rows(2, 2, &bytes).unwrap();
    let code = BinaryCode::from_generator(duplicated).unwrap();
    assert_eq!(code.dimension(), 1);
    assert_eq!(code.length(), 2);
    assert_eq!(code.cardinality(), 2);
    assert!(code.contains(&[1, 1]));
    assert!(!code.contains(&[1, 0]));
    assert!(!code.contains(&[2, 0]));
    assert!(!code.contains(&[1]));
}

#[test]
fn configuration_errors_name_their_limits() {
    assert_eq!(
        BinaryCode::hamming(1).unwrap_err(),
        ConfigError::UnsupportedOrder { order: 1, max: 6 }
    );
    assert_eq!(
        BinaryCode::hamming(7).unwrap_err(),
        ConfigError::UnsupportedOrder { order: 7, max: 6 }
    );
    assert_eq!(
        BinaryCode::reed_muller1(0).unwrap_err(),
        ConfigError::UnsupportedOrder { order: 0, max: 10 }
    );
    assert_eq!(
        BinaryCode::reed_muller1(11).unwrap_err(),
        ConfigError::UnsupportedOrder { order: 11, max: 10 }
    );

    // Zero columns or length/rows exceeding BINARY_MAX_LENGTH are rejected
    // before elimination.
    assert_eq!(
        BinaryCode::from_generator(BitMatrix::zeros(1, 0).unwrap()).unwrap_err(),
        ConfigError::Degenerate
    );
    assert_eq!(
        BinaryCode::from_generator(BitMatrix::zeros(1, 1025).unwrap()).unwrap_err(),
        ConfigError::ParameterTooLarge {
            value: 1025,
            max: 1024
        }
    );
    assert_eq!(
        BinaryCode::from_generator(BitMatrix::zeros(1025, 4).unwrap()).unwrap_err(),
        ConfigError::ParameterTooLarge {
            value: 1025,
            max: 1024
        }
    );

    // A rank-21 generator exceeds the exhaustive ceiling.
    let mut words = vec![0_u64; 21];
    for (row, word) in words.iter_mut().enumerate() {
        *word |= 1 << row;
    }
    let over = BitMatrix::from_rows(21, 42, &pack_u64_rows_to_bytes(21, 42, &words)).unwrap();
    match BinaryCode::from_generator(over).unwrap_err() {
        ConfigError::CodebookTooLarge { codewords, ceiling } => {
            assert_eq!(codewords, 1 << 21);
            assert_eq!(ceiling, 1 << 20);
        }
        err => panic!("expected CodebookTooLarge, got {err:?}"),
    }

    // Work budget ceiling: k = 19, n = 64 fits 2^25 exactly; n = 65 exceeds it.
    let mut fit_gen = BitMatrix::zeros(19, 64).unwrap();
    let mut over_work_gen = BitMatrix::zeros(19, 65).unwrap();
    for r in 0..19 {
        fit_gen.set(r, r, true);
        over_work_gen.set(r, r, true);
    }
    assert!(BinaryCode::from_generator(fit_gen).is_ok());
    assert_eq!(
        BinaryCode::from_generator(over_work_gen).unwrap_err(),
        ConfigError::WorkBudgetTooLarge {
            work: 65 * (1u128 << 19),
            ceiling: 1 << 25
        }
    );

    // Hamming r = 6 cannot switch to exhaustive (2^57 codewords).
    match BinaryCode::hamming(6)
        .unwrap()
        .with_strategy_exhaustive()
        .unwrap_err()
    {
        ConfigError::CodebookTooLarge { codewords, .. } => assert_eq!(codewords, 1 << 57),
        err => panic!("expected CodebookTooLarge, got {err:?}"),
    }

    // Reed–Muller has no closed-form coset-leader table.
    assert_eq!(
        BinaryCode::reed_muller1(3)
            .unwrap()
            .with_strategy_syndrome()
            .unwrap_err(),
        ConfigError::StrategyUnavailable
    );
}

#[test]
fn encode_rejects_format_violations_without_writing() {
    let code = BinaryCode::extended_hamming(3).unwrap();
    let mut out = vec![7_u32; 8];

    // Stray bit at or above the dimension (both low and high u64 lanes).
    let err = code.encode_into(&[0b1_0000], &mut out).unwrap_err();
    assert_eq!(
        err,
        CodecError::MessageBits {
            bit: 4,
            dimension: 4
        }
    );
    assert_eq!(out, vec![7; 8], "out untouched");

    let err = code.encode_u128(1 << 4, &mut out).unwrap_err();
    assert_eq!(
        err,
        CodecError::MessageBits {
            bit: 4,
            dimension: 4
        }
    );
    assert_eq!(out, vec![7; 8], "out untouched");

    // High bits 64..128 must not be truncated when dim <= 64.
    let err = code.encode_u128(1u128 << 64, &mut out).unwrap_err();
    assert_eq!(
        err,
        CodecError::MessageBits {
            bit: 64,
            dimension: 4
        }
    );
    assert_eq!(out, vec![7; 8], "out untouched");

    // Zero-dimension code accepts only message 0.
    let zero_code = BinaryCode::from_generator(BitMatrix::zeros(0, 5).unwrap()).unwrap();
    let mut zero_out = [5u32; 5];
    assert_eq!(
        zero_code.encode_u128(1, &mut zero_out).unwrap_err(),
        CodecError::MessageBits {
            bit: 0,
            dimension: 0
        }
    );
    assert_eq!(zero_out, [5; 5]);
    zero_code.encode_u128(0, &mut zero_out).unwrap();
    assert_eq!(zero_out, [0; 5]);

    // Wrong buffer lengths.
    assert_eq!(
        code.encode_into(&[], &mut out).unwrap_err(),
        CodecError::LengthMismatch {
            expected: 1,
            got: 0
        }
    );
    let mut short = vec![0_u32; 7];
    assert_eq!(
        code.encode_into(&[1], &mut short).unwrap_err(),
        CodecError::LengthMismatch {
            expected: 8,
            got: 7
        }
    );
    assert_eq!(
        code.encode_u128(0, &mut short).unwrap_err(),
        CodecError::LengthMismatch {
            expected: 8,
            got: 7
        }
    );
}

#[test]
fn decode_errors_leave_outputs_untouched() {
    let syndrome = BinaryCode::hamming(3).unwrap();
    let exhaustive = BinaryCode::extended_hamming(3)
        .unwrap()
        .with_strategy_exhaustive()
        .unwrap();

    let mut out7 = vec![7_u32; 7];
    assert_eq!(
        syndrome.decode_costs(&[0.0; 13], &mut out7).unwrap_err(),
        DecodeError::LengthMismatch {
            expected: 14,
            found: 13
        }
    );
    assert_eq!(out7, vec![7; 7]);

    assert_eq!(
        syndrome
            .decode_costs(&[0.0; 14], &mut out7[..6])
            .unwrap_err(),
        DecodeError::LengthMismatch {
            expected: 7,
            found: 6
        }
    );
    assert_eq!(out7, vec![7; 7]);

    // Non-finite costs are rejected by both exhaustive and syndrome strategies.
    let mut out8 = vec![9_u32; 8];
    let mut nan_at_zero = vec![0.0_f64; 16];
    nan_at_zero[0] = f64::NAN;
    assert_eq!(
        exhaustive
            .decode_costs(&nan_at_zero, &mut out8)
            .unwrap_err(),
        DecodeError::NonFinite { index: 0 }
    );
    assert_eq!(out8, vec![9; 8]);

    let mut inf_mid = vec![0.0_f64; 14];
    inf_mid[9] = f64::INFINITY;
    assert_eq!(
        syndrome.decode_costs(&inf_mid, &mut out7).unwrap_err(),
        DecodeError::NonFinite { index: 9 }
    );
    assert_eq!(out7, vec![7; 7]);

    // Finite-sum overflow is rejected before mutating `out`.
    let mut overflow_costs = vec![0.0_f64; 16];
    overflow_costs[0] = f64::MAX / 2.0;
    overflow_costs[2] = f64::MAX / 2.0;
    overflow_costs[4] = f64::MAX / 2.0;
    assert_eq!(
        exhaustive
            .decode_costs(&overflow_costs, &mut out8)
            .unwrap_err(),
        DecodeError::CoordinateOutOfRange { index: 4 }
    );
    assert_eq!(out8, vec![9; 8]);
}

#[test]
fn a_trivial_code_decodes_to_zero_and_accepts_only_zero() {
    let zero = BitMatrix::zeros(0, 5).unwrap();
    let code = BinaryCode::from_generator(zero).unwrap();
    assert_eq!(code.dimension(), 0);
    assert_eq!(code.cardinality(), 1);
    assert_eq!(code.minimum_distance().unwrap(), None);

    let mut costs = vec![0.0_f64; 10];
    CostRng::new(7).fill(&mut costs);
    let mut out = vec![9_u32; 5];
    code.decode_costs(&costs, &mut out).unwrap();
    assert_eq!(out, vec![0; 5]);
    assert!(code.contains(&[0, 0, 0, 0, 0]));
    assert!(!code.contains(&[0, 0, 1, 0, 0]));
}

#[test]
fn exhaustive_ties_keep_the_smallest_message() {
    let code = BinaryCode::extended_hamming(3)
        .unwrap()
        .with_strategy_exhaustive()
        .unwrap();
    let mut out = vec![9_u32; 8];
    code.decode_costs(&[0.0; 16], &mut out).unwrap();
    assert_eq!(out, vec![0; 8]);
}

#[test]
fn the_hard_decision_tie_goes_to_zero() {
    let code = BinaryCode::hamming(3).unwrap();
    let mut out = vec![0_u32; 7];
    code.decode_costs(&[0.5; 14], &mut out).unwrap();
    assert_eq!(out, vec![0; 7]);
}
