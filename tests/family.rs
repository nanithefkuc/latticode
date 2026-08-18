//! The binary-family acceptance battery: decode agreement against the
//! independent oracle, the syndrome/exhaustive radius contract, coset-leader
//! completeness, membership against rank, closure, the published family
//! parameters, and the strategy labeling.

// Test indices and lengths are bounded by the families under test; every
// conversion is exact.
#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]

mod oracles;

use gfm::bits::{BitMatrix, Ple, PleScratch};
use lattice_engine::CodeMembership;
use latticode::{BinaryCode, ConfigError, Strategy};

use oracles::{CostRng, argmin, codewords};

/// Packs a code's generator into the oracle's row-major words.
fn packed_generator(code: &BinaryCode) -> Vec<u64> {
    let (k, n) = (code.dimension(), code.length());
    let mut words = Vec::with_capacity(k * n.div_ceil(64));
    for row in 0..k {
        words.extend_from_slice(code.generator().row(row));
    }
    words
}

/// A random full-rank `[I | R]` generator: `k` identity columns keep the
/// rank at `k` for any random tail, so no rank normalization blurs the test.
fn random_generator(rng: &mut CostRng, k: usize, tail: usize) -> BitMatrix {
    let n = k + tail;
    let per_row = n.div_ceil(64);
    let mut words = vec![0_u64; k * per_row];
    for row in 0..k {
        words[row * per_row + row / 64] |= 1 << (row % 64);
        for t in k..n {
            if rng.next_bit() {
                words[row * per_row + t / 64] |= 1 << (t % 64);
            }
        }
    }
    BitMatrix::from_rows(k, n, &words).expect("packed shape matches")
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
        let words = packed_generator(&code);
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
                let words = packed_generator(&code);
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
        let words = packed_generator(&code);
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
                // Error weight 0 or 1: inside both families' radius.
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
    // The decode output is `y XOR leader(syndrome(y))`, so the leader is
    // observable as `y XOR output`. Over ALL 2^n received patterns the
    // leaders must be: (a) at most unit weight for the plain Hamming
    // family and at most weight 2 for the extended family, and (b) exactly
    // one per syndrome class — 2^r plain, 2^(r+1) extended. That is a
    // complete, injective coset-leader table, checked exhaustively.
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
        let base_words = packed_generator(&code);
        let per_row = n.div_ceil(64);
        for _round in 0..32 {
            let mut x = vec![0_u64; per_row];
            for t in 0..n {
                if rng.next_bit() {
                    x[t / 64] |= 1 << (t % 64);
                }
            }
            // Independent check: rank([G; x]) == k iff x is in the span.
            let mut augmented = base_words.clone();
            augmented.extend_from_slice(&x);
            let matrix = BitMatrix::from_rows(k + 1, n, &augmented).unwrap();
            let mut scratch = PleScratch::new();
            let rank = Ple::decompose(matrix, &mut scratch).rank();
            let residues: Vec<u32> = (0..n)
                .map(|t| u32::from((x[t / 64] >> (t % 64) & 1) as u8))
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

        let ext = BinaryCode::extended_hamming(r).unwrap();
        assert_eq!(ext.length(), 1 << r, "extended({r}) length");
        assert_eq!(
            ext.dimension(),
            (1 << r) - r as usize - 1,
            "extended({r}) dim"
        );

        // The distance enumeration is ceiling-bound; where it runs it must
        // reproduce the published family distances, and where it cannot, it
        // must say so rather than pretend.
        if r <= 4 {
            assert_eq!(code.minimum_distance().unwrap(), 3, "hamming({r}) distance");
            assert_eq!(ext.minimum_distance().unwrap(), 4, "extended({r}) distance");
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
            1 << (m - 1),
            "rm({m}) distance"
        );
    }
}

#[test]
fn extended_hamming_rows_are_even_weight() {
    // Construction B's precondition, on the family it will feed.
    for r in 2..=6u32 {
        let code = BinaryCode::extended_hamming(r).unwrap();
        for row in 0..code.dimension() {
            let weight: u32 = code
                .generator()
                .row(row)
                .iter()
                .map(|w| w.count_ones())
                .sum();
            assert_eq!(weight % 2, 0, "extended({r}) row {row} is odd-weight");
        }
    }
}

#[test]
fn from_generator_normalizes_dependent_rows() {
    // Two copies of one row span the repetition code {00, 11}, not a
    // rank-2 code; the normalized dimension is 1.
    let words = [0b11, 0b11];
    let duplicated = BitMatrix::from_rows(2, 2, &words).unwrap();
    let code = BinaryCode::from_generator(duplicated).unwrap();
    assert_eq!(code.dimension(), 1);
    assert_eq!(code.length(), 2);
    assert_eq!(code.cardinality(), 2);
    assert!(code.contains(&[1, 1]));
    assert!(!code.contains(&[1, 0]));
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
        ConfigError::UnsupportedOrder { order: 0, max: 19 }
    );

    // A rank-21 generator exceeds the exhaustive ceiling. n = 42 fits one
    // word per row, so the identity bits go straight in.
    let mut words = vec![0_u64; 21];
    for (row, word) in words.iter_mut().enumerate() {
        *word |= 1 << row;
    }
    let over = BitMatrix::from_rows(21, 42, &words).unwrap();
    match BinaryCode::from_generator(over).unwrap_err() {
        ConfigError::CodebookTooLarge { codewords, ceiling } => {
            assert_eq!(codewords, 1 << 21);
            assert_eq!(ceiling, 1 << 20);
        }
        err => panic!("expected CodebookTooLarge, got {err:?}"),
    }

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
    let mut out = vec![0_u32; 8];

    // Stray bit at or above the dimension.
    let err = code.encode_into(&[0b1_0000], &mut out).unwrap_err();
    assert!(matches!(
        err,
        latticode::CodecError::MessageBits {
            bit: 4,
            dimension: 4
        }
    ));
    assert!(out.iter().all(|&r| r == 0), "out untouched");

    let err = code.encode_u128(1 << 4, &mut out).unwrap_err();
    assert!(matches!(
        err,
        latticode::CodecError::MessageBits {
            bit: 4,
            dimension: 4
        }
    ));

    // Wrong buffer lengths.
    let err = code.encode_into(&[], &mut out).unwrap_err();
    assert!(matches!(
        err,
        latticode::CodecError::LengthMismatch {
            expected: 1,
            got: 0
        }
    ));
    let mut short = vec![0_u32; 7];
    let err = code.encode_into(&[1], &mut short).unwrap_err();
    assert!(matches!(
        err,
        latticode::CodecError::LengthMismatch {
            expected: 8,
            got: 7
        }
    ));
}

#[test]
fn decode_length_errors_leave_outputs_untouched() {
    let code = BinaryCode::hamming(3).unwrap();
    let mut out = vec![7_u32; 7];
    let err = code.decode_costs(&[0.0; 13], &mut out).unwrap_err();
    assert_eq!(
        err,
        lattica::error::DecodeError::LengthMismatch {
            expected: 14,
            found: 13
        }
    );
    assert!(out.iter().all(|&r| r == 7), "out untouched");

    let err = code.decode_costs(&[0.0; 14], &mut out[..6]).unwrap_err();
    assert_eq!(
        err,
        lattica::error::DecodeError::LengthMismatch {
            expected: 7,
            found: 6
        }
    );
}

#[test]
fn a_trivial_code_decodes_to_zero_and_accepts_only_zero() {
    let zero = BitMatrix::zeros(0, 5).unwrap();
    let code = BinaryCode::from_generator(zero).unwrap();
    assert_eq!(code.dimension(), 0);
    assert_eq!(code.cardinality(), 1);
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
    // All-zero costs: every codeword ties at 0.0; message 0 (the zero
    // codeword) must win.
    let code = BinaryCode::extended_hamming(3)
        .unwrap()
        .with_strategy_exhaustive()
        .unwrap();
    let mut out = vec![0_u32; 8];
    code.decode_costs(&[0.0; 16], &mut out).unwrap();
    assert_eq!(out, vec![0; 8]);

    // NaN costs never win: the tie structure above survives poisoning.
    let mut costs = vec![f64::NAN; 16];
    costs[0] = 0.0;
    costs[1] = 0.0;
    code.decode_costs(&costs, &mut out).unwrap();
    assert_eq!(out, vec![0; 8]);
}

#[test]
fn the_hard_decision_tie_goes_to_zero() {
    // Equal costs at a coordinate are a boundary; residue 0 is frozen.
    let code = BinaryCode::hamming(3).unwrap();
    let mut out = vec![0_u32; 7];
    code.decode_costs(&[0.5; 14], &mut out).unwrap();
    // Hard decision all-zero, syndrome zero: output is the zero codeword.
    assert_eq!(out, vec![0; 7]);
}
