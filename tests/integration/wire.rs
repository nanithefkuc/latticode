//! Wire fingerprints: the frozen generator and message↔codeword
//! conventions, byte-pinned.
//!
//! These are format, not behavior: a changed value here is a version break
//! between two implementations of this codec. The hashes are FNV-1a over the
//! packed little-endian `u64` words of the generator, and over the packed
//! codewords of the first messages.

#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]

use latticode::BinaryCode;
use latticode::wire::{pack_bits, unpack_bits};

use crate::oracles::packed_generator_words;

/// FNV-1a over packed little-endian words.
fn fnv(words: &[u64]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &word in words {
        for byte in word.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
    }
    hash
}

/// The packed codewords of the first messages, concatenated.
fn codeword_words(code: &BinaryCode, messages: u64) -> Vec<u64> {
    let mut all = Vec::new();
    let mut residues = vec![0_u32; code.length()];
    for message in 0..messages {
        code.encode_u128(u128::from(message), &mut residues)
            .unwrap();
        let mut words = vec![0_u64; code.length().div_ceil(64)];
        pack_bits(&residues, &mut words).unwrap();
        all.extend_from_slice(&words);
    }
    all
}

#[test]
fn generator_conventions_are_frozen() {
    let cases = [
        (
            "hamming3",
            BinaryCode::hamming(3).unwrap(),
            7_532_440_473_484_223_130_u64,
        ),
        (
            "ext3",
            BinaryCode::extended_hamming(3).unwrap(),
            16_837_771_372_571_046_682,
        ),
        (
            "rm3",
            BinaryCode::reed_muller1(3).unwrap(),
            7_187_377_134_373_403_020,
        ),
        (
            "rm24",
            BinaryCode::reed_muller(2, 4).unwrap(),
            8_239_265_946_530_452_728,
        ),
        (
            "golay24",
            BinaryCode::extended_golay24().unwrap(),
            4_442_347_178_783_263_260,
        ),
        (
            "spc8",
            BinaryCode::single_parity_check(8).unwrap(),
            16_456_648_309_940_571_354,
        ),
    ];
    for (name, code, expected) in cases {
        assert_eq!(
            fnv(&packed_generator_words(&code)),
            expected,
            "{name} generator"
        );
    }

    // `reed_muller(1, m)` must match `reed_muller1(m)` bit-for-bit across all m.
    for m in 1..=10u32 {
        let legacy = BinaryCode::reed_muller1(m).unwrap();
        let general = BinaryCode::reed_muller(1, m).unwrap();
        assert_eq!(
            packed_generator_words(&legacy),
            packed_generator_words(&general),
            "RM(1, {m}) mismatch"
        );
    }
}

#[test]
fn message_to_codeword_conventions_are_frozen() {
    let cases = [
        (
            "hamming3",
            BinaryCode::hamming(3).unwrap(),
            3_141_477_079_580_581_285_u64,
        ),
        (
            "ext3",
            BinaryCode::extended_hamming(3).unwrap(),
            1_405_561_432_885_099_429,
        ),
        (
            "rm3",
            BinaryCode::reed_muller1(3).unwrap(),
            3_700_289_397_769_998_373,
        ),
        (
            "rm24",
            BinaryCode::reed_muller(2, 4).unwrap(),
            13_500_702_423_065_350_693,
        ),
        (
            "golay24",
            BinaryCode::extended_golay24().unwrap(),
            18_141_533_478_971_092_837,
        ),
        (
            "spc8",
            BinaryCode::single_parity_check(8).unwrap(),
            11_081_354_991_130_689_317,
        ),
    ];
    for (name, code, expected) in cases {
        let count = 1_u64 << code.dimension().min(8);
        assert_eq!(
            fnv(&codeword_words(&code, count)),
            expected,
            "{name} codewords"
        );
    }
}

#[test]
fn hand_checked_rows_of_the_frozen_conventions() {
    let h = BinaryCode::hamming(3).unwrap();
    let mut out = vec![0_u32; 7];
    h.encode_u128(1, &mut out).unwrap();
    assert_eq!(out, vec![1, 0, 0, 0, 1, 1, 0]);
    h.encode_u128(2, &mut out).unwrap();
    assert_eq!(out, vec![0, 1, 0, 0, 1, 0, 1]);

    let e = BinaryCode::extended_hamming(3).unwrap();
    let mut out = vec![0_u32; 8];
    e.encode_u128(1, &mut out).unwrap();
    assert_eq!(out, vec![1, 0, 0, 0, 1, 1, 0, 1]);
    e.encode_u128(8, &mut out).unwrap();
    assert_eq!(out, vec![0, 0, 0, 1, 1, 1, 1, 0]);

    let r = BinaryCode::reed_muller1(3).unwrap();
    let mut out = vec![0_u32; 8];
    r.encode_u128(1, &mut out).unwrap();
    assert_eq!(out, vec![1; 8]);
    r.encode_u128(2, &mut out).unwrap();
    assert_eq!(out, vec![0, 1, 0, 1, 0, 1, 0, 1]);

    // Dirty destination buffer must be cleared before packing.
    let pattern = [1, 0, 1, 1, 0, 0, 0, 0, 1, 1];
    let mut words = [u64::MAX];
    pack_bits(&pattern, &mut words).unwrap();
    assert_eq!(words, [0b11_0000_1101]);

    let mut back = [9_u32; 10];
    unpack_bits(&words, pattern.len(), &mut back).unwrap();
    assert_eq!(back, pattern);
}
