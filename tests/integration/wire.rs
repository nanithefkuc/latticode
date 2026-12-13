//! Wire fingerprints: the frozen generator and message↔codeword
//! conventions, byte-pinned.
//!
//! These are format, not behavior: a changed value here is a version break
//! between two implementations of this codec, exactly like the engine's tie
//! fixtures. The hashes are FNV-1a over the packed little-endian `u64`
//! words of the generator, and over the packed codewords of the first
//! messages.

// Test indices are bounded by the families under test; conversions are exact.
#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]

use latticode::{BinaryCode, pack_bits};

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

/// The generator's packed words.
fn generator_words(code: &BinaryCode) -> Vec<u64> {
    let mut words = Vec::new();
    for row in 0..code.dimension() {
        words.extend_from_slice(code.generator().row(row));
    }
    words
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
    // Captured once from the conventions documented in `wire` and the
    // family constructors; see the hand-checked rows below.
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
    ];
    for (name, code, expected) in cases {
        assert_eq!(fnv(&generator_words(&code)), expected, "{name} generator");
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
    // Hamming(3), k = 4: check values 3, 5, 6, 7 over the information
    // positions, then 1, 2, 4. Row 0 is e_0 plus the bits of 3 at the first
    // two check positions; row 1 carries 5 = 0b101.
    let h = BinaryCode::hamming(3).unwrap();
    let mut out = vec![0_u32; 7];
    h.encode_u128(1, &mut out).unwrap();
    assert_eq!(out, vec![1, 0, 0, 0, 1, 1, 0]);
    h.encode_u128(2, &mut out).unwrap();
    assert_eq!(out, vec![0, 1, 0, 0, 1, 0, 1]);

    // Extended(3): the same rows with the parity column that makes each
    // weight even — row 0 gains a final 1, row 1 is already odd (3 set bits)
    // and gains 1 as well; row 3 (weight 4) gains 0.
    let e = BinaryCode::extended_hamming(3).unwrap();
    let mut out = vec![0_u32; 8];
    e.encode_u128(1, &mut out).unwrap();
    assert_eq!(out, vec![1, 0, 0, 0, 1, 1, 0, 1]);
    e.encode_u128(8, &mut out).unwrap();
    assert_eq!(out, vec![0, 0, 0, 1, 1, 1, 1, 0]);

    // RM(1,3): row 0 is all ones; row 1 is the low bit of the coordinate
    // index; message 2 (row 1 alone) alternates 0,1.
    let r = BinaryCode::reed_muller1(3).unwrap();
    let mut out = vec![0_u32; 8];
    r.encode_u128(1, &mut out).unwrap();
    assert_eq!(out, vec![1; 8]);
    r.encode_u128(2, &mut out).unwrap();
    assert_eq!(out, vec![0, 1, 0, 1, 0, 1, 0, 1]);

    // Bit packing of a fixed pattern, stated directly: ten bits fit one
    // word, with bits 0, 2, 3, 8, and 9 set.
    let mut words = [0_u64; 1];
    pack_bits(&[1, 0, 1, 1, 0, 0, 0, 0, 1, 1], &mut words).unwrap();
    assert_eq!(words, [0b11_0000_1101]);
}
