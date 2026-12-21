//! Construction B acceptance: `BW_16`, half-Leech `H_24`, exact ML vs
//! `PreparedEnumerator`, two-stage bounded-distance decoding, coset bijection,
//! `VoronoiCodec::from_lattice_b`, and edge/error contracts.

#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]
#![allow(clippy::cast_precision_loss, clippy::cast_sign_loss, clippy::float_cmp)]

use lattica::basis::Gram;
use lattica::error::{LatticeError, Op, RangeError};
use lattica::reduce::{Delta, lll};
use lattica::shortvec::{DEFAULT_NODE_BUDGET, census};
use lattica_engine::{
    COORD_LIMIT, DecodeError, Dn, PreparedEnumerationScratch, PreparedEnumerator, Quantizer,
    Scaled, Scratch,
};
use latticode::{
    BinaryCode, CodecError, ConfigError, DitherStream, LatticeB, ModemScratch, VoronoiCodec,
};

use crate::oracles::CostRng;

/// Converts a dyadic target `y_num / denom` (`denom` a power of two) into exact
/// basis coordinates `t` satisfying `t * B = y` using `4·Z^n ⊆ Λ_B`.
fn dyadic_to_basis_coords(lb: &LatticeB, y_num: &[i64], denom: i64) -> Vec<f64> {
    let cmap = lb.basis().coordinate_map().unwrap();
    let scaled_y: Vec<i64> = y_num.iter().map(|&v| 4 * v).collect();
    let coords = cmap.coordinates(&scaled_y).unwrap().unwrap();
    let scale = (4 * denom) as f64;
    coords.into_iter().map(|c| c as f64 / scale).collect()
}

/// Reconstructs ambient point `coords * B`.
fn basis_coords_to_ambient(lb: &LatticeB, coords: &[i64]) -> Vec<i64> {
    let n = lb.dim();
    let b = lb.basis().as_matrix();
    let mut point = vec![0i64; n];
    for (row, &c) in coords.iter().enumerate() {
        for (col, slot) in point.iter_mut().enumerate() {
            *slot += c * b.get(row, col);
        }
    }
    point
}

fn sq_dist(target: &[f64], point: &[i64]) -> f64 {
    target
        .iter()
        .zip(point)
        .map(|(&t, &p)| {
            let d = t - p as f64;
            d * d
        })
        .sum()
}

#[test]
fn construction_b_of_rm14_is_scaled_bw16() {
    let rm14 = BinaryCode::reed_muller(1, 4).unwrap();
    let lb = LatticeB::new(rm14).unwrap();

    assert!(lb.is_doubly_even());
    assert!(lb.is_maximum_likelihood());
    assert_eq!(lb.dim(), 16);
    assert_eq!(lb.exponent(), 4);
    assert_eq!(lb.info_bits(), 20);
    assert!((lb.rate() - 1.25).abs() < 1e-12);
    assert_eq!(lb.covolume().unwrap(), 4096);
    assert_eq!(lb.exact_minimum_norm_sq().unwrap(), 8);
    assert_eq!(lb.minimum_norm_sq().unwrap(), 8);
    assert_eq!(&lb.basis().gram().unwrap(), lb.gram());
    assert_eq!(lb.gram().det().unwrap(), 4096 * 4096);

    let stats = census(lb.gram(), DEFAULT_NODE_BUDGET).unwrap();
    assert_eq!(stats.min_norm_sq, Some(8));
    assert_eq!(stats.kissing_number, 4320);

    let gains = lb.gains().unwrap();
    assert!((gains.min_norm_sq - 8.0).abs() < 1e-12);
    assert!((gains.covolume - 4096.0).abs() < 1e-12);
    let expected_gain = 2.0 * 2.0_f64.sqrt();
    assert!((gains.nominal_coding_gain - expected_gain).abs() < 1e-9);
    let expected_db = 10.0 * expected_gain.log10();
    assert!((gains.nominal_coding_gain_db - expected_db).abs() < 1e-9);
    assert!((gains.nominal_coding_gain_db - 4.5154).abs() < 1e-4);
}

#[test]
fn bw16_ml_nearest_agrees_with_prepared_enumerator_on_interiors() {
    let lb = LatticeB::new(BinaryCode::reed_muller(1, 4).unwrap()).unwrap();
    let enumerator = PreparedEnumerator::new(lb.gram(), Delta::STRONG).unwrap();
    let mut enum_scratch = PreparedEnumerationScratch::new();
    let mut scratch = Scratch::new(16);
    let mut lb_pt = [0i64; 16];
    let mut enum_coords = [0i64; 16];

    // Interior points: perturb valid lattice points well inside packing radius sqrt(2).
    let mut rng = CostRng::new(0xB416_1073);
    let mut msg = [0u64; 1];
    let mut parity = [0u64; 1];
    let mut base_pt = [0i64; 16];
    for round in 0..24 {
        msg[0] = rng.next_u64() & 31;
        parity[0] = rng.next_u64() & ((1 << 15) - 1);
        lb.encode_coset_into(&msg, &parity, &mut base_pt).unwrap();
        for slot in &mut base_pt {
            let offset = i64::try_from(rng.next_u64() % 5).unwrap();
            *slot += (offset - 2) * 4;
        }
        assert!(lb.contains(&base_pt).unwrap());

        // Perturbation of ±1/4 per coordinate has squared norm 16 * (1/16) = 1.0 < 2.0.
        let denom = 4i64;
        let y_num: Vec<i64> = base_pt
            .iter()
            .map(|&v| v * denom + if rng.next_u64() & 1 == 0 { 1 } else { -1 })
            .collect();
        let target: Vec<f64> = y_num.iter().map(|&v| v as f64 / denom as f64).collect();

        lb.quantizer()
            .nearest(&target, &mut lb_pt, &mut scratch)
            .unwrap();
        let basis_t = dyadic_to_basis_coords(&lb, &y_num, denom);
        enumerator
            .nearest_ml(&basis_t, &mut enum_coords, 1_000_000, &mut enum_scratch)
            .unwrap();
        let enum_pt = basis_coords_to_ambient(&lb, &enum_coords);

        assert_eq!(lb_pt.as_slice(), base_pt.as_slice(), "round {round}");
        assert_eq!(lb_pt.as_slice(), enum_pt.as_slice(), "round {round}");
        assert!((sq_dist(&target, &lb_pt) - sq_dist(&target, &enum_pt)).abs() < 1e-12);
    }
}

#[test]
fn bw16_ml_nearest_agrees_with_prepared_enumerator_on_ties_and_grid() {
    let lb = LatticeB::new(BinaryCode::reed_muller(1, 4).unwrap()).unwrap();
    let enumerator = PreparedEnumerator::new(lb.gram(), Delta::STRONG).unwrap();
    let mut enum_scratch = PreparedEnumerationScratch::new();
    let mut scratch = Scratch::new(16);
    let mut lb_pt = [0i64; 16];
    let mut enum_coords = [0i64; 16];
    let mut rng = CostRng::new(0xB416_71E5);

    // Explicit boundary tie points (denom = 2) and random half-grid targets.
    let mut tie_cases: Vec<[i64; 16]> = vec![
        [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], // [0.5^8, 0^8], d^2 = 2.0
        [2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // [1, 1, 0^14], d^2 = 2.0
        [4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // [2, 0^15], d^2 = 4.0
        [0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // [0, 2, 0^14], d^2 = 4.0
        [2, -2, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ];
    for _ in 0..32 {
        let mut row = [0i64; 16];
        for slot in &mut row {
            *slot = i64::try_from(rng.next_u64() % 9).unwrap() - 4;
        }
        tie_cases.push(row);
    }
    for (idx, y_num) in tie_cases.iter().enumerate() {
        let denom = 2i64;
        let target: Vec<f64> = y_num.iter().map(|&v| v as f64 / denom as f64).collect();
        lb.nearest(&target, &mut lb_pt, &mut scratch).unwrap();
        assert!(lb.contains(&lb_pt).unwrap());

        let basis_t = dyadic_to_basis_coords(&lb, y_num, denom);
        enumerator
            .nearest_ml(&basis_t, &mut enum_coords, 1_000_000, &mut enum_scratch)
            .unwrap();
        let enum_pt = basis_coords_to_ambient(&lb, &enum_coords);
        assert!(lb.contains(&enum_pt).unwrap());

        let d_lb = sq_dist(&target, &lb_pt);
        let d_enum = sq_dist(&target, &enum_pt);
        assert!(
            (d_lb - d_enum).abs() < 1e-12,
            "tie case {idx}: d_lb={d_lb} vs d_enum={d_enum}"
        );
    }

    // Random 1/8-grid targets.
    for round in 0..32 {
        let denom = 8i64;
        let y_num: Vec<i64> = (0..16)
            .map(|_| i64::try_from(rng.next_u64() % 49).unwrap() - 24)
            .collect();
        let target: Vec<f64> = y_num.iter().map(|&v| v as f64 / denom as f64).collect();
        lb.nearest(&target, &mut lb_pt, &mut scratch).unwrap();
        assert!(lb.contains(&lb_pt).unwrap());

        let basis_t = dyadic_to_basis_coords(&lb, &y_num, denom);
        enumerator
            .nearest_ml(&basis_t, &mut enum_coords, 1_000_000, &mut enum_scratch)
            .unwrap();
        let enum_pt = basis_coords_to_ambient(&lb, &enum_coords);

        let d_lb = sq_dist(&target, &lb_pt);
        let d_enum = sq_dist(&target, &enum_pt);
        assert!(
            (d_lb - d_enum).abs() < 1e-12,
            "1/8-grid round {round}: d_lb={d_lb} vs d_enum={d_enum}"
        );
    }
}

#[test]
fn construction_b_of_golay24_is_half_leech_and_round_trips_in_modem() {
    let h24 = LatticeB::new(BinaryCode::extended_golay24().unwrap()).unwrap();

    assert!(h24.is_doubly_even());
    assert!(h24.is_maximum_likelihood());
    assert_eq!(h24.dim(), 24);
    assert_eq!(h24.info_bits(), 35);
    assert_eq!(h24.covolume().unwrap(), 8192);
    assert_eq!(h24.exact_minimum_norm_sq().unwrap(), 8);
    assert_eq!(h24.minimum_norm_sq().unwrap(), 8);

    let reduced = lll(h24.gram(), Delta::STRONG).unwrap();
    let stats = census(&reduced.gram, DEFAULT_NODE_BUDGET).unwrap();
    assert_eq!(stats.min_norm_sq, Some(8));
    assert_eq!(stats.kissing_number, 98_256);

    let gains = h24.gains().unwrap();
    assert!((gains.min_norm_sq - 8.0).abs() < 1e-12);
    assert!((gains.covolume - 8192.0).abs() < 1e-12);
    let expected_gain = 2.0_f64.powf(23.0 / 12.0);
    assert!((gains.nominal_coding_gain - expected_gain).abs() < 1e-9);
    let expected_db = 10.0 * expected_gain.log10();
    assert!((gains.nominal_coding_gain_db - expected_db).abs() < 1e-9);
    assert!((gains.nominal_coding_gain_db - 5.7697).abs() < 1e-4);

    // Noiseless VoronoiCodec round-trips for M = 2 and M = 4.
    let mut rng = CostRng::new(0x0424_C0DE);
    let mut scratch = ModemScratch::new(24);
    let mut stream = DitherStream::new(0x2424_BEEF, 0).unwrap();
    let mut dither = [0.0_f64; 24];
    let mut tx = [0.0_f64; 24];
    let mut decoded_coords = [0_i64; 24];

    for modulus in [2_i64, 4_i64] {
        let modem = VoronoiCodec::from_lattice_b(h24.clone(), modulus).unwrap();
        assert_eq!(modem.dim(), 24);
        assert_eq!(modem.modulus(), modulus);

        let mut samples = vec![0_u128, 1, (1_u128 << 12) + 7, modem.codebook() - 1];
        for _ in 0..8 {
            samples.push(u128::from(rng.next_u64()) % modem.codebook());
        }

        for &message in &samples {
            modem
                .dither_into(&mut stream, &mut dither, &mut scratch)
                .unwrap();
            modem
                .encode_into(message, &dither, &mut tx, &mut scratch)
                .unwrap();
            let recovered = modem
                .decode_into(
                    f64::INFINITY,
                    &tx,
                    &dither,
                    &mut decoded_coords,
                    &mut scratch,
                )
                .unwrap();
            assert_eq!(
                recovered, message,
                "H_24 modem M={modulus} failed on {message}"
            );
        }

        // Batch noiseless round-trip.
        let count = samples.len();
        let mut flat_dither = vec![0.0_f64; count * 24];
        let mut flat_tx = vec![0.0_f64; count * 24];
        let mut flat_coords = vec![0_i64; count * 24];
        let mut out_msgs = vec![0_u128; count];
        for (idx, &message) in samples.iter().enumerate() {
            let d = &mut flat_dither[idx * 24..(idx + 1) * 24];
            modem.dither_into(&mut stream, d, &mut scratch).unwrap();
            modem
                .encode_into(
                    message,
                    d,
                    &mut flat_tx[idx * 24..(idx + 1) * 24],
                    &mut scratch,
                )
                .unwrap();
        }
        modem
            .decode_batch_into(
                f64::INFINITY,
                &flat_tx,
                &flat_dither,
                &mut flat_coords,
                &mut out_msgs,
                &mut scratch,
            )
            .unwrap();
        assert_eq!(out_msgs, samples);
    }
}

#[test]
fn n1_singly_even_and_non_self_orthogonal_families() {
    // n = 1: zero(1) -> 4Z.
    let z1 = LatticeB::new(BinaryCode::zero(1).unwrap()).unwrap();
    assert_eq!(z1.dim(), 1);
    assert_eq!(z1.info_bits(), 0);
    assert!((z1.rate() - 0.0).abs() < 1e-12);
    assert!(z1.is_doubly_even());
    assert!(z1.is_maximum_likelihood());
    assert_eq!(z1.covolume().unwrap(), 4);
    assert_eq!(z1.exact_minimum_norm_sq().unwrap(), 16);
    assert_eq!(z1.minimum_norm_sq().unwrap(), 16);
    assert_eq!(z1.basis().as_matrix().get(0, 0), 4);
    assert!(z1.contains(&[i64::MIN]).unwrap());
    assert!(z1.contains(&[0]).unwrap());
    assert!(z1.contains(&[-4]).unwrap());
    assert!(z1.contains(&[4]).unwrap());
    assert!(!z1.contains(&[2]).unwrap());
    assert!(!z1.contains(&[1]).unwrap());
    assert!(!z1.contains(&[i64::MAX]).unwrap());

    let mut scratch1 = Scratch::new(1);
    let mut out1 = [0i64; 1];
    z1.nearest(&[1.9], &mut out1, &mut scratch1).unwrap();
    assert_eq!(out1, [0]);
    z1.nearest(&[2.0], &mut out1, &mut scratch1).unwrap();
    assert_eq!(out1, [4]);
    z1.nearest(&[-2.0], &mut out1, &mut scratch1).unwrap();
    assert_eq!(out1, [-4]);

    let mut rep1 = [99i64; 1];
    z1.encode_coset_into(&[], &[], &mut rep1).unwrap();
    assert_eq!(rep1, [0]);
    z1.extract_coset_into(&[i64::MIN], &mut [], &mut [])
        .unwrap();

    // zero(2) at [0.0, 2.0] matches Scaled::new(Dn::new(2), 2) bit-for-bit ([2, 2]).
    let z2 = LatticeB::new(BinaryCode::zero(2).unwrap()).unwrap();
    let scaled_d2 = Scaled::new(Dn::new(2).unwrap(), 2).unwrap();
    let mut scratch2 = Scratch::new(2);
    let mut lat_out = [0i64; 2];
    let mut scaled_out = [0i64; 2];
    z2.nearest(&[0.0, 2.0], &mut lat_out, &mut scratch2)
        .unwrap();
    scaled_d2
        .nearest(&[0.0, 2.0], &mut scaled_out, &mut scratch2)
        .unwrap();
    assert_eq!(lat_out, [2, 2]);
    assert_eq!(lat_out, scaled_out);

    // Singly-even repetition(2).
    let rep2 = LatticeB::new(BinaryCode::repetition(2).unwrap()).unwrap();
    assert!(!rep2.is_doubly_even());
    assert!(rep2.is_maximum_likelihood());
    assert_eq!(rep2.covolume().unwrap(), 4);
    assert_eq!(rep2.exact_minimum_norm_sq().unwrap(), 2);
    assert_eq!(rep2.minimum_norm_sq().unwrap(), 2);
    assert!(rep2.contains(&[1, -1]).unwrap());
    assert!(rep2.contains(&[-1, 1]).unwrap());
    assert!(rep2.contains(&[3, 1]).unwrap());
    assert!(!rep2.contains(&[1, 1]).unwrap());
    assert!(!rep2.contains(&[2, 0]).unwrap());
    assert!(rep2.contains(&[i64::MIN + 1, i64::MAX]).unwrap());

    // Non-self-orthogonal even-weight single_parity_check(3).
    let spc3 = LatticeB::new(BinaryCode::single_parity_check(3).unwrap()).unwrap();
    assert!(!spc3.is_doubly_even());
    assert!(spc3.is_maximum_likelihood());
    assert_eq!(spc3.covolume().unwrap(), 4);
    assert_eq!(spc3.exact_minimum_norm_sq().unwrap(), 2);
    assert_eq!(spc3.minimum_norm_sq().unwrap(), 2);

    let enum3 = PreparedEnumerator::new(spc3.gram(), Delta::STRONG).unwrap();
    let mut enum_scratch3 = PreparedEnumerationScratch::new();
    let mut scratch3 = Scratch::new(3);
    let mut rng = CostRng::new(0x5BC3_0001);
    let mut lb_pt3 = [0i64; 3];
    let mut enum_coords3 = [0i64; 3];
    for _ in 0..24 {
        let denom = 4i64;
        let y_num: Vec<i64> = (0..3)
            .map(|_| i64::try_from(rng.next_u64() % 25).unwrap() - 12)
            .collect();
        let target: Vec<f64> = y_num.iter().map(|&v| v as f64 / denom as f64).collect();
        spc3.nearest(&target, &mut lb_pt3, &mut scratch3).unwrap();
        assert!(spc3.contains(&lb_pt3).unwrap());
        let basis_t = dyadic_to_basis_coords(&spc3, &y_num, denom);
        enum3
            .nearest_ml(&basis_t, &mut enum_coords3, 100_000, &mut enum_scratch3)
            .unwrap();
        let enum_pt3 = basis_coords_to_ambient(&spc3, &enum_coords3);
        assert!((sq_dist(&target, &lb_pt3) - sq_dist(&target, &enum_pt3)).abs() < 1e-12);
    }
}

#[test]
fn construction_rejections_and_two_stage_decoder() {
    // Non-even codes are rejected with RequiresEvenWeight.
    assert_eq!(
        LatticeB::new(BinaryCode::hamming(3).unwrap()).unwrap_err(),
        ConfigError::RequiresEvenWeight
    );
    assert_eq!(
        LatticeB::new(BinaryCode::repetition(3).unwrap()).unwrap_err(),
        ConfigError::RequiresEvenWeight
    );
    assert_eq!(
        LatticeB::new(BinaryCode::full(2).unwrap()).unwrap_err(),
        ConfigError::RequiresEvenWeight
    );

    // Stacked HNF row bound k + 2n - 1 <= MAX_DIM (1024).
    let z512 = LatticeB::new(BinaryCode::zero(512).unwrap()).unwrap();
    assert_eq!(z512.dim(), 512);
    assert_eq!(
        LatticeB::new(BinaryCode::zero(513).unwrap()).unwrap_err(),
        ConfigError::ParameterTooLarge {
            value: 1025,
            max: lattica::int::MAX_DIM
        }
    );

    let rm18 = LatticeB::new(BinaryCode::reed_muller1(8).unwrap()).unwrap();
    assert_eq!(rm18.dim(), 256);
    assert!(rm18.is_maximum_likelihood());
    assert_eq!(
        rm18.covolume().unwrap_err(),
        ConfigError::Lattice(
            RangeError::Overflow {
                op: Op::Mul,
                width_bits: 128
            }
            .into()
        )
    );
    assert!(rm18.gains().is_ok());

    assert_eq!(
        LatticeB::new(BinaryCode::reed_muller1(9).unwrap()).unwrap_err(),
        ConfigError::ParameterTooLarge {
            value: 1033,
            max: lattica::int::MAX_DIM
        }
    );

    // Two-stage bounded-distance path: extended_hamming(4) (Syndrome).
    let eh4 = LatticeB::new(BinaryCode::extended_hamming(4).unwrap()).unwrap();
    assert!(!eh4.is_maximum_likelihood());
    assert_eq!(
        VoronoiCodec::from_lattice_b(eh4.clone(), 2).unwrap_err(),
        ConfigError::RequiresMaximumLikelihood
    );

    let mut rng = CostRng::new(0xE416_257A);
    let mut scratch = Scratch::new(16);
    let mut out16 = [0i64; 16];
    for _ in 0..32 {
        let target: Vec<f64> = (0..16)
            .map(|_| (rng.next_u64() % 49) as f64 / 4.0 - 6.0)
            .collect();
        eh4.nearest(&target, &mut out16, &mut scratch).unwrap();
        assert!(eh4.contains(&out16).unwrap());
    }

    // Two-stage fallback when Wagner code exceeds exhaustive budget.
    let spc24 = LatticeB::new(BinaryCode::single_parity_check(24).unwrap()).unwrap();
    assert!(!spc24.is_maximum_likelihood());
    let mut out24 = [0i64; 24];
    let target24: Vec<f64> = (0..24).map(|i| f64::from(i) * 0.37 - 3.1).collect();
    spc24.nearest(&target24, &mut out24, &mut scratch).unwrap();
    assert!(spc24.contains(&out24).unwrap());
}

#[test]
fn quantizer_coord_limit_and_error_paths_preserve_output() {
    let lb = LatticeB::new(BinaryCode::extended_hamming(3).unwrap()).unwrap();
    let mut scratch = Scratch::new(8);
    let mut guarded = [77i64; 8];

    // Exceeding COORD_LIMIT leaves `out` untouched.
    let mut too_big = [0.0_f64; 8];
    too_big[3] = 2.0 * COORD_LIMIT;
    assert_eq!(
        lb.nearest(&too_big, &mut guarded, &mut scratch),
        Err(DecodeError::CoordinateOutOfRange { index: 3 })
    );
    assert_eq!(guarded, [77; 8]);

    let mut too_neg = [0.0_f64; 8];
    too_neg[5] = -2.0 * COORD_LIMIT;
    assert_eq!(
        lb.nearest(&too_neg, &mut guarded, &mut scratch),
        Err(DecodeError::CoordinateOutOfRange { index: 5 })
    );
    assert_eq!(guarded, [77; 8]);

    // Non-finite and length mismatch leave `out` untouched.
    let mut with_nan = [0.0_f64; 8];
    with_nan[1] = f64::NAN;
    assert_eq!(
        lb.nearest(&with_nan, &mut guarded, &mut scratch),
        Err(DecodeError::NonFinite { index: 1 })
    );
    assert_eq!(guarded, [77; 8]);

    assert_eq!(
        lb.nearest(&[0.0; 7], &mut guarded, &mut scratch),
        Err(DecodeError::LengthMismatch {
            expected: 8,
            found: 7
        })
    );
    assert_eq!(guarded, [77; 8]);

    let mut short_out = [55i64; 7];
    assert_eq!(
        lb.nearest(&[0.0; 8], &mut short_out, &mut scratch),
        Err(DecodeError::LengthMismatch {
            expected: 8,
            found: 7
        })
    );
    assert_eq!(short_out, [55; 7]);

    // Exact boundary at +/- COORD_LIMIT succeeds and yields a valid lattice point.
    let at_limit = [
        COORD_LIMIT,
        -COORD_LIMIT,
        COORD_LIMIT,
        -COORD_LIMIT,
        0.0,
        0.0,
        0.0,
        0.0,
    ];
    lb.nearest(&at_limit, &mut guarded, &mut scratch).unwrap();
    assert!(lb.contains(&guarded).unwrap());
}

#[test]
fn coset_bijection_round_trips_exhaustively_and_multiword() {
    let cases = [
        LatticeB::new(BinaryCode::repetition(2).unwrap()).unwrap(),
        LatticeB::new(BinaryCode::single_parity_check(3).unwrap()).unwrap(),
        LatticeB::new(BinaryCode::extended_hamming(3).unwrap()).unwrap(),
    ];

    for lb in &cases {
        let g: &Gram<i64> = lb.gram();
        assert_eq!(g, &lb.basis().gram().unwrap());

        let n = lb.dim();
        let k = lb.code().dimension();
        let total = 1usize << lb.info_bits();
        let mut seen_reps = Vec::with_capacity(total);
        let mut rep = vec![0i64; n];
        let mut dec_code = [0u64; 1];
        let mut dec_parity = [0u64; 1];

        for code_idx in 0..(1u64 << k) {
            for parity_idx in 0..(1u64 << (n - 1)) {
                lb.encode_coset_into(&[code_idx], &[parity_idx], &mut rep)
                    .unwrap();
                assert!(lb.contains(&rep).unwrap());
                assert!(rep.iter().all(|&v| (0..4).contains(&v)));
                assert!(!seen_reps.contains(&rep));
                seen_reps.push(rep.clone());

                lb.extract_coset_into(&rep, &mut dec_code, &mut dec_parity)
                    .unwrap();
                assert_eq!(dec_code[0], code_idx);
                assert_eq!(dec_parity[0], parity_idx);

                // Shifted by 4·Z^n extracts the exact same coset.
                let mut shifted = rep.clone();
                shifted[0] = shifted[0].wrapping_add(4);
                shifted[n - 1] = shifted[n - 1].wrapping_sub(8);
                assert!(lb.contains(&shifted).unwrap());
                lb.extract_coset_into(&shifted, &mut dec_code, &mut dec_parity)
                    .unwrap();
                assert_eq!(dec_code[0], code_idx);
                assert_eq!(dec_parity[0], parity_idx);
            }
        }
        assert_eq!(seen_reps.len(), total);
    }

    // Multi-word parity bits (n = 66 => parity_dim = 65 => 2 u64 words).
    let z66 = LatticeB::new(BinaryCode::zero(66).unwrap()).unwrap();
    let mut rep66 = vec![0i64; 66];
    let parity66 = [0xA5A5_5A5A_1234_5678_u64, 1u64];
    z66.encode_coset_into(&[], &parity66, &mut rep66).unwrap();
    assert!(z66.contains(&rep66).unwrap());
    let mut dec_parity66 = [u64::MAX; 2];
    z66.extract_coset_into(&rep66, &mut [], &mut dec_parity66)
        .unwrap();
    assert_eq!(dec_parity66, parity66);

    // Stray bit at bit 65 (above parity_dim = 65) rejected without touching out.
    let mut dirty66 = [-99i64; 66];
    assert_eq!(
        z66.encode_coset_into(&[], &[0, 2], &mut dirty66)
            .unwrap_err(),
        CodecError::MessageBits {
            bit: 65,
            dimension: 65
        }
    );
    assert!(dirty66.iter().all(|&v| v == -99));

    // i64::MIN coset extraction on repetition(2): [i64::MIN + 1, i64::MAX] -> msg 1, parity 0.
    let rep2 = &cases[0];
    let mut msg_out = [99u64; 1];
    let mut par_out = [99u64; 1];
    rep2.extract_coset_into(&[i64::MIN + 1, i64::MAX], &mut msg_out, &mut par_out)
        .unwrap();
    assert_eq!(msg_out, [1]);
    assert_eq!(par_out, [0]);
}

#[test]
fn coset_bijection_and_contains_preserve_outputs_on_errors() {
    let eh3 = LatticeB::new(BinaryCode::extended_hamming(3).unwrap()).unwrap();

    assert_eq!(
        eh3.contains(&[0; 7]).unwrap_err(),
        LatticeError::Range(RangeError::Shape {
            expected: 8,
            found: 7
        })
    );

    let mut dirty_rep = [-77i64; 8];
    assert_eq!(
        eh3.encode_coset_into(&[0], &[0], &mut dirty_rep[..7])
            .unwrap_err(),
        CodecError::LengthMismatch {
            expected: 8,
            got: 7
        }
    );
    assert_eq!(
        eh3.encode_coset_into(&[0], &[], &mut dirty_rep)
            .unwrap_err(),
        CodecError::LengthMismatch {
            expected: 1,
            got: 0
        }
    );
    assert_eq!(dirty_rep, [-77; 8]);
    assert_eq!(
        eh3.encode_coset_into(&[0], &[1 << 7], &mut dirty_rep)
            .unwrap_err(),
        CodecError::MessageBits {
            bit: 7,
            dimension: 7
        }
    );
    assert_eq!(dirty_rep, [-77; 8]);
    assert_eq!(
        eh3.encode_coset_into(&[1 << 4], &[0], &mut dirty_rep)
            .unwrap_err(),
        CodecError::MessageBits {
            bit: 4,
            dimension: 4
        }
    );
    assert_eq!(dirty_rep, [-77; 8]);

    let mut dirty_msg = [0xDEAD_BEEF_u64; 1];
    let mut dirty_par = [0xCAFE_BABE_u64; 1];
    assert_eq!(
        eh3.extract_coset_into(&[0; 7], &mut dirty_msg, &mut dirty_par)
            .unwrap_err(),
        CodecError::LengthMismatch {
            expected: 8,
            got: 7
        }
    );
    assert_eq!(
        eh3.extract_coset_into(&[0; 8], &mut [], &mut dirty_par)
            .unwrap_err(),
        CodecError::LengthMismatch {
            expected: 1,
            got: 0
        }
    );
    assert_eq!(
        eh3.extract_coset_into(&[0; 8], &mut dirty_msg, &mut [])
            .unwrap_err(),
        CodecError::LengthMismatch {
            expected: 1,
            got: 0
        }
    );
    // Fails sum mod 4 congruence -> NotInLattice.
    assert_eq!(
        eh3.extract_coset_into(&[2, 0, 0, 0, 0, 0, 0, 0], &mut dirty_msg, &mut dirty_par)
            .unwrap_err(),
        CodecError::NotInLattice
    );
    assert_eq!(dirty_msg, [0xDEAD_BEEF]);
    assert_eq!(dirty_par, [0xCAFE_BABE]);
    // Sum mod 4 == 0, but mod 2 is [1, 1, 0^6] which is not in extended_hamming(3) -> NotInLattice.
    assert_eq!(
        eh3.extract_coset_into(&[1, 3, 0, 0, 0, 0, 0, 0], &mut dirty_msg, &mut dirty_par)
            .unwrap_err(),
        CodecError::NotInLattice
    );
    assert_eq!(dirty_msg, [0xDEAD_BEEF]);
    assert_eq!(dirty_par, [0xCAFE_BABE]);
}

#[test]
fn sized_stack_buckets_cover_all_dimensions() {
    for n in [64usize, 128, 300] {
        let lat = LatticeB::new(BinaryCode::zero(n).unwrap()).unwrap();
        let target = vec![0.25_f64; n];
        let mut out = vec![0i64; n];
        let mut scratch = Scratch::new(n);
        lat.nearest(&target, &mut out, &mut scratch).unwrap();
        assert!(lat.contains(&out).unwrap());

        let words = (n - 1).div_ceil(64);
        let parity = vec![1u64; words];
        let mut rep = vec![0i64; n];
        lat.encode_coset_into(&[], &parity, &mut rep).unwrap();
        assert!(lat.contains(&rep).unwrap());
        let mut dec_parity = vec![0u64; words];
        lat.extract_coset_into(&rep, &mut [], &mut dec_parity)
            .unwrap();
        assert_eq!(dec_parity, parity);
    }

    // Exercise two-stage bucket arms at n = 64 (SPC) and n = 128 (RM(2, 7) Plotkin).
    let spc64 = LatticeB::new(BinaryCode::single_parity_check(64).unwrap()).unwrap();
    assert!(!spc64.is_maximum_likelihood());
    let mut out64 = [0i64; 64];
    let mut scratch = Scratch::new(128);
    spc64
        .nearest(&[0.3_f64; 64], &mut out64, &mut scratch)
        .unwrap();
    assert!(spc64.contains(&out64).unwrap());

    let rm27 = LatticeB::new(BinaryCode::reed_muller(2, 7).unwrap()).unwrap();
    assert!(!rm27.is_maximum_likelihood());
    let mut out128 = [0i64; 128];
    rm27.nearest(&[0.3_f64; 128], &mut out128, &mut scratch)
        .unwrap();
    assert!(rm27.contains(&out128).unwrap());
}
