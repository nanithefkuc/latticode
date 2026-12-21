//! Construction C and Construction D acceptance: `BW_16` presentations,
//! `BW_32` packing-radius decoding, non-lattice Construction C, non-Schur-closed
//! Construction D, nested-basis coset bijections, and transactional errors.

use gfm::bits::BitMatrix;
use lattica::error::{LatticeError, Op, RangeError};
use lattica::int::{IntMatrix, MAX_DIM, hnf_mod_det};
use lattica::named::BW16_NUMERATORS;
use lattica_engine::{AmbientScratch, BarnesWall16, COORD_LIMIT, DecodeError, Quantizer, Scratch};
use latticode::construction::{ConstellationC, LatticeA, LatticeB, LatticeD, MAX_LEVELS};
use latticode::{
    BinaryCode, CodecError, ConfigError, DitherStream, ModemScratch, VoronoiCodec,
    nominal_coding_gain,
};

use crate::oracles::CostRng;

fn unit_noise_vec(rng: &mut CostRng, dim: usize, target_norm: f64) -> Vec<f64> {
    let mut raw = Vec::with_capacity(dim);
    let mut norm_sq = 0.0_f64;
    for _ in 0..dim {
        let v = f64::from(u32::try_from(rng.next_u64() % 2001).unwrap()) - 1000.0;
        let scaled = v / 1000.0;
        norm_sq += scaled * scaled;
        raw.push(scaled);
    }
    let scale = if norm_sq > 0.0 {
        target_norm / norm_sq.sqrt()
    } else {
        0.0
    };
    for slot in &mut raw {
        *slot *= scale;
    }
    raw
}

fn sample_lattice_point(
    rng: &mut CostRng,
    basis: &lattica::Basis<i64>,
    coeff_bound: i64,
) -> Vec<i64> {
    let n = basis.ambient_dim();
    let mat = basis.as_matrix();
    let span = u64::try_from(2 * coeff_bound + 1).unwrap();
    let mut pt = vec![0i64; n];
    for row in 0..basis.count() {
        let c = i64::try_from(rng.next_u64() % span).unwrap() - coeff_bound;
        for (col, slot) in pt.iter_mut().enumerate() {
            *slot += c * mat.get(row, col);
        }
    }
    pt
}

fn fill_noisy_target(pt: &[i64], noise: &[f64], target: &mut [f64]) {
    for (dst, (&coord, &delta)) in target.iter_mut().zip(pt.iter().zip(noise)) {
        *dst = f64::from(i32::try_from(coord).unwrap()) + delta;
    }
}

#[test]
fn bw16_presentation1_matches_lattice_b_and_constellation_c() {
    let rm14 = BinaryCode::reed_muller(1, 4).unwrap();
    let rm34 = BinaryCode::reed_muller(3, 4).unwrap();
    let lat_b = LatticeB::new(rm14.clone()).unwrap();
    let lat_d = LatticeD::new(vec![rm14.clone(), rm34.clone()]).unwrap();
    let con_c = ConstellationC::new(vec![rm14, rm34]).unwrap();

    assert_eq!(lat_b.basis(), lat_d.basis());
    assert!(con_c.is_lattice());
    assert!(lat_d.is_schur_closed());
    assert!(!con_c.is_maximum_likelihood());
    assert!(!lat_d.is_maximum_likelihood());
    assert_eq!(lat_d.levels(), 2);
    assert_eq!(con_c.levels(), 2);
    assert_eq!(lat_d.codes().len(), 2);
    assert_eq!(con_c.codes().len(), 2);
    assert_eq!(lat_d.dim(), 16);
    assert_eq!(con_c.dim(), 16);
    assert_eq!(lat_d.quantizer().scale(), 1);
    assert_eq!(con_c.quantizer().scale(), 1);
    assert_eq!(lat_d.exponent(), 4);
    assert_eq!(con_c.exponent(), 4);
    assert_eq!(lat_d.info_bits(), 20);
    assert_eq!(con_c.info_bits(), 20);
    assert!((lat_d.rate() - 1.25).abs() < 1e-12);
    assert!((con_c.rate() - 1.25).abs() < 1e-12);
    assert_eq!(lat_d.covolume().unwrap(), 4096);
    assert_eq!(con_c.effective_covolume().unwrap(), 4096);
    assert_eq!(lat_d.exact_minimum_norm_sq().unwrap(), Some(8));
    assert_eq!(con_c.minimum_distance_sq().unwrap(), 8);
    assert_eq!(lat_d.minimum_norm_sq().unwrap(), 8);

    let expected_db = 10.0 * (2.0 * 2.0_f64.sqrt()).log10();
    let gains_d = lat_d.gains().unwrap().unwrap();
    let gains_c = con_c.gains().unwrap();
    let gains_gram = nominal_coding_gain(lat_d.gram()).unwrap().unwrap();
    assert!((gains_d.nominal_coding_gain_db - expected_db).abs() < 1e-9);
    assert!((gains_c.nominal_coding_gain_db - expected_db).abs() < 1e-9);
    assert!((gains_gram.nominal_coding_gain_db - expected_db).abs() < 1e-9);

    let coord_map = lat_d.basis().coordinate_map().unwrap();
    let mut rng = CostRng::new(0xB16_0001);
    for row in 0..16 {
        let mut basis_vec = lat_d.basis().as_matrix().row(row).to_vec();
        assert!(lat_d.contains(&basis_vec).unwrap());
        assert!(con_c.contains(&basis_vec).unwrap());
        basis_vec[0] += 1;
        assert!(!lat_d.contains(&basis_vec).unwrap());
        assert!(!con_c.contains(&basis_vec).unwrap());
    }
    for _ in 0..200 {
        let pt = sample_lattice_point(&mut rng, lat_d.basis(), 2);
        assert!(lat_d.contains(&pt).unwrap());
        assert!(con_c.contains(&pt).unwrap());
        let random_pt: Vec<i64> = (0..16)
            .map(|_| i64::try_from(rng.next_u64() % 9).unwrap() - 4)
            .collect();
        let in_basis = coord_map.coordinates(&random_pt).unwrap().is_some();
        assert_eq!(lat_d.contains(&random_pt).unwrap(), in_basis);
        assert_eq!(con_c.contains(&random_pt).unwrap(), in_basis);
    }
}

#[test]
fn bw16_presentation2_matches_hnf_and_barnes_wall16_msd() {
    let rm04 = BinaryCode::reed_muller(0, 4).unwrap();
    let rm24 = BinaryCode::reed_muller(2, 4).unwrap();
    let lat_d = LatticeD::new(vec![rm04, rm24]).unwrap();

    let bw_rows: [i64; 16 * 16] = BW16_NUMERATORS.map(i64::from);
    let expected_hnf = hnf_mod_det(&IntMatrix::from_rows(16, 16, &bw_rows).unwrap()).unwrap();
    assert_eq!(lat_d.basis().as_matrix(), &expected_hnf);
    assert!(lat_d.is_schur_closed());
    assert_eq!(lat_d.covolume().unwrap(), 1u128 << 20);
    assert_eq!(lat_d.exact_minimum_norm_sq().unwrap(), Some(16));
    assert_eq!(lat_d.minimum_norm_sq().unwrap(), 16);

    let expected_db = 10.0 * (2.0 * 2.0_f64.sqrt()).log10();
    let gains = lat_d.gains().unwrap().unwrap();
    assert!((gains.nominal_coding_gain_db - expected_db).abs() < 1e-9);

    let bw16 = BarnesWall16::new().unwrap();
    let mut bw_scratch = AmbientScratch::new();
    let mut scratch = Scratch::new(16);
    let mut rng = CostRng::new(0xB16_0002);
    let mut out_d = [0i64; 16];
    let mut out_bw = [0i64; 16];
    let mut target = [0.0f64; 16];
    let mut target_bw = [0.0f64; 16];

    for round in 0..64usize {
        let pt = if round == 0 {
            vec![0i64; 16]
        } else if round <= 16 {
            lat_d.basis().as_matrix().row(round - 1).to_vec()
        } else {
            sample_lattice_point(&mut rng, lat_d.basis(), 2)
        };
        let noise = if round.is_multiple_of(3) {
            vec![0.0; 16]
        } else {
            unit_noise_vec(&mut rng, 16, 1.85)
        };
        fill_noisy_target(&pt, &noise, &mut target);
        for (dst, &src) in target_bw.iter_mut().zip(&target) {
            *dst = src * 0.5;
        }
        lat_d
            .quantizer()
            .nearest(&target, &mut out_d, &mut scratch)
            .unwrap();
        bw16.nearest(&target_bw, &mut out_bw, 1_000_000, &mut bw_scratch)
            .unwrap();
        assert_eq!(out_d, pt.as_slice(), "round {round} MSD failed");
        assert_eq!(out_d, out_bw, "round {round} mismatch vs BarnesWall16");
    }
}

#[test]
fn bw32_two_level_oracle_and_packing_radius() {
    let rm15 = BinaryCode::reed_muller(1, 5).unwrap();
    let rm35 = BinaryCode::reed_muller(3, 5).unwrap();
    let bw32 = LatticeD::new(vec![rm15.clone(), rm35.clone()]).unwrap();
    assert_eq!(bw32.covolume().unwrap(), 1u128 << 32);
    assert!(bw32.is_schur_closed());
    assert_eq!(bw32.exact_minimum_norm_sq().unwrap(), Some(16));

    let expected_db = 10.0 * 4.0_f64.log10();
    let gains = bw32.gains().unwrap().unwrap();
    assert!((gains.nominal_coding_gain - 4.0).abs() < 1e-12);
    assert!((gains.nominal_coding_gain_db - expected_db).abs() < 1e-9);

    let vec_rm15: Vec<i64> = (0..32)
        .map(|c| i64::from(u8::from(rm15.generator().get(1, c))))
        .collect();
    assert_eq!(vec_rm15.iter().map(|&v| v * v).sum::<i64>(), 16);
    assert!(bw32.contains(&vec_rm15).unwrap());

    let last_row = rm35.dimension() - 1;
    let vec_rm35: Vec<i64> = (0..32)
        .map(|c| 2 * i64::from(u8::from(rm35.generator().get(last_row, c))))
        .collect();
    assert_eq!(vec_rm35.iter().map(|&v| v * v).sum::<i64>(), 16);
    assert!(bw32.contains(&vec_rm35).unwrap());

    let mut rng = CostRng::new(0xB32_0001);
    let mut scratch = Scratch::new(32);
    let mut out = [0i64; 32];
    let mut target = [0.0f64; 32];
    for _ in 0..32 {
        let pt = sample_lattice_point(&mut rng, bw32.basis(), 2);
        let noise = unit_noise_vec(&mut rng, 32, 1.85);
        fill_noisy_target(&pt, &noise, &mut target);
        bw32.quantizer()
            .nearest(&target, &mut out, &mut scratch)
            .unwrap();
        assert_eq!(out, pt.as_slice());
    }
}

#[test]
fn bw32_three_level_oracle_and_packing_radius() {
    let rm05 = BinaryCode::reed_muller(0, 5).unwrap();
    let rm25 = BinaryCode::reed_muller(2, 5).unwrap();
    let rm45 = BinaryCode::reed_muller(4, 5).unwrap();
    let bw32 = LatticeD::new(vec![rm05, rm25.clone(), rm45]).unwrap();
    assert_eq!(bw32.covolume().unwrap(), 1u128 << 48);
    assert!(bw32.is_schur_closed());
    assert_eq!(bw32.exact_minimum_norm_sq().unwrap(), Some(32));

    let expected_db = 10.0 * 4.0_f64.log10();
    let gains = bw32.gains().unwrap().unwrap();
    assert!((gains.nominal_coding_gain - 4.0).abs() < 1e-12);
    assert!((gains.nominal_coding_gain_db - expected_db).abs() < 1e-9);

    let all_ones = vec![1i64; 32];
    assert!(bw32.contains(&all_ones).unwrap());
    let last_rm25 = rm25.dimension() - 1;
    let vec_rm25: Vec<i64> = (0..32)
        .map(|c| 2 * i64::from(u8::from(rm25.generator().get(last_rm25, c))))
        .collect();
    assert_eq!(vec_rm25.iter().map(|&v| v * v).sum::<i64>(), 32);
    assert!(bw32.contains(&vec_rm25).unwrap());
    let mut vec_rm45 = vec![0i64; 32];
    vec_rm45[0] = 4;
    vec_rm45[1] = 4;
    assert!(bw32.contains(&vec_rm45).unwrap());

    let mut rng = CostRng::new(0xB32_0003);
    let mut scratch = Scratch::new(32);
    let mut out = [0i64; 32];
    let mut target = [0.0f64; 32];
    let radius = 0.9 * 2.0 * 2.0_f64.sqrt();
    for _ in 0..32 {
        let pt = sample_lattice_point(&mut rng, bw32.basis(), 2);
        let noise = unit_noise_vec(&mut rng, 32, radius);
        fill_noisy_target(&pt, &noise, &mut target);
        bw32.quantizer()
            .nearest(&target, &mut out, &mut scratch)
            .unwrap();
        assert_eq!(out, pt.as_slice());
    }
}

#[test]
fn constellation_c_non_lattice_distance_and_msd() {
    let spc3 = BinaryCode::single_parity_check(3).unwrap();
    let rep3 = BinaryCode::repetition(3).unwrap();
    let con_c = ConstellationC::new(vec![spc3, rep3]).unwrap();

    assert!(!con_c.is_lattice());
    assert_eq!(con_c.codes().len(), 2);
    assert_eq!(con_c.effective_covolume().unwrap(), 8);
    assert_eq!(con_c.minimum_distance_sq().unwrap(), 2);
    assert!((con_c.gains().unwrap().nominal_coding_gain - 0.5).abs() < 1e-12);

    let x = [1i64, 1, 0];
    let y = [1i64, 0, 1];
    let sum = [2i64, 1, 1];
    assert!(con_c.contains(&x).unwrap());
    assert!(con_c.contains(&y).unwrap());
    assert!(!con_c.contains(&sum).unwrap());

    let mut box_pts = Vec::new();
    for a in -4..=4i64 {
        for b in -4..=4i64 {
            for c in -4..=4i64 {
                let p = [a, b, c];
                if con_c.contains(&p).unwrap() {
                    box_pts.push(p);
                }
            }
        }
    }
    let mut min_dist_sq = i64::MAX;
    for (i, pi) in box_pts.iter().enumerate() {
        for pj in &box_pts[i + 1..] {
            let d2: i64 = pi
                .iter()
                .zip(pj)
                .map(|(&u, &v)| {
                    let diff = u - v;
                    diff * diff
                })
                .sum();
            min_dist_sq = min_dist_sq.min(d2);
        }
    }
    assert_eq!(min_dist_sq, 2);
    assert_eq!(min_dist_sq, con_c.minimum_distance_sq().unwrap());

    let mut scratch = Scratch::new(8);
    let mut rng = CostRng::new(0xC0C3);
    let mut out3 = [0i64; 3];
    for _ in 0..128 {
        let target: [f64; 3] = core::array::from_fn(|_| {
            f64::from(u32::try_from(rng.next_u64() % 121).unwrap()) * 0.1 - 6.0
        });
        con_c
            .quantizer()
            .nearest(&target, &mut out3, &mut scratch)
            .unwrap();
        assert!(con_c.contains(&out3).unwrap());
    }

    let mut coset = [0i64; 3];
    let mut dec0 = [0u64; 1];
    let mut dec1 = [0u64; 1];
    for m0 in 0..4u64 {
        for m1 in 0..2u64 {
            con_c
                .encode_coset_into(&[&[m0], &[m1]], &mut coset)
                .unwrap();
            assert!(con_c.contains(&coset).unwrap());
            con_c
                .extract_coset_into(&coset, &mut [&mut dec0, &mut dec1])
                .unwrap();
            assert_eq!(dec0[0], m0);
            assert_eq!(dec1[0], m1);
        }
    }
}

#[test]
fn constellation_c_matches_lattice_a_at_single_level() {
    let single_cases = [
        BinaryCode::extended_hamming(3)
            .unwrap()
            .with_strategy_exhaustive()
            .unwrap(),
        BinaryCode::extended_hamming(3).unwrap(),
        BinaryCode::hamming(3).unwrap(),
        BinaryCode::reed_muller1(3).unwrap(),
        BinaryCode::single_parity_check(4).unwrap(),
        BinaryCode::zero(4).unwrap(),
    ];
    let mut rng = CostRng::new(0xA0C1);
    let mut scratch = Scratch::new(8);

    for code in single_cases {
        let n = code.length();
        let lat_a = LatticeA::new(code.clone()).unwrap();
        let c1 = ConstellationC::new(vec![code]).unwrap();
        assert!(c1.is_lattice());
        assert_eq!(c1.is_maximum_likelihood(), lat_a.is_maximum_likelihood());
        assert_eq!(c1.effective_covolume().unwrap(), lat_a.covolume().unwrap());
        let mut out_a = vec![0i64; n];
        let mut out_c = vec![0i64; n];
        for _ in 0..32 {
            let target: Vec<f64> = (0..n)
                .map(|_| f64::from(u32::try_from(rng.next_u64() % 49).unwrap()) / 8.0 - 3.0)
                .collect();
            lat_a
                .quantizer()
                .nearest(&target, &mut out_a, &mut scratch)
                .unwrap();
            c1.quantizer()
                .nearest(&target, &mut out_c, &mut scratch)
                .unwrap();
            assert_eq!(out_c, out_a);
            assert_eq!(
                c1.contains(&out_c).unwrap(),
                lat_a.quantizer().contains(&out_c).unwrap()
            );
        }
    }
}

#[test]
fn lattice_d_non_schur_closed_chains() {
    let g0 = BitMatrix::from_rows(1, 3, &[0b011]).unwrap();
    let c0 = BinaryCode::from_generator(g0).unwrap();
    let c1 = BinaryCode::single_parity_check(3).unwrap();
    let c2 = c1.clone();
    let lat_d = LatticeD::new(vec![c0, c1, c2]).unwrap();

    assert_eq!(lat_d.covolume().unwrap(), 16);
    assert!(!lat_d.is_schur_closed());
    assert_eq!(lat_d.exact_minimum_norm_sq().unwrap(), None);
    assert_eq!(lat_d.gains().unwrap(), None);
    assert!(lat_d.lower_bound_gains().is_ok());
    assert_eq!(lat_d.nested_basis().rows(), 2);

    let coord_map = lat_d.basis().coordinate_map().unwrap();
    for x0 in -4..=4i64 {
        for x1 in -4..=4i64 {
            for x2 in -4..=4i64 {
                let pt = [x0, x1, x2];
                let expected = coord_map.coordinates(&pt).unwrap().is_some();
                assert_eq!(lat_d.contains(&pt).unwrap(), expected, "pt = {pt:?}");
            }
        }
    }

    let mut scratch = Scratch::new(3);
    let mut coset = [0i64; 3];
    let mut dec0 = [0u64; 1];
    let mut dec1 = [0u64; 1];
    let mut dec2 = [0u64; 1];
    let mut decoded = [0i64; 3];
    for u0 in 0..2u64 {
        for u1 in 0..4u64 {
            for u2 in 0..4u64 {
                lat_d
                    .encode_coset_into(&[&[u0], &[u1], &[u2]], &mut coset)
                    .unwrap();
                assert!(lat_d.contains(&coset).unwrap());
                let shifted = [coset[0] - 8, coset[1] + 8, coset[2]];
                assert!(lat_d.contains(&shifted).unwrap());
                lat_d
                    .extract_coset_into(&shifted, &mut [&mut dec0, &mut dec1, &mut dec2])
                    .unwrap();
                assert_eq!((dec0[0], dec1[0], dec2[0]), (u0, u1, u2));

                let target = [
                    f64::from(i32::try_from(shifted[0]).unwrap()),
                    f64::from(i32::try_from(shifted[1]).unwrap()),
                    f64::from(i32::try_from(shifted[2]).unwrap()),
                ];
                lat_d
                    .quantizer()
                    .nearest(&target, &mut decoded, &mut scratch)
                    .unwrap();
                assert_eq!(decoded, shifted);
            }
        }
    }

    let mut gen9 = BitMatrix::zeros(3, 9).unwrap();
    for col in [0, 3, 4, 5, 6] {
        gen9.set(0, col, true);
    }
    for col in [1, 3, 4, 7, 8] {
        gen9.set(1, col, true);
    }
    for col in [2, 5, 6, 7, 8] {
        gen9.set(2, col, true);
    }
    let code9 = BinaryCode::from_generator(gen9).unwrap();
    let lat9 = LatticeD::new(vec![code9.clone(), code9.clone()]).unwrap();
    let con9 = ConstellationC::new(vec![code9.clone(), code9]).unwrap();
    assert!(!lat9.is_schur_closed());
    assert_eq!(lat9.distance_sq_lower_bound().unwrap(), 3);
    assert_eq!(lat9.exact_minimum_norm_sq().unwrap(), None);
    assert_eq!(lat9.minimum_norm_sq().unwrap(), 5);
    assert!(!lat9.contains(&[1, 1, 1, 0, 0, 0, 0, 0, 0]).unwrap());
    assert!(con9.contains(&[1, 1, 1, 0, 0, 0, 0, 0, 0]).unwrap());
}

#[test]
fn configuration_rejections() {
    assert_eq!(
        ConstellationC::new(Vec::new()).unwrap_err(),
        ConfigError::Degenerate
    );
    assert_eq!(
        LatticeD::new(Vec::new()).unwrap_err(),
        ConfigError::Degenerate
    );

    assert_eq!(
        ConstellationC::new(vec![BinaryCode::zero(4).unwrap(); MAX_LEVELS + 1]).unwrap_err(),
        ConfigError::ParameterTooLarge {
            value: MAX_LEVELS + 1,
            max: MAX_LEVELS
        }
    );
    assert_eq!(
        LatticeD::new(vec![BinaryCode::zero(4).unwrap(); MAX_LEVELS + 1]).unwrap_err(),
        ConfigError::ParameterTooLarge {
            value: MAX_LEVELS + 1,
            max: MAX_LEVELS
        }
    );

    assert_eq!(
        ConstellationC::new(vec![
            BinaryCode::zero(4).unwrap(),
            BinaryCode::zero(5).unwrap()
        ])
        .unwrap_err(),
        ConfigError::DimensionMismatch {
            expected: 4,
            got: 5
        }
    );
    assert_eq!(
        LatticeD::new(vec![
            BinaryCode::zero(4).unwrap(),
            BinaryCode::zero(5).unwrap()
        ])
        .unwrap_err(),
        ConfigError::DimensionMismatch {
            expected: 4,
            got: 5
        }
    );

    assert_eq!(
        LatticeD::new(vec![
            BinaryCode::repetition(4).unwrap(),
            BinaryCode::zero(4).unwrap(),
        ])
        .unwrap_err(),
        ConfigError::NotNested { level: 0 }
    );
    assert_eq!(
        LatticeD::new(vec![
            BinaryCode::zero(4).unwrap(),
            BinaryCode::repetition(4).unwrap(),
            BinaryCode::zero(4).unwrap(),
        ])
        .unwrap_err(),
        ConfigError::NotNested { level: 1 }
    );

    assert_eq!(
        LatticeD::new(vec![BinaryCode::repetition(1024).unwrap()]).unwrap_err(),
        ConfigError::ParameterTooLarge {
            value: 1025,
            max: MAX_DIM
        }
    );
}

#[test]
fn covolume_overflow_and_u128_clamping() {
    let overflow_c = ConstellationC::new(vec![BinaryCode::zero(64).unwrap(); 2]).unwrap();
    let overflow_d = LatticeD::new(vec![BinaryCode::zero(64).unwrap(); 2]).unwrap();
    let expected_overflow = ConfigError::Lattice(
        RangeError::Overflow {
            op: Op::Mul,
            width_bits: 128,
        }
        .into(),
    );
    assert_eq!(
        overflow_c.effective_covolume().unwrap_err(),
        expected_overflow
    );
    assert_eq!(overflow_d.covolume().unwrap_err(), expected_overflow);
    assert!(overflow_c.gains().is_ok());
    assert!(overflow_d.gains().unwrap().is_some());

    let mut codes30_c = vec![BinaryCode::zero(1024).unwrap(); MAX_LEVELS - 1];
    codes30_c.push(BinaryCode::repetition(1024).unwrap());
    let max_c = ConstellationC::new(codes30_c).unwrap();
    assert_eq!(max_c.minimum_distance_sq().unwrap(), 1i64 << 60);

    let mut codes30_d = vec![BinaryCode::zero(16).unwrap(); MAX_LEVELS - 1];
    codes30_d.push(BinaryCode::repetition(16).unwrap());
    let max_d = LatticeD::new(codes30_d).unwrap();
    assert_eq!(max_d.distance_sq_lower_bound().unwrap(), 1i64 << 60);
}

#[test]
fn all_zero_modem_and_non_ml_rejection() {
    let zero_chain = vec![BinaryCode::zero(4).unwrap(), BinaryCode::zero(4).unwrap()];
    let zero_c = ConstellationC::new(zero_chain.clone()).unwrap();
    let zero_d = LatticeD::new(zero_chain).unwrap();
    assert!(zero_c.is_maximum_likelihood());
    assert!(zero_d.is_maximum_likelihood());
    assert!(zero_d.is_schur_closed());
    assert_eq!(zero_d.covolume().unwrap(), 256);
    assert_eq!(zero_d.exact_minimum_norm_sq().unwrap(), Some(16));
    assert_eq!(
        zero_d.basis().as_matrix(),
        &IntMatrix::from_rows(4, 4, &[4, 0, 0, 0, 0, 4, 0, 0, 0, 0, 4, 0, 0, 0, 0, 4]).unwrap()
    );

    let modem = VoronoiCodec::from_lattice_d(zero_d, 2).unwrap();
    let mut modem_scratch = ModemScratch::new(4);
    let mut stream = DitherStream::new(0x0D04, 0).unwrap();
    let mut dither = [0.0f64; 4];
    let mut tx = [0.0f64; 4];
    let mut coords = [0i64; 4];
    for message in 0..16u128 {
        modem
            .dither_into(&mut stream, &mut dither, &mut modem_scratch)
            .unwrap();
        modem
            .encode_into(message, &dither, &mut tx, &mut modem_scratch)
            .unwrap();
        let recovered = modem
            .decode_into(f64::INFINITY, &tx, &dither, &mut coords, &mut modem_scratch)
            .unwrap();
        assert_eq!(recovered, message);
    }

    let non_ml_multi = LatticeD::new(vec![
        BinaryCode::reed_muller(0, 4).unwrap(),
        BinaryCode::reed_muller(2, 4).unwrap(),
    ])
    .unwrap();
    assert_eq!(
        VoronoiCodec::from_lattice_d(non_ml_multi, 2).unwrap_err(),
        ConfigError::RequiresMaximumLikelihood
    );
    let non_ml_syndrome = LatticeD::new(vec![BinaryCode::extended_hamming(3).unwrap()]).unwrap();
    assert_eq!(
        VoronoiCodec::from_lattice_d(non_ml_syndrome, 2).unwrap_err(),
        ConfigError::RequiresMaximumLikelihood
    );
}

#[test]
fn i64_min_membership_and_coset_extraction() {
    let rep4 = BinaryCode::repetition(4).unwrap();
    let spc4 = BinaryCode::single_parity_check(4).unwrap();
    let con_c = ConstellationC::new(vec![rep4.clone(), spc4.clone()]).unwrap();
    let lat_d = LatticeD::new(vec![rep4, spc4]).unwrap();

    assert_eq!(
        con_c.contains(&[0, 0]).unwrap_err(),
        LatticeError::Range(RangeError::Shape {
            expected: 4,
            found: 2
        })
    );
    assert_eq!(
        lat_d.contains(&[0, 0]).unwrap_err(),
        LatticeError::Range(RangeError::Shape {
            expected: 4,
            found: 2
        })
    );

    let min_pt = [i64::MIN; 4];
    let min_plus_one = [i64::MIN + 1; 4];
    let bad_min_pt = [i64::MIN + 1, i64::MIN, i64::MIN, i64::MIN];
    let mut s0 = [0xDEAD_BEEF_u64; 1];
    let mut s1 = [0xCAFE_BABE_u64; 1];

    assert!(con_c.contains(&min_pt).unwrap());
    assert!(con_c.contains(&min_plus_one).unwrap());
    assert!(!con_c.contains(&bad_min_pt).unwrap());
    con_c
        .extract_coset_into(&min_pt, &mut [&mut s0, &mut s1])
        .unwrap();
    assert_eq!((s0[0], s1[0]), (0, 0));
    con_c
        .extract_coset_into(&min_plus_one, &mut [&mut s0, &mut s1])
        .unwrap();
    assert_eq!((s0[0], s1[0]), (1, 0));

    assert!(lat_d.contains(&min_pt).unwrap());
    assert!(lat_d.contains(&min_plus_one).unwrap());
    assert!(!lat_d.contains(&bad_min_pt).unwrap());
    lat_d
        .extract_coset_into(&min_pt, &mut [&mut s0, &mut s1])
        .unwrap();
    assert_eq!((s0[0], s1[0]), (0, 0));
    lat_d
        .extract_coset_into(&min_plus_one, &mut [&mut s0, &mut s1])
        .unwrap();
    assert_eq!((s0[0], s1[0]), (1, 0));
}

#[test]
fn transactional_extract_and_mixed_zero_levels() {
    let rep4 = BinaryCode::repetition(4).unwrap();
    let spc4 = BinaryCode::single_parity_check(4).unwrap();
    let con_c = ConstellationC::new(vec![rep4.clone(), spc4.clone()]).unwrap();
    let lat_d = LatticeD::new(vec![rep4, spc4]).unwrap();

    // Level 0 valid ([1,1,1,1]), level 1 invalid ([1,0,0,0] mod 2):
    // both output slices stay untouched on error.
    let partial_bad = [3i64, 1, 1, 1];
    let mut s0 = [0x1111_2222_3333_4444_u64; 1];
    let mut s1 = [0x5555_6666_7777_8888_u64; 1];
    assert_eq!(
        con_c
            .extract_coset_into(&partial_bad, &mut [&mut s0, &mut s1])
            .unwrap_err(),
        CodecError::NotInLattice
    );
    assert_eq!(s0[0], 0x1111_2222_3333_4444);
    assert_eq!(s1[0], 0x5555_6666_7777_8888);
    assert_eq!(
        lat_d
            .extract_coset_into(&partial_bad, &mut [&mut s0, &mut s1])
            .unwrap_err(),
        CodecError::NotInLattice
    );
    assert_eq!(s0[0], 0x1111_2222_3333_4444);
    assert_eq!(s1[0], 0x5555_6666_7777_8888);

    // Mixed zero/nonzero dimension level encoding and extraction.
    let mixed_c = ConstellationC::new(vec![
        BinaryCode::zero(4).unwrap(),
        BinaryCode::repetition(4).unwrap(),
    ])
    .unwrap();
    let mixed_d = LatticeD::new(vec![
        BinaryCode::zero(4).unwrap(),
        BinaryCode::repetition(4).unwrap(),
    ])
    .unwrap();
    let mut empty0 = [];
    let mut one1 = [0u64; 1];
    let mut out4 = [-99i64; 4];
    mixed_c.encode_coset_into(&[&[], &[1]], &mut out4).unwrap();
    assert_eq!(out4, [2, 2, 2, 2]);
    mixed_c
        .extract_coset_into(&out4, &mut [&mut empty0, &mut one1])
        .unwrap();
    assert_eq!(one1[0], 1);
    one1[0] = 0;
    mixed_d.encode_coset_into(&[&[], &[1]], &mut out4).unwrap();
    assert_eq!(out4, [2, 2, 2, 2]);
    mixed_d
        .extract_coset_into(&out4, &mut [&mut empty0, &mut one1])
        .unwrap();
    assert_eq!(one1[0], 1);
}

#[test]
fn coset_encode_length_and_bit_guards() {
    let rep4 = BinaryCode::repetition(4).unwrap();
    let spc4 = BinaryCode::single_parity_check(4).unwrap();
    let con_c = ConstellationC::new(vec![rep4.clone(), spc4.clone()]).unwrap();
    let lat_d = LatticeD::new(vec![rep4, spc4]).unwrap();

    let mut wrong_out = [-77i64; 4];
    for is_d in [false, true] {
        let enc_err = if is_d {
            lat_d.encode_coset_into(&[&[0], &[0b1000]], &mut wrong_out)
        } else {
            con_c.encode_coset_into(&[&[0], &[0b1000]], &mut wrong_out)
        };
        assert_eq!(
            enc_err.unwrap_err(),
            CodecError::MessageBits {
                bit: 3,
                dimension: 3
            }
        );
        assert_eq!(wrong_out, [-77; 4]);

        let len_err = if is_d {
            lat_d.encode_coset_into(&[&[0]], &mut wrong_out)
        } else {
            con_c.encode_coset_into(&[&[0]], &mut wrong_out)
        };
        assert_eq!(
            len_err.unwrap_err(),
            CodecError::LengthMismatch {
                expected: 2,
                got: 1
            }
        );
        let out_err = if is_d {
            lat_d.encode_coset_into(&[&[0], &[0]], &mut wrong_out[..3])
        } else {
            con_c.encode_coset_into(&[&[0], &[0]], &mut wrong_out[..3])
        };
        assert_eq!(
            out_err.unwrap_err(),
            CodecError::LengthMismatch {
                expected: 4,
                got: 3
            }
        );
        let word_err = if is_d {
            lat_d.encode_coset_into(&[&[0], &[]], &mut wrong_out)
        } else {
            con_c.encode_coset_into(&[&[0], &[]], &mut wrong_out)
        };
        assert_eq!(
            word_err.unwrap_err(),
            CodecError::LengthMismatch {
                expected: 1,
                got: 0
            }
        );
    }
}

#[test]
fn sized_stack_buckets_cover_all_dimensions() {
    for n in [64usize, 128, 300] {
        let c = ConstellationC::new(vec![BinaryCode::zero(n).unwrap()]).unwrap();
        let d = LatticeD::new(vec![BinaryCode::zero(n).unwrap()]).unwrap();
        let target = vec![0.2_f64; n];
        let mut out = vec![0i64; n];
        let mut scratch = Scratch::new(n);
        c.nearest(&target, &mut out, &mut scratch).unwrap();
        assert!(c.contains(&out).unwrap());
        d.nearest(&target, &mut out, &mut scratch).unwrap();
        assert!(d.contains(&out).unwrap());

        let mut rep = vec![0i64; n];
        c.encode_coset_into(&[&[]], &mut rep).unwrap();
        let mut empty = [];
        c.extract_coset_into(&rep, &mut [&mut empty]).unwrap();
        d.encode_coset_into(&[&[]], &mut rep).unwrap();
        d.extract_coset_into(&rep, &mut [&mut empty]).unwrap();
    }
}

#[test]
fn coset_extract_length_guards() {
    let rep4 = BinaryCode::repetition(4).unwrap();
    let spc4 = BinaryCode::single_parity_check(4).unwrap();
    let con_c = ConstellationC::new(vec![rep4.clone(), spc4.clone()]).unwrap();
    let lat_d = LatticeD::new(vec![rep4, spc4]).unwrap();

    let mut s1 = [0x9999_u64; 1];
    let mut bad_s0 = [0xAAAA_u64; 1];
    let mut bad_s1 = [0xBBBB_u64; 2];
    for is_d in [false, true] {
        let pt_err = if is_d {
            lat_d.extract_coset_into(&[0; 3], &mut [&mut bad_s0, &mut s1])
        } else {
            con_c.extract_coset_into(&[0; 3], &mut [&mut bad_s0, &mut s1])
        };
        assert_eq!(
            pt_err.unwrap_err(),
            CodecError::LengthMismatch {
                expected: 4,
                got: 3
            }
        );
        let lvl_err = if is_d {
            lat_d.extract_coset_into(&[0; 4], &mut [&mut bad_s0])
        } else {
            con_c.extract_coset_into(&[0; 4], &mut [&mut bad_s0])
        };
        assert_eq!(
            lvl_err.unwrap_err(),
            CodecError::LengthMismatch {
                expected: 2,
                got: 1
            }
        );
        let slice_err = if is_d {
            lat_d.extract_coset_into(&[0; 4], &mut [&mut bad_s0, &mut bad_s1])
        } else {
            con_c.extract_coset_into(&[0; 4], &mut [&mut bad_s0, &mut bad_s1])
        };
        assert_eq!(
            slice_err.unwrap_err(),
            CodecError::LengthMismatch {
                expected: 1,
                got: 2
            }
        );
        assert_eq!(bad_s0[0], 0xAAAA);
        assert_eq!(bad_s1, [0xBBBB; 2]);
    }
}

fn check_quantizer_guards(q: &dyn Quantizer, lat_d: &LatticeD) {
    let mut scratch = Scratch::new(4);
    let mut q_out = [55i64; 4];
    assert_eq!(
        q.nearest(&[1.0, f64::NAN, 0.0, 0.0], &mut q_out, &mut scratch)
            .unwrap_err(),
        DecodeError::NonFinite { index: 1 }
    );
    assert_eq!(q_out, [55; 4]);
    assert_eq!(
        q.nearest(
            &[0.0, 0.0, COORD_LIMIT * 2.0, 0.0],
            &mut q_out,
            &mut scratch
        )
        .unwrap_err(),
        DecodeError::CoordinateOutOfRange { index: 2 }
    );
    assert_eq!(q_out, [55; 4]);
    assert_eq!(
        q.nearest(&[0.0; 3], &mut q_out, &mut scratch).unwrap_err(),
        DecodeError::LengthMismatch {
            expected: 4,
            found: 3
        }
    );
    assert_eq!(q_out, [55; 4]);
    assert_eq!(
        q.nearest(&[0.0; 4], &mut q_out[..3], &mut scratch)
            .unwrap_err(),
        DecodeError::LengthMismatch {
            expected: 4,
            found: 3
        }
    );
    assert_eq!(q_out, [55; 4]);

    q.nearest(
        &[-COORD_LIMIT, -COORD_LIMIT, COORD_LIMIT, COORD_LIMIT],
        &mut q_out,
        &mut scratch,
    )
    .unwrap();
    assert!(lat_d.contains(&q_out).unwrap());
}

#[test]
fn quantizer_coord_limit_and_non_finite_guards() {
    let rep4 = BinaryCode::repetition(4).unwrap();
    let spc4 = BinaryCode::single_parity_check(4).unwrap();
    let con_c = ConstellationC::new(vec![rep4.clone(), spc4.clone()]).unwrap();
    let lat_d = LatticeD::new(vec![rep4, spc4]).unwrap();

    check_quantizer_guards(con_c.quantizer(), &lat_d);
    check_quantizer_guards(lat_d.quantizer(), &lat_d);
}
