//! Integration tests and differential oracles for `latticode::ldlc`:
//! - Exact dyadic unit-lower-triangular `PreparedEnumerator` ML oracle,
//! - Deterministic wire-pinned Latin-square & lower-triangular ensembles,
//! - Uniform & `PinnedZero` tail dithering/shaping power invariants,
//! - `wchannel`-driven Poltyrev & shaped-modem AWGN convergence,
//! - Full configuration/runtime validation and transactional error contracts.

#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]
#![allow(clippy::cast_precision_loss, clippy::float_cmp)]

use core::num::NonZeroU32;

use lattica::basis::Basis;
use lattica::reduce::Delta;
use lattica_engine::{PreparedEnumerationScratch, PreparedEnumerator};
use latticode::ldlc::{
    CheckEnvelope, CoordinateSpec, DOMAIN_LDLC_LATIN, DOMAIN_LDLC_TRI, DecodeReport, Gaussian,
    LU_DET_MAX_DIM, LdlcLattice, LdlcModem, LdlcScratch, MixtureConfig, Schedule, TriangularLdlc,
    WeightProfile,
};
use latticode::{CodecError, ConfigError, DitherStream};
use wchannel::observation::RealAwgn;
use wchannel::rng::Seed;

fn fnv1a_step(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01B3);
    }
    hash
}

fn lattice_fingerprint(lat: &LdlcLattice) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325_u64;
    hash = fnv1a_step(hash, &lat.dim().to_le_bytes());
    let g = lat.graph();
    for c in 0..g.check_count() {
        let nbrs = g.check_neighbors(c).unwrap();
        hash = fnv1a_step(hash, &nbrs.len().to_le_bytes());
        for &v in nbrs {
            hash = fnv1a_step(hash, &v.to_le_bytes());
        }
    }
    for &w in lat.edge_weights() {
        hash = fnv1a_step(hash, &w.to_bits().to_le_bytes());
    }
    hash
}

#[test]
fn dyadic_triangular_decoder_matches_prepared_enumerator_ml_oracle() {
    // 8-dimensional dyadic lower-triangular matrix H with entries in {-0.5, 0, +0.5, +1.0}:
    // Row 0: [1]
    // Row 1: [-0.5, 1]
    // Row 2: [0.5, 0, 1]
    // Row 3: [0, 0.5, 0, 1]
    // Row 4: [0, 0, -0.5, 0, 1]
    // Row 5: [0, 0, 0, 0.5, 0, 1]
    // Row 6: [0, 0, 0, 0, -0.5, 0, 1]
    // Row 7: [0.5, 0, 0, 0, 0, 0, 0, 1]
    let row_ptr = [0, 1, 3, 5, 7, 9, 11, 13, 15];
    let col_idx = [0, 0, 1, 0, 2, 1, 3, 2, 4, 3, 5, 4, 6, 0, 7];
    let weights = [
        1.0, -0.5, 1.0, 0.5, 1.0, 0.5, 1.0, -0.5, 1.0, 0.5, 1.0, -0.5, 1.0, 0.5, 1.0,
    ];
    let tri = TriangularLdlc::from_lower_csr(8, &row_ptr, &col_idx, &weights).unwrap();

    // Exact D * H^-1 transpose rows (with D = 8 so all entries are integers).
    let d_scale = 8_i64;
    let mut b_rows = vec![0_i64; 64];
    for c in 0..8usize {
        let mut g = [0_i64; 8];
        for i in 0..8usize {
            let mut sum = 0_i64;
            for idx in row_ptr[i]..(row_ptr[i + 1] - 1) {
                let h2 = if weights[idx] > 0.0 { 1_i64 } else { -1_i64 };
                sum += h2 * g[col_idx[idx] as usize];
            }
            let rhs = if i == c { 2 * d_scale } else { 0 } - sum;
            assert_eq!(rhs.rem_euclid(2), 0);
            g[i] = rhs / 2;
        }
        for i in 0..8usize {
            b_rows[c * 8 + i] = g[i];
        }
    }

    let basis = Basis::from_rows(8, 8, &b_rows).unwrap();
    let gram = basis.gram().unwrap();
    let enumerator = PreparedEnumerator::new(&gram, Delta::STRONG).unwrap();
    let mut enum_scratch = PreparedEnumerationScratch::new();
    let mut enum_coords = [0_i64; 8];

    let vectors: [[i64; 8]; 3] = [
        [1, -2, 0, 1, 3, -1, 2, 0],
        [-3, 1, 2, -2, 0, 2, -1, 1],
        [0, 0, -1, 1, -2, 1, 0, -2],
    ];
    let eps = [0.06, -0.05, 0.04, -0.07, 0.05, -0.04, 0.06, -0.05];

    for schedule in [
        Schedule::Flooding,
        Schedule::Layered,
        Schedule::Shuffled,
        Schedule::LayeredWindow { span: 2 },
    ] {
        let dec = tri.decoder(schedule, 30).unwrap();
        let mut ws = dec.workspace().unwrap();
        let mut x_true = [0.0_f64; 8];
        let mut y = [0.0_f64; 8];
        let mut t_basis = [0.0_f64; 8];
        let mut out_x = [0.0_f64; 8];
        let mut out_b = [0_i64; 8];

        for &b in &vectors {
            tri.encode_lattice_into(&b, &mut x_true).unwrap();
            for i in 0..8usize {
                y[i] = x_true[i] + eps[i];
            }
            tri.as_lattice().eval_checks_into(&y, &mut t_basis).unwrap();
            enumerator
                .nearest_ml(&t_basis, &mut enum_coords, 1_000_000, &mut enum_scratch)
                .unwrap();
            let rep = dec
                .decode_integers_into(&y, 0.015, &mut ws, &mut out_x, &mut out_b)
                .unwrap();
            assert!(rep.converged, "schedule {schedule:?} did not converge");
            assert_eq!(out_b, b);
            assert_eq!(out_b, enum_coords);
        }
    }
}

#[test]
fn latin_square_and_triangular_ensembles_are_wire_pinned() {
    assert_eq!(DOMAIN_LDLC_LATIN, 0x4C44_4C43_4C41_544E);
    assert_eq!(DOMAIN_LDLC_TRI, 0x4C44_4C43_5452_4931);

    // 1. Latin-square n >= 2d - 2 with unit covolume normalization.
    let lat_big =
        LdlcLattice::latin_square(24, 5, &WeightProfile::OneAndInvSqrtD, 0x1234_5678, true)
            .unwrap();
    let lat_big_again =
        LdlcLattice::latin_square(24, 5, &WeightProfile::OneAndInvSqrtD, 0x1234_5678, true)
            .unwrap();
    assert_eq!(
        lattice_fingerprint(&lat_big),
        lattice_fingerprint(&lat_big_again)
    );
    assert_eq!(lat_big.dim(), 24);
    assert!((lat_big.log2_abs_det().unwrap()).abs() < 1e-12);
    assert!((lat_big.log2_covolume().unwrap()).abs() < 1e-12);
    for c in 0..24u32 {
        assert_eq!(lat_big.graph().check_neighbors(c).unwrap().len(), 5);
    }
    for v in 0..24u32 {
        assert_eq!(lat_big.graph().variable_edges(v).unwrap().len(), 5);
    }

    // 2. Latin-square cyclic fallback when d <= n < 2d - 2.
    let lat_small = LdlcLattice::latin_square(
        8,
        7,
        &WeightProfile::PowerLaw { exponent: 0.75 },
        0xCAFE_BABE,
        false,
    )
    .unwrap();
    assert_eq!(lat_small.dim(), 8);
    assert!(lat_small.log2_abs_det().is_some());
    for c in 0..8u32 {
        assert_eq!(lat_small.graph().check_neighbors(c).unwrap().len(), 7);
    }
    for v in 0..8u32 {
        assert_eq!(lat_small.graph().variable_edges(v).unwrap().len(), 7);
    }

    // 3. Lower-triangular ensemble across d = 1, d = 4, and d = 7 (Sommer-Feder-Shalvi canonical degree).
    let tri1 = TriangularLdlc::seeded(12, 1, &WeightProfile::OneAndInvSqrtD, 7).unwrap();
    assert_eq!(tri1.edge_weights(), &vec![1.0; 12][..]);
    assert_eq!(tri1.as_lattice().log2_abs_det(), Some(0.0));

    let tri7 = TriangularLdlc::seeded(40, 7, &WeightProfile::OneAndInvSqrtD, 0xD7_0007).unwrap();
    let tri7_again =
        TriangularLdlc::seeded(40, 7, &WeightProfile::OneAndInvSqrtD, 0xD7_0007).unwrap();
    assert_eq!(
        lattice_fingerprint(tri7.as_lattice()),
        lattice_fingerprint(tri7_again.as_lattice())
    );

    let g = tri7.graph();
    let w = tri7.edge_weights();
    let mut off_col_deg = vec![0usize; 40];
    for row in 0..40usize {
        let range = g.check_edge_range(row as u32).unwrap();
        let expected_deg = row.min(6) + 1;
        assert_eq!(range.len(), expected_deg);
        let nbrs = g.check_neighbors(row as u32).unwrap();
        assert_eq!(*nbrs.last().unwrap(), row as u32);
        assert_eq!(w[range.end - 1], 1.0);
        for &col in &nbrs[..nbrs.len() - 1] {
            assert!((col as usize) < row);
            off_col_deg[col as usize] += 1;
        }
    }
    for (col, &deg) in off_col_deg.iter().enumerate() {
        assert!(
            deg <= 12,
            "column {col} off-diag degree {deg} exceeded 2*(d-1)"
        );
    }
}

#[test]
fn ldlc_modem_shaping_power_and_roundtrips() {
    let lat = TriangularLdlc::seeded(64, 5, &WeightProfile::OneAndInvSqrtD, 0x504F_5745).unwrap();
    let modem = LdlcModem::uniform(lat, 4).unwrap();
    assert_eq!(modem.dim(), 64);
    assert!((modem.rate() - 2.0).abs() < 1e-12);
    let exact_p = 16.0 / 12.0;
    assert!((modem.average_power().unwrap() - exact_p).abs() < 1e-12);

    let (alpha, sigma_eff) = modem.mmse_parameters(0.05).unwrap().unwrap();
    assert!((alpha - exact_p / (exact_p + 0.05)).abs() < 1e-12);
    assert!((sigma_eff - (exact_p * 0.05) / (exact_p + 0.05)).abs() < 1e-12);

    let mut scratch = modem.scratch();
    assert_eq!(scratch.dim(), 64);
    let mut stream = DitherStream::new(0xD17E_AA01, 1).unwrap();
    let mut dither = vec![0.0_f64; 64];
    let mut tx = vec![0.0_f64; 64];
    let mut decoded_syms = vec![0_i64; 64];
    let msg: Vec<i64> = (0..64).map(|i| i64::from((i * 3 + 1) % 4)).collect();

    // Empirical TX variance over 4,000 samples against exact hypercube power P = L^2 / 12.
    let n_frames = 4_000usize;
    let mut sum_sq = 0.0_f64;
    let mut sum_sq_sq = 0.0_f64;
    for frame in 0..n_frames {
        let mut frame_msg = msg.clone();
        frame_msg[0] = i64::try_from(frame % 4).unwrap();
        modem
            .dither_into(&mut stream, &mut dither, &mut scratch)
            .unwrap();
        modem
            .encode_dithered_into(&frame_msg, &dither, &mut tx, &mut scratch)
            .unwrap();
        let mut frame_power = 0.0_f64;
        for &val in &tx {
            assert!(
                (-2.0..2.0).contains(&val),
                "transmitted coordinate {val} outside [-2, 2)"
            );
            frame_power += val * val;
        }
        frame_power /= 64.0;
        sum_sq += frame_power;
        sum_sq_sq += frame_power * frame_power;
    }
    let mean_p = sum_sq / (n_frames as f64);
    let var_p = (sum_sq_sq / (n_frames as f64)) - mean_p * mean_p;
    let se_p = (var_p / (n_frames as f64)).sqrt();
    assert!(
        (mean_p - exact_p).abs() < 5.0 * se_p,
        "empirical power {mean_p} diverged from exact {exact_p} (SE {se_p})"
    );

    // Noiseless roundtrips for both undithered and dithered paths (raw and MMSE).
    let dec = modem.decoder(Schedule::Layered, 15).unwrap();
    let mut ws = dec.workspace().unwrap();
    modem.encode_into(&msg, &mut tx, &mut scratch).unwrap();
    let rep_undith = modem
        .decode_into(
            &dec,
            &tx,
            0.005,
            false,
            &mut ws,
            &mut decoded_syms,
            &mut scratch,
        )
        .unwrap();
    assert!(rep_undith.converged);
    assert_eq!(decoded_syms, msg);

    modem
        .dither_into(&mut stream, &mut dither, &mut scratch)
        .unwrap();
    modem
        .encode_dithered_into(&msg, &dither, &mut tx, &mut scratch)
        .unwrap();
    for mmse in [false, true] {
        let rep = modem
            .decode_dithered_into(
                &dec,
                &tx,
                &dither,
                0.005,
                mmse,
                &mut ws,
                &mut decoded_syms,
                &mut scratch,
            )
            .unwrap();
        assert!(rep.converged);
        assert_eq!(decoded_syms, msg);
    }
}

#[test]
fn ldlc_modem_pinned_zero_tail_dither_and_recovery() {
    let lat = TriangularLdlc::seeded(64, 5, &WeightProfile::OneAndInvSqrtD, 0x504F_5745).unwrap();
    let p_modem = LdlcModem::with_pinned_tail(lat.clone(), 4, 8).unwrap();
    assert!((p_modem.rate() - 2.0 * (56.0 / 64.0)).abs() < 1e-12);
    assert!(p_modem.average_power().is_none());
    assert!(p_modem.mmse_parameters(0.05).unwrap().is_some());

    let mut scratch = p_modem.scratch();
    let mut stream = DitherStream::new(0xD17E_AA02, 1).unwrap();
    let mut dither = vec![0.0_f64; 64];
    let mut tx = vec![0.0_f64; 64];
    let mut decoded_syms = vec![0_i64; 64];
    let mut p_msg: Vec<i64> = (0..64).map(|i| i64::from((i * 3 + 1) % 4)).collect();
    for slot in &mut p_msg[56..] {
        *slot = 0;
    }
    p_modem
        .dither_into(&mut stream, &mut dither, &mut scratch)
        .unwrap();
    p_modem
        .encode_dithered_into(&p_msg, &dither, &mut tx, &mut scratch)
        .unwrap();

    let mut hd = vec![0.0_f64; 64];
    let mut hx = vec![0.0_f64; 64];
    let mut h_lam = vec![0.0_f64; 64];
    let lambda_tx: Vec<f64> = tx.iter().zip(&dither).map(|(x, d)| x + d).collect();
    lat.as_lattice().eval_checks_into(&dither, &mut hd).unwrap();
    lat.as_lattice().eval_checks_into(&tx, &mut hx).unwrap();
    lat.as_lattice()
        .eval_checks_into(&lambda_tx, &mut h_lam)
        .unwrap();
    for row in 56..64 {
        assert!(hd[row].abs() < 1e-12, "row {row} Hd = {}", hd[row]);
        assert!(hx[row].abs() < 1e-12, "row {row} Hx = {}", hx[row]);
        assert!(h_lam[row].abs() < 1e-12, "row {row} Hlam = {}", h_lam[row]);
    }

    let p_dec = p_modem.decoder(Schedule::Layered, 25).unwrap();
    let mut p_ws = p_dec.workspace().unwrap();
    for mmse in [false, true] {
        let rep = p_modem
            .decode_dithered_into(
                &p_dec,
                &tx,
                &dither,
                0.01,
                mmse,
                &mut p_ws,
                &mut decoded_syms,
                &mut scratch,
            )
            .unwrap();
        assert!(rep.converged);
        assert_eq!(decoded_syms, p_msg);
    }
}

#[test]
fn wchannel_poltyrev_and_shaped_modem_awgn_waterfalls() {
    // 1. Unshaped Poltyrev channel over wchannel RealAwgn.
    let lat = LdlcLattice::latin_square(64, 5, &WeightProfile::OneAndInvSqrtD, 0x4157_474E, true)
        .unwrap();
    let dec = lat.decoder(Schedule::Layered, 40).unwrap();
    let mut ws = dec.workspace().unwrap();

    let sig_poltyrev = lat.poltyrev_sigma_sq().unwrap();
    let sigma_sq_hi = sig_poltyrev / 10.0_f64.powf(1.2); // 12 dB VNR
    assert!((lat.vnr_db(sigma_sq_hi).unwrap().unwrap() - 12.0).abs() < 1e-10);
    let mut ch_hi = RealAwgn::new(Seed::new(0xA11C_E001).stream(0), sigma_sq_hi.sqrt()).unwrap();
    let zeros = [0.0_f64; 64];
    let mut out_x = [0.0_f64; 64];
    let mut out_b = [0_i64; 64];
    for frame in 0..4 {
        let rx = ch_hi.apply(&zeros).unwrap();
        let rep = dec
            .decode_integers_into(&rx, sigma_sq_hi, &mut ws, &mut out_x, &mut out_b)
            .unwrap();
        assert!(rep.converged, "Poltyrev frame {frame} failed at 12 dB VNR");
        assert_eq!(out_b, [0_i64; 64]);
        for &v in &out_x {
            assert!(v.abs() < 0.05);
        }
    }

    // Severe noise (-6 dB VNR) returns Ok(DecodeReport { converged: false, .. }) without panic/Err.
    let sigma_sq_lo = sig_poltyrev / 10.0_f64.powf(-0.6);
    let mut ch_lo = RealAwgn::new(Seed::new(0xBAD_0006).stream(0), sigma_sq_lo.sqrt()).unwrap();
    let rx_lo = ch_lo.apply(&zeros).unwrap();
    let dec_lo = lat.decoder(Schedule::Layered, 8).unwrap();
    let rep_lo: DecodeReport = dec_lo
        .decode_into(&rx_lo, sigma_sq_lo, &mut ws, &mut out_x)
        .unwrap();
    assert!(!rep_lo.converged);
    assert_eq!(rep_lo.iterations, 8);

    // 2. Shaped lower-triangular modem with PinnedZero tail over wchannel RealAwgn.
    let tri = TriangularLdlc::seeded(64, 5, &WeightProfile::OneAndInvSqrtD, 0x5441_494C).unwrap();
    let modem = LdlcModem::with_pinned_tail(tri, 4, 4).unwrap();
    let m_dec = modem.decoder(Schedule::Layered, 35).unwrap();
    let mut m_ws = m_dec.workspace().unwrap();
    let mut scratch = modem.scratch();
    let mut stream = DitherStream::new(0x5A17_0004, 0).unwrap();
    let mut dither = [0.0_f64; 64];
    let mut tx = [0.0_f64; 64];
    let mut dec_syms = [0_i64; 64];
    let mut msg = [0_i64; 64];
    for (i, slot) in msg[..60].iter_mut().enumerate() {
        *slot = i64::try_from((i * 7 + 2) % 4).unwrap();
    }

    let sigma_sq_shaped = 0.008_f64;
    let mut ch_shaped =
        RealAwgn::new(Seed::new(0x5441_494D).stream(0), sigma_sq_shaped.sqrt()).unwrap();
    modem
        .dither_into(&mut stream, &mut dither, &mut scratch)
        .unwrap();
    modem
        .encode_dithered_into(&msg, &dither, &mut tx, &mut scratch)
        .unwrap();
    let rx_shaped = ch_shaped.apply(&tx).unwrap();
    let rep_shaped = modem
        .decode_dithered_into(
            &m_dec,
            &rx_shaped,
            &dither,
            sigma_sq_shaped,
            true,
            &mut m_ws,
            &mut dec_syms,
            &mut scratch,
        )
        .unwrap();
    assert!(rep_shaped.converged);
    assert_eq!(dec_syms, msg);
}

#[test]
fn ldlc_lattice_constructors_and_validation_paths() {
    // WeightProfile coverage.
    assert_eq!(
        WeightProfile::OneAndInvSqrtD.resolve(0).unwrap_err(),
        ConfigError::Degenerate
    );
    assert_eq!(
        WeightProfile::OneAndInvSqrtD.resolve(1).unwrap().as_ref(),
        &[1.0]
    );
    assert_eq!(
        WeightProfile::PowerLaw { exponent: -0.1 }
            .resolve(3)
            .unwrap_err(),
        ConfigError::InvalidWeight
    );
    assert_eq!(
        WeightProfile::Custom(Box::new([1.0]))
            .resolve(2)
            .unwrap_err(),
        ConfigError::InvalidDegree { degree: 1, max: 2 }
    );
    assert_eq!(
        WeightProfile::Custom(Box::new([1.0, 0.0]))
            .resolve(2)
            .unwrap_err(),
        ConfigError::InvalidWeight
    );
    let custom_ok = WeightProfile::Custom(Box::new([1.0, 0.5]))
        .resolve(2)
        .unwrap();
    assert_eq!(custom_ok.as_ref(), &[1.0, 0.5]);

    // LdlcLattice::from_csr unsorted input auto-sorting & validation errors.
    let unsorted =
        LdlcLattice::from_csr(2, &[0, 2, 4], &[1, 0, 1, 0], &[0.5, 1.0, 1.0, -0.5], None).unwrap();
    assert_eq!(unsorted.graph().check_neighbors(0).unwrap(), &[0, 1]);
    assert_eq!(unsorted.edge_weights(), &[1.0, 0.5, -0.5, 1.0]);

    assert_eq!(
        LdlcLattice::from_csr(0, &[0], &[], &[], None).unwrap_err(),
        ConfigError::Degenerate
    );
    assert_eq!(
        LdlcLattice::from_csr(2, &[0, 1], &[0], &[1.0], None).unwrap_err(),
        ConfigError::DimensionMismatch {
            expected: 3,
            got: 2
        }
    );
    assert_eq!(
        LdlcLattice::from_csr(2, &[0, 1, 2], &[0, 1], &[1.0], None).unwrap_err(),
        ConfigError::DimensionMismatch {
            expected: 2,
            got: 1
        }
    );
    assert!(matches!(
        LdlcLattice::from_csr(2, &[0, 2, 1], &[0, 1], &[1.0, 1.0], None).unwrap_err(),
        ConfigError::Graph(_)
    ));
    assert_eq!(
        LdlcLattice::from_csr(2, &[0, 0, 1], &[1], &[1.0], None).unwrap_err(),
        ConfigError::Graph(fgraph::GraphError::EmptySupport)
    );
    assert!(matches!(
        LdlcLattice::from_csr(2, &[0, 1, 2], &[0, 2], &[1.0, 1.0], None).unwrap_err(),
        ConfigError::Graph(_)
    ));
    assert_eq!(
        LdlcLattice::from_csr(2, &[0, 2, 3], &[0, 0, 1], &[1.0, 0.5, 1.0], None).unwrap_err(),
        ConfigError::Graph(fgraph::GraphError::DuplicateVariable { var: 0 })
    );
    assert_eq!(
        LdlcLattice::from_csr(2, &[0, 1, 2], &[0, 1], &[1.0, 0.0], None).unwrap_err(),
        ConfigError::InvalidWeight
    );
    assert_eq!(
        LdlcLattice::from_csr(2, &[0, 1, 2], &[0, 1], &[1.0, 1.0], Some(f64::NAN)).unwrap_err(),
        ConfigError::InvalidWeight
    );
    assert_eq!(
        LdlcLattice::from_csr(2, &[0, 2, 4], &[0, 1, 0, 1], &[1.0, 1.0, 1.0, 1.0], None)
            .unwrap_err(),
        ConfigError::SingularParityCheck
    );
}

#[test]
fn ldlc_large_dim_and_latin_square_error_paths() {
    // Above LU_DET_MAX_DIM without supplied determinant.
    let big_n = LU_DET_MAX_DIM + 1;
    let big_ptr: Vec<usize> = (0..=big_n).collect();
    let big_cols: Vec<u32> = (0..big_n as u32).collect();
    let big_w = vec![1.0_f64; big_n];
    let big_lat = LdlcLattice::from_csr(big_n, &big_ptr, &big_cols, &big_w, None).unwrap();
    assert!(big_lat.log2_abs_det().is_none());
    assert!(big_lat.log2_covolume().is_none());
    assert!(big_lat.poltyrev_sigma_sq().is_none());
    assert_eq!(big_lat.vnr(0.1).unwrap(), None);
    assert_eq!(big_lat.vnr_db(0.1).unwrap(), None);
    assert_eq!(
        big_lat.with_unit_covolume().unwrap_err(),
        ConfigError::ParameterTooLarge {
            value: big_n,
            max: LU_DET_MAX_DIM
        }
    );
    assert_eq!(
        LdlcLattice::latin_square(0, 1, &WeightProfile::OneAndInvSqrtD, 1, false).unwrap_err(),
        ConfigError::Degenerate
    );
    assert_eq!(
        LdlcLattice::latin_square(4, 5, &WeightProfile::OneAndInvSqrtD, 1, false).unwrap_err(),
        ConfigError::InvalidDegree { degree: 5, max: 4 }
    );
}

#[test]
fn ldlc_decoder_triangular_and_modem_validation_paths() {
    let unsorted =
        LdlcLattice::from_csr(2, &[0, 2, 4], &[0, 1, 0, 1], &[1.0, 0.5, -0.5, 1.0], None).unwrap();
    assert!(matches!(
        unsorted.vnr(0.0).unwrap_err(),
        CodecError::InvalidVariance { .. }
    ));
    let mut out_hx = [9.0_f64; 2];
    assert_eq!(
        unsorted.eval_checks_into(&[1.0], &mut out_hx),
        Err(CodecError::LengthMismatch {
            expected: 2,
            got: 1
        })
    );
    assert_eq!(
        unsorted.eval_checks_into(&[1.0, 2.0], &mut out_hx[..1]),
        Err(CodecError::LengthMismatch {
            expected: 2,
            got: 1
        })
    );
    assert!(matches!(
        unsorted.eval_checks_into(&[f64::NAN, 1.0], &mut out_hx),
        Err(CodecError::BeliefPropagation(_))
    ));
    assert_eq!(out_hx, [9.0, 9.0]);

    let mut out_b = [77_i64; 2];
    assert!(matches!(
        unsorted.round_integers_into(&[1e30, 0.0], &mut out_b),
        Err(CodecError::BeliefPropagation(_))
    ));
    assert_eq!(out_b, [77, 77]);
    assert!(matches!(
        unsorted.round_integers_into(&[f64::INFINITY, 0.0], &mut out_b),
        Err(CodecError::BeliefPropagation(_))
    ));
    assert_eq!(out_b, [77, 77]);

    assert!(matches!(
        unsorted
            .decoder(Schedule::LayeredWindow { span: 0 }, 5)
            .unwrap_err(),
        ConfigError::BeliefPropagationConfig(_)
    ));
    let mut dec = unsorted
        .decoder_with_config(Schedule::Flooding, 5, MixtureConfig::default())
        .unwrap();
    assert_eq!(dec.lattice().dim(), 2);
    assert_eq!(dec.schedule(), Schedule::Flooding);
    assert_eq!(dec.max_iterations(), 5);
    dec.set_max_iterations(4);
    dec.set_early_termination(false);
    dec.set_syndrome_cadence(NonZeroU32::new(2).unwrap());
    assert!(matches!(
        dec.set_schedule(Schedule::LayeredWindow { span: 0 }),
        Err(ConfigError::BeliefPropagationConfig(_))
    ));
    dec.set_schedule(Schedule::Layered).unwrap();
    let mut ws = dec.workspace().unwrap();
    assert!(ws.posterior(0).is_none());
    let _ = dec
        .decode_into(&[1.0, 0.0], 0.02, &mut ws, &mut out_hx)
        .unwrap();
    assert!(ws.posterior(0).is_some());
    assert_eq!(
        dec.decode_integers_into(&[1.0, 0.0], 0.02, &mut ws, &mut out_hx, &mut out_b[..1]),
        Err(CodecError::LengthMismatch {
            expected: 2,
            got: 1
        })
    );
    assert!(matches!(
        dec.decode_into(&[1.0, 0.0], -1.0, &mut ws, &mut out_hx),
        Err(CodecError::InvalidVariance { .. })
    ));
    ws.reset();
    assert!(ws.posterior(0).is_none());
}

#[test]
fn ldlc_triangular_and_modem_validation_paths() {
    // TriangularLdlc validation.
    assert_eq!(
        TriangularLdlc::from_lower_csr(2, &[0, 2, 3], &[0, 1, 1], &[1.0, 0.5, 1.0]).unwrap_err(),
        ConfigError::NotLowerTriangular
    );
    assert_eq!(
        TriangularLdlc::from_lower_csr(2, &[0, 1, 3], &[0, 0, 1], &[2.0, 0.5, 1.0]).unwrap_err(),
        ConfigError::InvalidWeight
    );
    assert_eq!(
        TriangularLdlc::seeded(0, 1, &WeightProfile::OneAndInvSqrtD, 1).unwrap_err(),
        ConfigError::Degenerate
    );
    assert_eq!(
        TriangularLdlc::seeded(3, 4, &WeightProfile::OneAndInvSqrtD, 1).unwrap_err(),
        ConfigError::InvalidDegree { degree: 4, max: 3 }
    );
    assert_eq!(
        TriangularLdlc::seeded(3, 2, &WeightProfile::Custom(Box::new([2.0, 0.5])), 1).unwrap_err(),
        ConfigError::InvalidWeight
    );
    let tri2 = TriangularLdlc::seeded(2, 2, &WeightProfile::OneAndInvSqrtD, 99).unwrap();
    let mut x2 = [5.0_f64; 2];
    assert_eq!(
        tri2.encode_lattice_into(&[1], &mut x2),
        Err(CodecError::LengthMismatch {
            expected: 2,
            got: 1
        })
    );
    assert_eq!(
        tri2.encode_lattice_into(&[1, 2], &mut x2[..1]),
        Err(CodecError::LengthMismatch {
            expected: 2,
            got: 1
        })
    );

    // LdlcModem validation, ShapedZero, and heterogeneous specs.
    assert_eq!(
        LdlcModem::uniform(tri2.clone(), 1).unwrap_err(),
        ConfigError::UnsupportedModulus { modulus: 1 }
    );
    assert_eq!(
        LdlcModem::with_specs(tri2.clone(), vec![CoordinateSpec::Modulo(4)]).unwrap_err(),
        ConfigError::DimensionMismatch {
            expected: 2,
            got: 1
        }
    );
    assert_eq!(
        LdlcModem::with_pinned_tail(tri2.clone(), 4, 3).unwrap_err(),
        ConfigError::ParameterTooLarge { value: 3, max: 2 }
    );
    assert_eq!(
        LdlcModem::with_pinned_tail(tri2.clone(), 1, 1).unwrap_err(),
        ConfigError::UnsupportedModulus { modulus: 1 }
    );
}

#[test]
fn ldlc_modem_hetero_runtime_validation_and_roundtrip() {
    let tri2 = TriangularLdlc::seeded(2, 2, &WeightProfile::OneAndInvSqrtD, 99).unwrap();
    let hetero = LdlcModem::with_specs(
        tri2,
        vec![CoordinateSpec::Modulo(4), CoordinateSpec::ShapedZero],
    )
    .unwrap();
    assert_eq!(hetero.specs().len(), 2);
    assert_eq!(hetero.mmse_parameters(0.1).unwrap(), None);
    let mut h_scratch = hetero.scratch();
    let mut wrong_scratch = LdlcScratch::new(1);
    let mut tx2 = [8.0_f64; 2];
    let mut dith2 = [0.0_f64; 2];
    let mut stream = DitherStream::new(0x1234, 0).unwrap();
    assert_eq!(
        hetero.dither_into(&mut stream, &mut dith2[..1], &mut h_scratch),
        Err(CodecError::LengthMismatch {
            expected: 2,
            got: 1
        })
    );
    assert_eq!(
        hetero.dither_into(&mut stream, &mut dith2, &mut wrong_scratch),
        Err(CodecError::LengthMismatch {
            expected: 2,
            got: 1
        })
    );
    assert_eq!(
        hetero.encode_dithered_into(&[0, 1], &dith2, &mut tx2, &mut h_scratch),
        Err(CodecError::ResidueOutOfRange {
            found: 1,
            modulus: 1
        })
    );
    assert_eq!(tx2, [8.0, 8.0]);
    assert!(matches!(
        hetero.encode_dithered_into(&[0, 0], &[0.0, f64::NAN], &mut tx2, &mut h_scratch),
        Err(CodecError::BeliefPropagation(_))
    ));
    let h_dec = hetero.decoder(Schedule::Flooding, 5).unwrap();
    let mut h_ws = h_dec.workspace().unwrap();
    let mut sym2 = [0_i64; 2];
    hetero
        .encode_into(&[2, 0], &mut tx2, &mut h_scratch)
        .unwrap();
    hetero
        .decode_into(
            &h_dec,
            &tx2,
            0.01,
            true,
            &mut h_ws,
            &mut sym2,
            &mut h_scratch,
        )
        .unwrap();
    assert_eq!(sym2, [2, 0]);
    assert!(matches!(
        hetero.decode_dithered_into(
            &h_dec,
            &tx2,
            &dith2,
            0.0,
            false,
            &mut h_ws,
            &mut sym2,
            &mut h_scratch,
        ),
        Err(CodecError::InvalidVariance { .. })
    ));
    assert!(matches!(
        hetero.decode_dithered_into(
            &h_dec,
            &[f64::NAN, 0.0],
            &dith2,
            0.1,
            false,
            &mut h_ws,
            &mut sym2,
            &mut h_scratch,
        ),
        Err(CodecError::BeliefPropagation(_))
    ));
    assert_eq!(CheckEnvelope::Localized, CheckEnvelope::Localized);
    assert!((Gaussian::new(1.0, 0.0, 1.0).unwrap().variance() - 1.0).abs() < 1e-12);
}

#[test]
fn ldlc_remaining_guards_and_config_coverage() {
    assert_eq!(
        WeightProfile::PowerLaw { exponent: 5_000.0 }
            .resolve(3)
            .unwrap_err(),
        ConfigError::InvalidWeight
    );
    assert!(matches!(
        LdlcLattice::from_csr(2, &[0, 1, 1], &[0, 1], &[1.0, 1.0], None).unwrap_err(),
        ConfigError::Graph(_)
    ));

    let tri2 = TriangularLdlc::seeded(2, 2, &WeightProfile::OneAndInvSqrtD, 77).unwrap();
    let mut b2 = [0_i64; 2];
    assert_eq!(
        tri2.as_lattice().round_integers_into(&[0.0], &mut b2),
        Err(CodecError::LengthMismatch {
            expected: 2,
            got: 1
        })
    );
    assert_eq!(
        tri2.as_lattice()
            .round_integers_into(&[0.0, 0.0], &mut b2[..1]),
        Err(CodecError::LengthMismatch {
            expected: 2,
            got: 1
        })
    );
    assert!(matches!(
        tri2.as_lattice()
            .round_integers_into(&[0.0, f64::NAN], &mut b2),
        Err(CodecError::BeliefPropagation(_))
    ));
    let t_dec = tri2
        .decoder_with_config(Schedule::Flooding, 4, MixtureConfig::default())
        .unwrap();
    assert_eq!(t_dec.lattice().dim(), 2);

    assert_eq!(
        LdlcModem::with_specs(
            tri2.clone(),
            vec![CoordinateSpec::Modulo(1), CoordinateSpec::ShapedZero]
        )
        .unwrap_err(),
        ConfigError::UnsupportedModulus { modulus: 1 }
    );
    let m2 = LdlcModem::uniform(tri2, 4).unwrap();
    assert_eq!(m2.lattice().dim(), 2);
    assert!(matches!(
        m2.mmse_parameters(0.0),
        Err(CodecError::InvalidVariance { .. })
    ));
    let mut s2 = m2.scratch();
    let mut s1 = LdlcScratch::new(1);
    let mut tx2 = [0.0_f64; 2];
    let mut out2 = [0_i64; 2];
    let d2 = [0.0_f64; 2];
    assert!(matches!(
        m2.encode_dithered_into(&[0], &d2, &mut tx2, &mut s2),
        Err(CodecError::LengthMismatch { .. })
    ));
    assert!(matches!(
        m2.encode_dithered_into(&[0, 0], &[0.0], &mut tx2, &mut s2),
        Err(CodecError::LengthMismatch { .. })
    ));
    assert!(matches!(
        m2.encode_dithered_into(&[0, 0], &d2, &mut tx2[..1], &mut s2),
        Err(CodecError::LengthMismatch { .. })
    ));
    assert!(matches!(
        m2.encode_dithered_into(&[0, 0], &d2, &mut tx2, &mut s1),
        Err(CodecError::LengthMismatch { .. })
    ));
    assert!(matches!(
        m2.extract_symbols_into(&[0.0], &mut out2),
        Err(CodecError::LengthMismatch { .. })
    ));
    assert!(matches!(
        m2.extract_symbols_into(&[0.0, 0.0], &mut out2[..1]),
        Err(CodecError::LengthMismatch { .. })
    ));
}

#[test]
fn ldlc_decode_dithered_dimension_mismatch_guards() {
    let tri2 = TriangularLdlc::seeded(2, 2, &WeightProfile::OneAndInvSqrtD, 77).unwrap();
    let m2 = LdlcModem::uniform(tri2, 4).unwrap();
    let m2_dec = m2
        .decoder_with_config(Schedule::Flooding, 4, MixtureConfig::default())
        .unwrap();
    let mut m2_ws = m2_dec.workspace().unwrap();
    let mut s2 = m2.scratch();
    let mut s1 = LdlcScratch::new(1);
    let tx2 = [0.0_f64; 2];
    let d2 = [0.0_f64; 2];
    let mut out2 = [0_i64; 2];
    let tri3 = TriangularLdlc::seeded(3, 2, &WeightProfile::OneAndInvSqrtD, 88).unwrap();
    let dec3 = tri3.decoder(Schedule::Flooding, 2).unwrap();
    assert!(matches!(
        m2.decode_dithered_into(&dec3, &tx2, &d2, 0.1, false, &mut m2_ws, &mut out2, &mut s2),
        Err(CodecError::LengthMismatch { .. })
    ));
    assert!(matches!(
        m2.decode_dithered_into(
            &m2_dec,
            &[0.0],
            &d2,
            0.1,
            false,
            &mut m2_ws,
            &mut out2,
            &mut s2
        ),
        Err(CodecError::LengthMismatch { .. })
    ));
    assert!(matches!(
        m2.decode_dithered_into(
            &m2_dec,
            &tx2,
            &[0.0],
            0.1,
            false,
            &mut m2_ws,
            &mut out2,
            &mut s2
        ),
        Err(CodecError::LengthMismatch { .. })
    ));
    assert!(matches!(
        m2.decode_dithered_into(
            &m2_dec,
            &tx2,
            &d2,
            0.1,
            false,
            &mut m2_ws,
            &mut out2[..1],
            &mut s2
        ),
        Err(CodecError::LengthMismatch { .. })
    ));
    assert!(matches!(
        m2.decode_dithered_into(
            &m2_dec, &tx2, &d2, 0.1, false, &mut m2_ws, &mut out2, &mut s1
        ),
        Err(CodecError::LengthMismatch { .. })
    ));
}

#[test]
fn round_integers_covers_all_staging_buckets_and_fallback() {
    for dim in [100usize, 300, 1025] {
        let row_ptr: Vec<usize> = (0..=dim).collect();
        let col_idx: Vec<u32> = (0..dim).map(|i| u32::try_from(i).unwrap()).collect();
        let weights = vec![1.0_f64; dim];
        let lat = LdlcLattice::from_csr(dim, &row_ptr, &col_idx, &weights, Some(0.0)).unwrap();
        let x: Vec<f64> = (0..dim)
            .map(|i| f64::from(u32::try_from(i % 7).unwrap()) - 3.1)
            .collect();
        let mut out = vec![0_i64; dim];
        lat.round_integers_into(&x, &mut out).unwrap();
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v, i64::try_from(i % 7).unwrap() - 3);
        }
        // Transactionality: error on last coordinate leaves `out` untouched.
        let mut bad_x = x.clone();
        bad_x[dim - 1] = 1e30;
        let sentinel = vec![42_i64; dim];
        out.copy_from_slice(&sentinel);
        assert!(matches!(
            lat.round_integers_into(&bad_x, &mut out),
            Err(CodecError::BeliefPropagation(_))
        ));
        assert_eq!(out, sentinel);
    }
}
