//! AWGN channel word-error-rate ordering and continuous-dither shaping gain
//! checks driven by [`wchannel`].

use core::f64::consts::LN_10;

use lattica_engine::{Quantizer, Scratch, Zn};
use latticode::{
    BinaryCode, ConstellationC, DitherStream, LatticeA, LatticeB, LatticeD, ModemScratch,
    VoronoiCodec,
};
use wchannel::observation::RealAwgn;
use wchannel::rng::Seed;

use crate::oracles::CostRng;

#[test]
fn volume_normalized_awgn_wer_16d_hierarchy() {
    let e8 = LatticeA::new(
        BinaryCode::extended_hamming(3)
            .unwrap()
            .with_strategy_exhaustive()
            .unwrap(),
    )
    .unwrap();
    let z16 = Zn::new(16).unwrap();
    let bw16 = LatticeB::new(BinaryCode::reed_muller(1, 4).unwrap()).unwrap();
    let rm14 = BinaryCode::reed_muller(1, 4).unwrap();
    let rm34 = BinaryCode::reed_muller(3, 4).unwrap();
    let bw16_c = ConstellationC::new(vec![rm14.clone(), rm34.clone()]).unwrap();
    let bw16_d = LatticeD::new(vec![rm14, rm34]).unwrap();

    // Scale noise standard deviation by V^(1/n) so each lattice is tested at
    // identical volume-normalized SNR (VNR).
    let sigma_0 = 0.185_f64;
    let zeros_16 = [0.0_f64; 16];
    let mut std_noise_16 = RealAwgn::new(Seed::new(0xA46A_0016).stream(0), sigma_0).unwrap();
    let mut noise = [0.0_f64; 16];
    let mut scaled_rx = [0.0_f64; 16];

    let e8_scale = f64::from(16u32).powf(1.0 / 8.0);
    let bw16_scale = f64::from(4096u32).powf(1.0 / 16.0);

    let mut s16 = Scratch::new(16);
    let mut s8 = Scratch::new(8);
    let mut out16 = [0i64; 16];
    let mut out8_a = [0i64; 8];
    let mut out8_b = [0i64; 8];

    let trials_16 = 2_000usize;
    let mut err_z16 = 0usize;
    let mut err_e8_sq = 0usize;
    let mut err_bw16 = 0usize;
    for _ in 0..trials_16 {
        std_noise_16.apply_into(&zeros_16, &mut noise).unwrap();

        z16.nearest(&noise, &mut out16, &mut s16).unwrap();
        if out16 != [0i64; 16] {
            err_z16 += 1;
        }

        for (dst, &n_i) in scaled_rx.iter_mut().zip(&noise) {
            *dst = n_i * e8_scale;
        }
        e8.nearest(&scaled_rx[..8], &mut out8_a, &mut s8).unwrap();
        e8.nearest(&scaled_rx[8..], &mut out8_b, &mut s8).unwrap();
        if out8_a != [0i64; 8] || out8_b != [0i64; 8] {
            err_e8_sq += 1;
        }

        for (dst, &n_i) in scaled_rx.iter_mut().zip(&noise) {
            *dst = n_i * bw16_scale;
        }
        bw16.nearest(&scaled_rx, &mut out16, &mut s16).unwrap();
        if out16 != [0i64; 16] {
            err_bw16 += 1;
        }
    }

    assert!(err_e8_sq > 0 && err_z16 > 0);
    assert!(
        err_bw16 < err_e8_sq && err_e8_sq < err_z16,
        "16D WER hierarchy failed: bw16={err_bw16}, e8^2={err_e8_sq}, z16={err_z16}"
    );

    // High-VNR sanity check for Construction C and Construction D MSD over BW_16.
    let mut msd_noise = RealAwgn::new(Seed::new(0xA46A_C1D0).stream(0), 0.12 * bw16_scale).unwrap();
    let mut err_c = 0usize;
    let mut err_d = 0usize;
    for _ in 0..200 {
        msd_noise.apply_into(&zeros_16, &mut scaled_rx).unwrap();
        bw16_c.nearest(&scaled_rx, &mut out16, &mut s16).unwrap();
        if out16 != [0i64; 16] {
            err_c += 1;
        }
        bw16_d.nearest(&scaled_rx, &mut out16, &mut s16).unwrap();
        if out16 != [0i64; 16] {
            err_d += 1;
        }
    }
    assert!(
        err_c <= 2 && err_d <= 2,
        "BW_16 MSD high-SNR WER unexpectedly high: c={err_c}, d={err_d}"
    );
}

#[test]
fn volume_normalized_awgn_wer_24d_hierarchy() {
    let e8 = LatticeA::new(
        BinaryCode::extended_hamming(3)
            .unwrap()
            .with_strategy_exhaustive()
            .unwrap(),
    )
    .unwrap();
    let h24 = LatticeB::new(BinaryCode::extended_golay24().unwrap()).unwrap();
    let e8_scale = f64::from(16u32).powf(1.0 / 8.0);
    let h24_scale = f64::from(8192u32).powf(1.0 / 24.0);
    let z24 = Zn::new(24).unwrap();
    let mut std_noise_24 = RealAwgn::new(Seed::new(0xA46A_0024).stream(0), 0.185).unwrap();
    let zeros_24 = [0.0_f64; 24];
    let mut noise_24 = [0.0_f64; 24];
    let mut scaled_24 = [0.0_f64; 24];
    let mut s8 = Scratch::new(8);
    let mut s24 = Scratch::new(24);
    let mut out24 = [0i64; 24];
    let mut out8_a = [0i64; 8];
    let mut out8_b = [0i64; 8];
    let mut out8_c = [0i64; 8];

    let trials_24 = 400usize;
    let mut err_z24 = 0usize;
    let mut err_e8_cube = 0usize;
    let mut err_golay24 = 0usize;
    for _ in 0..trials_24 {
        std_noise_24.apply_into(&zeros_24, &mut noise_24).unwrap();

        z24.nearest(&noise_24, &mut out24, &mut s24).unwrap();
        if out24 != [0i64; 24] {
            err_z24 += 1;
        }

        for (dst, &n_i) in scaled_24.iter_mut().zip(&noise_24) {
            *dst = n_i * e8_scale;
        }
        e8.nearest(&scaled_24[..8], &mut out8_a, &mut s8).unwrap();
        e8.nearest(&scaled_24[8..16], &mut out8_b, &mut s8).unwrap();
        e8.nearest(&scaled_24[16..], &mut out8_c, &mut s8).unwrap();
        if out8_a != [0i64; 8] || out8_b != [0i64; 8] || out8_c != [0i64; 8] {
            err_e8_cube += 1;
        }

        for (dst, &n_i) in scaled_24.iter_mut().zip(&noise_24) {
            *dst = n_i * h24_scale;
        }
        h24.nearest(&scaled_24, &mut out24, &mut s24).unwrap();
        if out24 != [0i64; 24] {
            err_golay24 += 1;
        }
    }

    assert!(err_e8_cube > 0 && err_z24 > 0);
    assert!(
        err_golay24 < err_e8_cube && err_e8_cube < err_z24,
        "24D WER hierarchy failed: h24={err_golay24}, e8^3={err_e8_cube}, z24={err_z24}"
    );
}

#[test]
fn lattice_b_bw16_modem_reproduces_published_shaping_gain() {
    const DIM: usize = 16;
    const M: i64 = 4;

    let bw16 = LatticeB::new(BinaryCode::reed_muller(1, 4).unwrap()).unwrap();
    let modem = VoronoiCodec::from_lattice_b(bw16, M).unwrap();
    let codebook = modem.codebook();
    let mut dithers = DitherStream::new(0xB416_54A9, 0).unwrap();
    let mut scratch = ModemScratch::new(DIM);
    let mut rng = CostRng::new(0x16B4_54A9);
    let mut dither = [0.0_f64; DIM];
    let mut tx = [0.0_f64; DIM];

    let samples = 4_000usize;
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for _ in 0..samples {
        let lo = u128::from(rng.next_u64());
        let message = lo % codebook;
        modem
            .dither_into(&mut dithers, &mut dither, &mut scratch)
            .unwrap();
        modem
            .encode_into(message, &dither, &mut tx, &mut scratch)
            .unwrap();

        let energy: f64 = tx.iter().map(|v| v * v).sum();
        sum += energy;
        sum_sq += energy * energy;
    }

    let count = f64::from(u32::try_from(samples).unwrap());
    let dim_f = f64::from(u32::try_from(DIM).unwrap());
    let mean_energy = sum / count;
    let power = mean_energy / dim_f;
    let variance = (sum_sq / count - mean_energy * mean_energy).max(0.0);
    let se = (variance / count).sqrt() / dim_f;

    // `Λ_B(RM(1,4))` has unscaled covolume `2^12`, so `covol(M·Λ_B)^(2/16) = M^2 · 2^(3/2)`.
    let cube_power = f64::from(4u32 * 4u32) * 2.0_f64.powf(1.5) / 12.0;
    let gain_db = 10.0 * (cube_power / power).log10();
    let gain_se_db = (10.0 / LN_10) * se / power;

    assert!(
        (gain_db - 0.8641).abs() < 5.0 * gain_se_db,
        "BW_16 shaping gain {gain_db:.4} dB is outside 5*SE ({:.4} dB) of 0.8641 dB",
        5.0 * gain_se_db
    );
}
