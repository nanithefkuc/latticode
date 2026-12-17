//! Release gate: the nested `E_8` lattice code through the public modem.
//!
//! End-to-end validation of [`VoronoiCodec::e8`] against the published
//! `0.6539 dB` `E_8` Voronoi shaping gain, noiseless message recovery, and
//! high-SNR AWGN decoding.
//!
//! Run with `cargo run --release --example e8_modem`.

#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use latticode::{DitherStream, ModemScratch, VoronoiCodec};

/// Shaping scale: a power of two keeps `Scaled` division and binary64 exact.
const M: i64 = 4;
const DIM: usize = 8;

/// xorshift64 with polar Box–Muller for test message and noise draws.
struct Rng {
    state: u64,
    spare: Option<f64>,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed | 1,
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }

    fn unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next_u64() % bound
    }

    fn normal(&mut self) -> f64 {
        if let Some(value) = self.spare.take() {
            return value;
        }
        loop {
            let u = 2.0 * self.unit() - 1.0;
            let v = 2.0 * self.unit() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let factor = (-2.0 * s.ln() / s).sqrt();
                self.spare = Some(v * factor);
                return u * factor;
            }
        }
    }
}

fn main() {
    let modem = VoronoiCodec::e8(M).expect("E_8 modem configuration is valid");
    let codebook = u64::try_from(modem.codebook()).expect("M^8 fits u64");
    let mut scratch = ModemScratch::new(DIM);
    let mut dither = [0.0f64; DIM];
    let mut transmitted = [0.0f64; DIM];

    println!("Nested E_8 lattice code over AWGN, through the latticode modem");
    println!("  coding lattice   E_8");
    println!("  shaping lattice  {M} * E_8");
    println!(
        "  codebook size    {codebook}  ({:.2} bits/dimension)",
        modem.rate()
    );
    println!();

    // ---------------------------------------------------------------- shaping
    let samples = 400_000usize;
    let mut rng = Rng::new(0x5EED_E805_EEDE_8001);
    let mut dithers = DitherStream::new(0xD17E_E805_0000_0001, 0).expect("nonzero seed");
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;

    for _ in 0..samples {
        let message = rng.below(codebook);
        modem
            .dither_into(&mut dithers, &mut dither, &mut scratch)
            .unwrap();
        modem
            .encode_into(u128::from(message), &dither, &mut transmitted, &mut scratch)
            .unwrap();

        let energy: f64 = transmitted.iter().map(|v| v * v).sum();
        sum += energy;
        sum_sq += energy * energy;
    }

    let count = samples as f64;
    let mean_energy = sum / count;
    let power = mean_energy / DIM as f64;
    let variance = (sum_sq / count - mean_energy * mean_energy).max(0.0);
    let standard_error = (variance / count).sqrt() / DIM as f64;

    let cube_power = (M * M) as f64 / 12.0;
    let gain_db = 10.0 * (cube_power / power).log10();
    let gain_error_db = 10.0 / core::f64::consts::LN_10 * standard_error / power;
    let ultimate_db = 10.0 * (2.0 * core::f64::consts::PI * core::f64::consts::E / 12.0).log10();

    println!("Shaping ({samples} samples)");
    println!("  average power / dimension   {power:.6}  +/- {standard_error:.6}");
    println!("  cube of the same volume     {cube_power:.6}");
    println!("  shaping gain                {gain_db:.4} dB  +/- {gain_error_db:.4} dB");
    println!("  published for E_8           0.6539 dB");
    println!("  ultimate (sphere)           {ultimate_db:.4} dB");
    println!();

    // -------------------------------------------------------------- noiseless
    let mut decoded = [0i64; DIM];
    let mut noiseless_errors = 0usize;
    let noiseless_trials = 10_000usize;
    for _ in 0..noiseless_trials {
        let message = u128::from(rng.below(codebook));
        modem
            .dither_into(&mut dithers, &mut dither, &mut scratch)
            .unwrap();
        modem
            .encode_into(message, &dither, &mut transmitted, &mut scratch)
            .unwrap();
        let recovered = modem
            .decode_into(
                f64::INFINITY,
                &transmitted,
                &dither,
                &mut decoded,
                &mut scratch,
            )
            .unwrap();
        if recovered != message {
            noiseless_errors += 1;
        }
    }
    assert_eq!(
        noiseless_errors, 0,
        "noiseless E_8 round trip produced {noiseless_errors} errors"
    );

    // ---------------------------------------------------------------- channel
    println!("Decoding (MMSE-scaled)");
    println!(
        "  {:>8}  {:>10}  {:>12}",
        "sigma", "SNR (dB)", "word errors"
    );
    let trials = 20_000usize;
    let mut received = [0.0f64; DIM];
    let sigmas = [0.40f64, 0.30, 0.25, 0.20, 0.15];
    let mut error_counts = Vec::with_capacity(sigmas.len());
    for &sigma in &sigmas {
        let snr = power / (sigma * sigma);
        let mut errors = 0usize;
        for _ in 0..trials {
            let message = u128::from(rng.below(codebook));
            modem
                .dither_into(&mut dithers, &mut dither, &mut scratch)
                .unwrap();
            modem
                .encode_into(message, &dither, &mut transmitted, &mut scratch)
                .unwrap();

            for i in 0..DIM {
                received[i] = transmitted[i] + sigma * rng.normal();
            }
            let recovered = modem
                .decode_into(snr, &received, &dither, &mut decoded, &mut scratch)
                .unwrap();
            if recovered != message {
                errors += 1;
            }
        }

        let snr_db = 10.0 * snr.log10();
        println!("  {sigma:>8.2}  {snr_db:>10.2}  {errors:>7} / {trials}");
        error_counts.push(errors);
    }
    println!();

    // ------------------------------------------------------------------- gate
    assert!(
        error_counts.windows(2).all(|pair| pair[0] >= pair[1]),
        "WER did not decrease with SNR: {error_counts:?}"
    );
    // At sigma = 0.15 on E_8 (240 nearest neighbors at d_min = sqrt(2)), the
    // Gaussian union bound predicts ~5.8 word errors over 20,000 trials.
    assert!(
        *error_counts.last().unwrap() <= 20,
        "unexpectedly high WER at sigma=0.15: {} / {trials}",
        error_counts.last().unwrap()
    );
    assert!(
        (gain_db - 0.6539).abs() < 5.0 * gain_error_db,
        "shaping gain {gain_db:.4} dB is outside 5*SE ({:.4} dB) of the published 0.6539 dB",
        5.0 * gain_error_db
    );
    println!("PASS: the modem reproduces the published E_8 shaping gain and decodes cleanly.");
}
