//! Release gate: Construction A end to end, shaped three ways.
//!
//! A binary code becomes a Construction A fine lattice; [`VoronoiCodec`] shapes
//! it, sends it over AWGN, and decodes it back to the message. The gate checks
//! the published shaping gains (`0.0000 dB` for `Z^8`, `0.6539 dB` for
//! Construction A `E_8`, and `0.8640 dB` for `BW_16`), noiseless round-trip
//! fidelity, and high-SNR AWGN decoding through the public API.
//!
//! Run with `cargo run --release --example construction_a_awgn`.

#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use std::cell::RefCell;

use lattica::named::{bw16, bw16_scaled, e8 as e8_gram, zn};
use lattica_engine::{AmbientScratch, BarnesWall16, DecodeError, Quantizer, Scratch};
use latticode::{
    BinaryCode, DitherStream, LatticeA, ModemScratch, VoronoiCodec, nominal_coding_gain,
};

/// Shaping scale: a power of two keeps `Scaled` division and binary64 exact.
const M: i64 = 4;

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

/// A `Quantizer` view of the engine's maximum-likelihood `BarnesWall16`.
struct Bw16Quantizer {
    inner: BarnesWall16,
    scratch: RefCell<AmbientScratch>,
    budget: u64,
}

impl Bw16Quantizer {
    fn new() -> Self {
        Self {
            inner: BarnesWall16::new().expect("BW_16 generator is valid"),
            scratch: RefCell::new(AmbientScratch::new()),
            budget: 1 << 20,
        }
    }
}

impl Quantizer for Bw16Quantizer {
    fn dim(&self) -> usize {
        16
    }

    fn scale(&self) -> i64 {
        2
    }

    fn nearest(
        &self,
        x: &[f64],
        out: &mut [i64],
        _scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        self.inner
            .nearest(x, out, self.budget, &mut self.scratch.borrow_mut())
            .map(|_nodes| ())
    }
}

/// Average transmitted power per dimension and its standard error.
fn measure_power<Q: Quantizer>(
    modem: &VoronoiCodec<Q>,
    seed: u64,
    dither_seed: u64,
    samples: usize,
) -> (f64, f64) {
    let dim = modem.dim();
    let codebook = u64::try_from(modem.codebook()).expect("codebook fits u64");
    let mut rng = Rng::new(seed);
    let mut stream = DitherStream::new(dither_seed, 0).expect("nonzero seed");
    let mut scratch = ModemScratch::new(dim);
    let mut dither = vec![0.0f64; dim];
    let mut transmitted = vec![0.0f64; dim];

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for _ in 0..samples {
        let message = u128::from(rng.below(codebook));
        modem
            .dither_into(&mut stream, &mut dither, &mut scratch)
            .unwrap();
        modem
            .encode_into(message, &dither, &mut transmitted, &mut scratch)
            .unwrap();
        let energy: f64 = transmitted.iter().map(|v| v * v).sum();
        sum += energy;
        sum_sq += energy * energy;
    }
    let count = samples as f64;
    let mean_energy = sum / count;
    let power = mean_energy / dim as f64;
    let variance = (sum_sq / count - mean_energy * mean_energy).max(0.0);
    let standard_error = (variance / count).sqrt() / dim as f64;
    (power, standard_error)
}

/// Shaping gain in decibels against a cube of `V_s = M^n · V_f`:
/// `10 · log10( V_s^(2/n) / 12 / P )`.
fn shaping_gain_db(power: f64, covolume_fine: f64, dim: usize) -> f64 {
    let vs = (M as f64).powf(dim as f64) * covolume_fine;
    let cube_power = vs.powf(2.0 / dim as f64) / 12.0;
    10.0 * (cube_power / power).log10()
}

/// Verifies zero word errors on a noiseless (`snr = +inf`) channel.
fn check_noiseless<Q: Quantizer>(
    name: &str,
    modem: &VoronoiCodec<Q>,
    seed: u64,
    dither_seed: u64,
    trials: usize,
) {
    let dim = modem.dim();
    let codebook = u64::try_from(modem.codebook()).expect("codebook fits u64");
    let mut rng = Rng::new(seed);
    let mut stream = DitherStream::new(dither_seed, 0).unwrap();
    let mut scratch = ModemScratch::new(dim);
    let mut dither = vec![0.0f64; dim];
    let mut transmitted = vec![0.0f64; dim];
    let mut coords = vec![0i64; dim];

    for trial in 0..trials {
        let message = u128::from(rng.below(codebook));
        modem
            .dither_into(&mut stream, &mut dither, &mut scratch)
            .unwrap();
        modem
            .encode_into(message, &dither, &mut transmitted, &mut scratch)
            .unwrap();
        let recovered = modem
            .decode_into(
                f64::INFINITY,
                &transmitted,
                &dither,
                &mut coords,
                &mut scratch,
            )
            .unwrap();
        assert_eq!(
            recovered, message,
            "{name} noiseless trial {trial} failed to recover message"
        );
    }
}

struct WerRow {
    sigma: f64,
    snr_db: f64,
    errors: usize,
    trials: usize,
}

fn measure_wer<Q: Quantizer>(
    modem: &VoronoiCodec<Q>,
    power: f64,
    seed: u64,
    dither_seed: u64,
    sigmas: &[f64],
    trials: usize,
) -> Vec<WerRow> {
    let dim = modem.dim();
    let codebook = u64::try_from(modem.codebook()).expect("codebook fits u64");
    let mut rng = Rng::new(seed);
    let mut stream = DitherStream::new(dither_seed, 0).expect("nonzero seed");
    let mut scratch = ModemScratch::new(dim);
    let mut dither = vec![0.0f64; dim];
    let mut transmitted = vec![0.0f64; dim];
    let mut received = vec![0.0f64; dim];
    let mut coords = vec![0i64; dim];

    let mut rows = Vec::with_capacity(sigmas.len());
    for &sigma in sigmas {
        let snr = power / (sigma * sigma);
        let mut errors = 0usize;
        for _ in 0..trials {
            let message = u128::from(rng.below(codebook));
            modem
                .dither_into(&mut stream, &mut dither, &mut scratch)
                .unwrap();
            modem
                .encode_into(message, &dither, &mut transmitted, &mut scratch)
                .unwrap();
            for (slot, &tx) in received.iter_mut().zip(&transmitted) {
                *slot = tx + sigma * rng.normal();
            }
            let recovered = modem
                .decode_into(snr, &received, &dither, &mut coords, &mut scratch)
                .unwrap();
            if recovered != message {
                errors += 1;
            }
        }
        rows.push(WerRow {
            sigma,
            snr_db: 10.0 * snr.log10(),
            errors,
            trials,
        });
    }
    rows
}

fn print_wer(name: &str, rows: &[WerRow]) {
    println!("Word-error rate — {name}");
    println!(
        "  {:>8}  {:>10}  {:>16}",
        "sigma", "SNR (dB)", "word errors"
    );
    for row in rows {
        println!(
            "  {:>8.3}  {:>10.2}  {:>7} / {}",
            row.sigma, row.snr_db, row.errors, row.trials
        );
    }
    println!();
}

fn main() {
    // ----------------------------------------------------------- fine lattices
    let a_e8 = LatticeA::new(
        BinaryCode::extended_hamming(3)
            .unwrap()
            .with_strategy_exhaustive()
            .unwrap(),
    )
    .unwrap();
    let e8_covolume = a_e8.covolume().unwrap() as f64;
    let e8_modem = VoronoiCodec::from_lattice_a(a_e8.clone(), M).unwrap();

    let cube_modem = VoronoiCodec::zn(8, M).unwrap();

    let bw16_modem =
        VoronoiCodec::from_scaled_basis(Bw16Quantizer::new(), bw16_scaled::<i64>().unwrap(), M)
            .unwrap();

    println!(
        "Construction A over AWGN, three shapings, {:.2} bits/dimension",
        e8_modem.rate()
    );
    println!();

    // --------------------------------------------------------------- shaping
    let samples = 300_000usize;
    let (e8_power, e8_err) = measure_power(&e8_modem, 0x5EED_A001, 0xD17E_A001, samples);
    let (cube_power, cube_err) = measure_power(&cube_modem, 0x5EED_B002, 0xD17E_B002, samples);
    let (bw16_power, bw16_err) = measure_power(&bw16_modem, 0x5EED_C003, 0xD17E_C003, samples / 2);

    let e8_gain = shaping_gain_db(e8_power, e8_covolume, 8);
    let cube_gain = shaping_gain_db(cube_power, 1.0, 8);
    let bw16_cov = nominal_coding_gain(&bw16::<i64>().unwrap())
        .unwrap()
        .expect("BW_16 has positive dimension and nonzero vectors")
        .covolume;
    let bw16_gain = shaping_gain_db(bw16_power, bw16_cov, 16);

    let ln10 = core::f64::consts::LN_10;
    let e8_gain_err = 10.0 / ln10 * e8_err / e8_power;
    let cube_gain_err = 10.0 / ln10 * cube_err / cube_power;
    let bw16_gain_err = 10.0 / ln10 * bw16_err / bw16_power;
    let diff_gain_err = e8_gain_err.hypot(cube_gain_err);

    println!(
        "Shaping gain ({samples} samples; {} for BW_16)",
        samples / 2
    );
    println!(
        "  {:<26}{:>12}{:>14}{:>14}",
        "configuration", "gain (dB)", "SE (dB)", "published"
    );
    println!(
        "  {:<26}{:>12.4}{:>14.4}{:>14}",
        "cube (Z^8)", cube_gain, cube_gain_err, "0.0000"
    );
    println!(
        "  {:<26}{:>12.4}{:>14.4}{:>14}",
        "E_8 (Construction A)", e8_gain, e8_gain_err, "0.6539"
    );
    println!(
        "  {:<26}{:>12.4}{:>14.4}{:>14}",
        "BW_16", bw16_gain, bw16_gain_err, "0.8640"
    );
    println!(
        "  E_8 beats the cube by {:.4} +/- {:.4} dB (published 0.6539)",
        e8_gain - cube_gain,
        diff_gain_err
    );
    println!();

    // ----------------------------------------------------------------- gamma_c
    println!("Nominal coding gain γ_c (recomputed from lattica Gram)");
    for (name, gram) in [
        ("Z^8", zn::<i64>(8).unwrap()),
        ("E_8", e8_gram::<i64>().unwrap()),
        ("A([8,4,4])", a_e8.gram().clone()),
        ("BW_16", bw16::<i64>().unwrap()),
    ] {
        let g = nominal_coding_gain(&gram)
            .unwrap()
            .expect("named lattice has positive rank and nonzero short vectors");
        println!("  {name:<26}{:>12.4} dB", g.nominal_coding_gain_db);
    }
    println!();

    // -------------------------------------------------------------- noiseless
    check_noiseless("cube (Z^8)", &cube_modem, 0xFACE_0001, 0xCAFE_0001, 2_000);
    check_noiseless(
        "E_8 (Construction A)",
        &e8_modem,
        0xFACE_0002,
        0xCAFE_0002,
        2_000,
    );
    check_noiseless("BW_16", &bw16_modem, 0xFACE_0003, 0xCAFE_0003, 500);

    // -------------------------------------------------------------------- WER
    let sigmas = [0.40f64, 0.32, 0.26, 0.21, 0.17];
    let cube_wer = measure_wer(
        &cube_modem,
        cube_power,
        0x1234_0001,
        0xABCD_0001,
        &sigmas,
        20_000,
    );
    let e8_wer = measure_wer(
        &e8_modem,
        e8_power,
        0x1234_0002,
        0xABCD_0002,
        &sigmas,
        20_000,
    );
    let bw16_wer = measure_wer(
        &bw16_modem,
        bw16_power,
        0x1234_0003,
        0xABCD_0003,
        &sigmas,
        10_000,
    );
    print_wer("cube (Z^8), M=4", &cube_wer);
    print_wer("E_8 Construction A, M=4", &e8_wer);
    print_wer("BW_16, M=4", &bw16_wer);

    // ------------------------------------------------------------------- gate
    assert_eq!(
        e8_wer.last().unwrap().errors,
        0,
        "E_8 Construction A had errors at sigma=0.17"
    );
    assert_eq!(
        bw16_wer.last().unwrap().errors,
        0,
        "BW_16 had errors at sigma=0.17"
    );
    assert!(
        cube_wer.last().unwrap().errors > e8_wer.last().unwrap().errors,
        "E_8 Construction A should outperform Z^8 at sigma=0.17"
    );
    assert!(
        (e8_gain - 0.6539).abs() < 5.0 * e8_gain_err,
        "E_8 Construction A shaping gain {e8_gain:.4} dB outside 5*SE ({:.4} dB) of 0.6539 dB",
        5.0 * e8_gain_err
    );
    assert!(
        cube_gain.abs() < 5.0 * cube_gain_err,
        "cube shaping gain {cube_gain:.4} dB outside 5*SE ({:.4} dB) of 0.0000 dB",
        5.0 * cube_gain_err
    );
    assert!(
        ((e8_gain - cube_gain) - 0.6539).abs() < 5.0 * diff_gain_err,
        "E_8 - cube gain {:.4} dB outside 5*SE ({:.4} dB) of 0.6539 dB",
        e8_gain - cube_gain,
        5.0 * diff_gain_err
    );
    assert!(
        (bw16_gain - 0.8640).abs() < 5.0 * bw16_gain_err,
        "BW_16 shaping gain {bw16_gain:.4} dB outside 5*SE ({:.4} dB) of 0.8640 dB",
        5.0 * bw16_gain_err
    );
    println!(
        "PASS: Construction A and named modems reproduce published shaping gains and decode cleanly."
    );
}
