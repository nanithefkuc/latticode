//! Phase gate: Construction A end to end, shaped three ways.
//!
//! The decisive measurement of the codec layer. A binary code becomes a
//! Construction A fine lattice; the nested-lattice modem shapes it, sends it
//! over AWGN, and decodes it back to the message. The gate is a **published
//! constant**: the `E_8`-shaped Construction A modem must beat a cube-shaped
//! modem of the same rate by the `0.6539 dB` shaping gain of the `E_8`
//! Voronoi region, measured end to end through the public API.
//!
//! ```text
//! coding lattice   Λ_f = A([8,4,4])   (engine ConstructionA, lattica basis)
//! shaping lattice  Λ_s = M · Λ_f      (engine Scaled)
//! codebook         Λ_f / Λ_s, of size M^8
//! encode           x = (t − d) mod Λ_s,  d = fold(stream, parallelepiped)
//! channel          y = x + n,  n ~ N(0, σ²I)
//! decode           y′ = (α·y + d) mod Λ_s,  α = SNR/(1+SNR)
//!                  t̂ = Q_{Λ_f}(y′),  message = coords(t̂) mod M
//! ```
//!
//! Three shapings are compared at the same rate (2 bits/dimension): the cube
//! (`Z^n`, no shaping gain), `E_8` (via Construction A of the `[8,4,4]`
//! code), and `BW_16` (via the engine's maximum-likelihood `BarnesWall16`).
//!
//! Run with `cargo run --release --example construction_a_awgn`.

// A simulation converts between message indices, lattice coordinates, and
// real samples constantly; every cast is on a small bounded value, and the
// statistics may use any arithmetic.
#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use std::cell::RefCell;
use std::time::Instant;

use lattica::named::{BW16_NUMERATORS, bw16, e8 as e8_gram, zn, zn_basis};
use lattice_engine::{AmbientScratch, BarnesWall16, DecodeError, Quantizer, Scratch, Zn};
use latticode::{
    BinaryCode, DitherStream, LatticeA, ModemScratch, VoronoiCodec, nominal_coding_gain,
};

/// Shaping scale: a power of two keeps the engine's `Scaled` division exact.
const M: i64 = 4;

/// xorshift64 with polar Box–Muller, for the message and noise draws. Not the
/// dither: the dither comes from the modem's frozen `DitherStream`.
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
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    fn below(&mut self, bound: u64) -> u64 {
        (self.unit() * bound as f64) as u64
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
///
/// `BarnesWall16` exposes an ambient enumerator with its own node budget and
/// scratch, not the closed-form `Quantizer` seam. The modem is generic over
/// `Quantizer`, so this adapter composes the two — no geometry of its own,
/// only the budget and the interior scratch the trait's `&self` needs.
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

    /// The real generator the modem lays cosets and dithers on: the published
    /// numerators divided by two (`BW_16 = numerators / 2`).
    fn generator() -> Vec<f64> {
        BW16_NUMERATORS
            .iter()
            .map(|&v| f64::from(v) / 2.0)
            .collect()
    }
}

impl Quantizer for Bw16Quantizer {
    fn dim(&self) -> usize {
        16
    }

    fn scale(&self) -> i64 {
        // The enumerator returns twice the ambient coordinates.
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

/// The average transmitted power per dimension and its standard error.
fn measure_power<Q: Quantizer>(
    modem: &VoronoiCodec<Q>,
    seed: u64,
    dither_seed: u64,
    samples: usize,
) -> (f64, f64) {
    let dim = modem.dim();
    let codebook = modem.codebook() as u64;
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

/// The shaping gain in decibels, against a cube of the shaping lattice's
/// covolume: `10·log10( V_s^(2/n) / 12 / P )`.
fn shaping_gain_db(power: f64, covolume_fine: f64, dim: usize) -> f64 {
    let vs = (M as f64).powf(dim as f64) * covolume_fine;
    let cube_power = vs.powf(2.0 / dim as f64) / 12.0;
    10.0 * (cube_power / power).log10()
}

/// A word-error-rate row: sigma, SNR in dB, errors, trials.
struct WerRow {
    sigma: f64,
    snr_db: f64,
    errors: usize,
    trials: usize,
}

/// Word-error rate over AWGN at each sigma, at matched power `power`.
fn measure_wer<Q: Quantizer>(
    modem: &VoronoiCodec<Q>,
    power: f64,
    seed: u64,
    dither_seed: u64,
    sigmas: &[f64],
    trials: usize,
) -> Vec<WerRow> {
    let dim = modem.dim();
    let codebook = modem.codebook() as u64;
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
    // E_8 as Construction A of the [8,4,4] extended Hamming code, decoded
    // through this crate's CodeMembership seam (exhaustive, maximum-likelihood).
    let a_e8 = LatticeA::new(
        BinaryCode::extended_hamming(3)
            .unwrap()
            .with_strategy_exhaustive()
            .unwrap(),
    )
    .unwrap();
    let e8_generator = a_e8.real_generator();
    let e8_covolume = a_e8.covolume().unwrap() as f64;
    let e8_modem = VoronoiCodec::self_similar(a_e8.quantizer().clone(), &e8_generator, M).unwrap();

    // The cube: Z^8, whose Voronoi region is a cube — zero shaping gain.
    let cube_basis = zn_basis::<i64>(8).unwrap();
    let cube_generator: Vec<f64> = {
        let m = cube_basis.as_matrix();
        (0..m.rows())
            .flat_map(|i| (0..m.cols()).map(move |j| (i, j)))
            .map(|(i, j)| m.get(i, j) as f64)
            .collect()
    };
    let cube_modem = VoronoiCodec::self_similar(Zn::new(8).unwrap(), &cube_generator, M).unwrap();

    // BW_16, maximum-likelihood, as a shaping lattice.
    let bw16_generator = Bw16Quantizer::generator();
    let bw16_modem = VoronoiCodec::self_similar(Bw16Quantizer::new(), &bw16_generator, M).unwrap();

    println!(
        "Construction A over AWGN, three shapings, {} bits/dimension",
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
        .covolume;
    let bw16_gain = shaping_gain_db(bw16_power, bw16_cov, 16);

    let ln10 = core::f64::consts::LN_10;
    let e8_gain_err = 10.0 / ln10 * e8_err / e8_power;

    println!("Shaping gain ({samples} samples)");
    println!(
        "  {:<26}{:>12}{:>14}",
        "configuration", "gain (dB)", "published"
    );
    println!("  {:<26}{:>12.4}{:>14}", "cube (Z^8)", cube_gain, "0.0000");
    println!(
        "  {:<26}{:>12.4}{:>14}",
        "E_8 (Construction A)", e8_gain, "0.6539"
    );
    println!("  {:<26}{:>12.4}{:>14}", "BW_16", bw16_gain, "0.8640");
    println!(
        "  E_8 beats the cube by {:.4} dB (published 0.6539)",
        e8_gain - cube_gain
    );
    let _ = (cube_err, bw16_err);
    println!();

    // ----------------------------------------------------------------- gamma_c
    println!("Nominal coding gain γ_c (recomputed from lattica Gram)");
    for (name, gram) in [
        ("Z^8", zn::<i64>(8).unwrap()),
        ("E_8", e8_gram::<i64>().unwrap()),
        ("A([8,4,4])", a_e8.gram().clone()),
        ("BW_16", bw16::<i64>().unwrap()),
    ] {
        let g = nominal_coding_gain(&gram).unwrap();
        println!("  {name:<26}{:>12.4} dB", g.nominal_coding_gain_db);
    }
    println!();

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

    // ------------------------------------------------------------- throughput
    // The cube modem's fine lattice (Z^n) has an engine batch kernel, so the
    // batch decode routes 16 vectors through one dispatch. Measured against
    // the per-vector loop.
    let dim = 8usize;
    let batch = 16usize;
    let reps = 40_000usize;
    let mut scratch = ModemScratch::new(dim);
    let mut stream = DitherStream::new(0x7000_0001, 0).unwrap();
    let mut rng = Rng::new(0x7000_0002);
    let mut received = vec![0.0f64; batch * dim];
    let dithers = vec![0.0f64; batch * dim];
    let mut single = vec![0.0f64; dim];
    for v in 0..batch {
        cube_modem
            .dither_into(&mut stream, &mut single, &mut scratch)
            .unwrap();
        cube_modem
            .encode_into(
                u128::from(rng.below(cube_modem.codebook() as u64)),
                &single,
                &mut received[v * dim..v * dim + dim],
                &mut scratch,
            )
            .unwrap();
    }
    let mut coords = vec![0i64; batch * dim];
    let mut messages = vec![0u128; batch];

    // Warm.
    cube_modem
        .decode_batch_into(
            50.0,
            &received,
            &dithers,
            &mut coords,
            &mut messages,
            &mut scratch,
        )
        .unwrap();

    let start = Instant::now();
    for _ in 0..reps {
        cube_modem
            .decode_batch_into(
                50.0,
                &received,
                &dithers,
                &mut coords,
                &mut messages,
                &mut scratch,
            )
            .unwrap();
    }
    let batch_ns = start.elapsed().as_nanos() as f64 / (reps * batch) as f64;

    let mut one_coords = vec![0i64; dim];
    let start = Instant::now();
    for _ in 0..reps {
        for v in 0..batch {
            cube_modem
                .decode_into(
                    50.0,
                    &received[v * dim..v * dim + dim],
                    &dithers[v * dim..v * dim + dim],
                    &mut one_coords,
                    &mut scratch,
                )
                .unwrap();
        }
    }
    let single_ns = start.elapsed().as_nanos() as f64 / (reps * batch) as f64;

    println!("Decode throughput (cube modem, Z^8 batch kernel, {batch}-vector batches)");
    println!("  per-vector   {single_ns:>8.1} ns/vector");
    println!("  batched      {batch_ns:>8.1} ns/vector");
    println!("  speedup      {:>8.2}x", single_ns / batch_ns);
    println!();

    // ------------------------------------------------------------------- gate
    assert!(
        (e8_gain - 0.6539).abs() < 5.0 * e8_gain_err.max(0.003),
        "E_8 Construction A shaping gain {e8_gain:.4} dB is not the published 0.6539 dB"
    );
    assert!(
        cube_gain.abs() < 0.02,
        "cube shaping gain {cube_gain:.4} dB is not zero"
    );
    println!("PASS: the E_8-shaped Construction A modem reproduces the published shaping gain.");
}
