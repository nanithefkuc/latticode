//! Modem acceptance: frozen dither stream, Cartan-aligned `E_8` format bijection,
//! exact integer coordinate certification, transactional batch semantics,
//! typed configuration/runtime rejections, and power/MMSE properties.

#![allow(dead_code)]
#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]
#![allow(clippy::cast_precision_loss, clippy::cast_sign_loss, clippy::float_cmp)]
#![allow(clippy::missing_panics_doc, clippy::must_use_candidate)]
#![allow(clippy::unreadable_literal, clippy::unusual_byte_groupings)]

use std::cell::Cell;

use lattica::basis::{Basis, ScaledBasis};
use lattica::error::LatticeError;
use lattica::named::{e8 as e8_gram, e8_generator, e8_generator_bridge, e8_scaled};
use lattica::nested::Nested;
use lattica_engine::{
    ConstructionA, DecodeError, DnPlus, Quantizer, Scaled, Scratch, Zn, e8, mod_lattice,
};
use latticode::{
    BinaryCode, CodecError, ConfigError, DitherStream, LatticeA, ModemScratch, VoronoiCodec,
    mmse_alpha,
};

use crate::oracles::CostRng;

fn modem_m2() -> VoronoiCodec<DnPlus> {
    VoronoiCodec::e8(2).unwrap()
}

struct Channel {
    state: u64,
    spare: Option<f64>,
}

impl Channel {
    fn new(seed: u64) -> Self {
        Self {
            state: seed | 1,
            spare: None,
        }
    }

    fn unit(&mut self) -> f64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        ((self.state >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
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

    fn below(&mut self, bound: u64) -> u64 {
        (self.unit() * bound as f64) as u64
    }
}

#[derive(Debug)]
struct CountingQuantizer {
    inner: Zn,
    single_calls: Cell<usize>,
    batch_calls: Cell<usize>,
}

impl CountingQuantizer {
    fn new(dim: usize) -> Self {
        Self {
            inner: Zn::new(dim).unwrap(),
            single_calls: Cell::new(0),
            batch_calls: Cell::new(0),
        }
    }
}

impl Quantizer for CountingQuantizer {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn scale(&self) -> i64 {
        self.inner.scale()
    }

    fn nearest(
        &self,
        x: &[f64],
        out: &mut [i64],
        scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        self.single_calls.set(self.single_calls.get() + 1);
        self.inner.nearest(x, out, scratch)
    }

    fn nearest_batch(
        &self,
        points: &[f64],
        out: &mut [i64],
        scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        self.batch_calls.set(self.batch_calls.get() + 1);
        self.inner.nearest_batch(points, out, scratch)
    }
}

#[derive(Debug)]
struct FixedScaleQuantizer {
    dim: usize,
    scale: i64,
    fail_nearest: bool,
}

impl Quantizer for FixedScaleQuantizer {
    fn dim(&self) -> usize {
        self.dim
    }

    fn scale(&self) -> i64 {
        self.scale
    }

    fn nearest(
        &self,
        x: &[f64],
        out: &mut [i64],
        _scratch: &mut Scratch,
    ) -> Result<(), DecodeError> {
        if self.fail_nearest {
            return Err(DecodeError::InvalidScale { scale: self.scale });
        }
        for (dst, &v) in out.iter_mut().zip(x) {
            *dst = v as i64;
        }
        Ok(())
    }
}

/// The frozen stream: first draws of a standard seed, bit-exact.
#[test]
fn dither_fingerprints_are_frozen() {
    let expected = [
        4603139103951275036_u64,
        4600630799810328662,
        4605649829716594040,
        4606720880027893447,
        4599794371106433424,
        4605343901084550777,
        4600310100818126768,
        4604894724804544007,
    ];
    let mut stream = DitherStream::new(0xFEED_CAFE_F00D_0001, 0).unwrap();
    for (i, &bits) in expected.iter().enumerate() {
        assert_eq!(stream.next_unit().to_bits(), bits, "draw {i}");
    }

    let expected_usage1 = [
        4604516102816272588_u64,
        4590176552809756456,
        4606125698682990724,
        4598653844238292774,
    ];
    let mut other = DitherStream::new(0xFEED_CAFE_F00D_0001, 1).unwrap();
    for (i, &bits) in expected_usage1.iter().enumerate() {
        assert_eq!(other.next_unit().to_bits(), bits, "usage-1 draw {i}");
    }
}

/// The message format is a bijection on residues and coset leaders in
/// Cartan-aligned `e8_scaled()` coordinates.
#[test]
fn message_residues_form_a_bijection_at_m2() {
    let modem = modem_m2();
    assert_eq!(modem.codebook(), 256);
    assert_eq!(modem.dim(), 8);
    assert_eq!(modem.modulus(), 2);

    let scaled = e8_scaled::<i64>().unwrap();
    let numerators = scaled.numerator().as_matrix();
    let mut residues = [0i64; 8];
    let mut leader = [0.0f64; 8];
    for message in 0..256u128 {
        modem.message_residues_into(message, &mut residues).unwrap();
        assert!(
            residues.iter().all(|&r| r == 0 || r == 1),
            "residues must be binary at M=2"
        );
        assert_eq!(modem.residues_message(&residues).unwrap(), message);

        modem.coset_leader_into(message, &mut leader).unwrap();
        let mut expected = [0.0f64; 8];
        for (col, dst) in expected.iter_mut().enumerate() {
            let mut acc = 0i64;
            for (row, &r) in residues.iter().enumerate() {
                acc += r * numerators.get(row, col);
            }
            *dst = acc as f64 / 2.0;
        }
        for (a, b) in leader.iter().zip(&expected) {
            assert_eq!(a.to_bits(), b.to_bits(), "leader is not Σ r_i · B_i");
        }
    }
}

/// Verifies the Cartan-aligned `e8_scaled()` basis maps to legacy `e8_generator()`
/// via `e8_generator_bridge::<i64>()`.
#[test]
fn e8_cartan_bridge_maps_legacy_labels() {
    let modem = modem_m2();
    let bridge = e8_generator_bridge::<i64>().unwrap();
    let legacy = e8_generator();
    let mut d = [0i64; 8];
    let mut leader = [0.0f64; 8];

    for message in 0..256u128 {
        modem.message_residues_into(message, &mut d).unwrap();
        modem.coset_leader_into(message, &mut leader).unwrap();

        let mut c = [0i64; 8];
        for (j, slot) in c.iter_mut().enumerate() {
            let mut acc = 0i64;
            for (i, &di) in d.iter().enumerate() {
                acc += bridge.get(i, j) * di;
            }
            *slot = acc;
        }
        let mut via_legacy = [0.0f64; 8];
        for (row, &coeff) in legacy.iter().zip(&c) {
            for (dst, &entry) in via_legacy.iter_mut().zip(row) {
                *dst += coeff as f64 * entry;
            }
        }
        for (a, b) in leader.iter().zip(&via_legacy) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}

/// `lattica`'s coset representatives cover the same 256 classes and agree with
/// `Nested::coset_index`.
#[test]
fn nested_representatives_agree_with_the_residue_format() {
    let modem = modem_m2();
    let mut transform = lattica::int::IntMatrix::<i64>::zeros(8, 8).unwrap();
    for i in 0..8 {
        transform.set(i, i, 2);
    }
    let pair = Nested::new(e8_gram::<i64>().unwrap(), transform).unwrap();
    assert_eq!(u128::try_from(pair.index()).unwrap(), modem.codebook());

    let mut representative = vec![0i64; 8];
    let mut residues = [0i64; 8];
    let mut seen = [false; 256];
    for index in 0..256u64 {
        pair.coset_representative(index, &mut representative)
            .unwrap();
        let class: Vec<i64> = representative.iter().map(|&c| c.rem_euclid(2)).collect();
        let message = modem.residues_message(&class).unwrap();
        assert_eq!(pair.coset_index(&class).unwrap(), message);
        assert!(!seen[message as usize], "two representatives in one class");
        seen[message as usize] = true;

        modem.message_residues_into(message, &mut residues).unwrap();
        assert_eq!(class, residues, "class mismatch at index {index}");
    }
    assert!(seen.iter().all(|&s| s), "some class never covered");
}

#[test]
fn dithered_power_is_exact_and_undithered_power_is_not() {
    let modem = modem_m2();
    let mut scratch = ModemScratch::new(8);
    let mut stream = DitherStream::new(0xB0D_4EED, 0).unwrap();
    let mut dither = [0.0f64; 8];
    let mut out = [0.0f64; 8];

    let samples = 4000u32;
    let mut sum = 0.0f64;
    let mut rng = CostRng::new(0xC0DE);
    for _ in 0..samples {
        let message = u128::from(rng.next_u64() % 256);
        modem
            .dither_into(&mut stream, &mut dither, &mut scratch)
            .unwrap();
        modem
            .encode_into(message, &dither, &mut out, &mut scratch)
            .unwrap();
        sum += out.iter().map(|v| v * v).sum::<f64>();
    }
    let dithered_per_dim = sum / f64::from(samples) / 8.0;

    let expected = (4.0 / 12.0) / 10.0_f64.powf(0.6539 / 10.0);
    assert!(
        (dithered_per_dim - expected).abs() < 0.02,
        "dithered power {dithered_per_dim} vs exact {expected}"
    );

    let mut sum = 0.0f64;
    for message in 0..256u128 {
        modem
            .encode_into(message, &[0.0; 8], &mut out, &mut scratch)
            .unwrap();
        sum += out.iter().map(|v| v * v).sum::<f64>();
    }
    let undithered_per_dim = sum / 256.0 / 8.0;
    assert!(
        (undithered_per_dim - expected).abs() > 0.02,
        "undithered power {undithered_per_dim} unexpectedly equals the exact {expected}"
    );
}

#[test]
fn round_trips_and_error_structure() {
    let modem = modem_m2();
    let mut scratch = ModemScratch::new(8);
    let mut stream = DitherStream::new(0xECC0, 0).unwrap();
    let mut rng = Channel::new(0x5EED_0001);
    let mut dither = [0.0f64; 8];
    let mut x = [0.0f64; 8];
    let mut y = [0.0f64; 8];
    let mut decoded = [0i64; 8];
    let mut sent_coords = [0i64; 8];

    // Noiseless exact recovery of all 256 messages (`snr = +inf`).
    for message in 0..256u128 {
        modem
            .dither_into(&mut stream, &mut dither, &mut scratch)
            .unwrap();
        modem
            .encode_into(message, &dither, &mut x, &mut scratch)
            .unwrap();
        let recovered = modem
            .decode_into(f64::INFINITY, &x, &dither, &mut decoded, &mut scratch)
            .unwrap();
        assert_eq!(recovered, message, "noiseless message {message}");
    }

    // Quiet channel: every word survives.
    for _ in 0..200 {
        let message = u128::from(rng.below(256));
        modem
            .dither_into(&mut stream, &mut dither, &mut scratch)
            .unwrap();
        modem
            .encode_into(message, &dither, &mut x, &mut scratch)
            .unwrap();
        for (slot, &v) in y.iter_mut().zip(&x) {
            *slot = v + 0.05 * rng.normal();
        }
        let recovered = modem
            .decode_into(400.0, &y, &dither, &mut decoded, &mut scratch)
            .unwrap();
        assert_eq!(recovered, message);
    }

    // Moderate channel: measure torus quotient error norm via `mod_lattice`.
    let scaled_basis = e8_scaled::<i64>().unwrap();
    let numerators = scaled_basis.numerator().as_matrix();
    let shaping = Scaled::new(e8(), 2).unwrap();
    let mut engine_scratch = Scratch::new(8);
    let mut folded_diff = [0.0f64; 8];

    let mut errors = 0usize;
    let tx_power = 0.286_740_306_601_217_13;
    let snr = tx_power / (0.25 * 0.25);
    for _ in 0..2000 {
        let message = u128::from(rng.below(256));
        modem
            .message_residues_into(message, &mut sent_coords)
            .unwrap();
        modem
            .dither_into(&mut stream, &mut dither, &mut scratch)
            .unwrap();
        modem
            .encode_into(message, &dither, &mut x, &mut scratch)
            .unwrap();
        for (slot, &v) in y.iter_mut().zip(&x) {
            *slot = v + 0.25 * rng.normal();
        }
        let recovered = modem
            .decode_into(snr, &y, &dither, &mut decoded, &mut scratch)
            .unwrap();
        if recovered != message {
            errors += 1;
            let mut diff_ambient = [0.0f64; 8];
            for (col, dst) in diff_ambient.iter_mut().enumerate() {
                let mut acc = 0i64;
                for row in 0..8 {
                    acc += (decoded[row] - sent_coords[row]) * numerators.get(row, col);
                }
                *dst = acc as f64 / 2.0;
            }
            mod_lattice(
                &shaping,
                &diff_ambient,
                &mut folded_diff,
                &mut engine_scratch,
            )
            .unwrap();
            let norm_sq: f64 = folded_diff.iter().map(|v| v * v).sum();
            assert!(
                norm_sq <= 16.0,
                "error at quotient torus squared distance {norm_sq} is not a nearby coset"
            );
        }
    }
    assert!(
        errors > 0,
        "noise level produced no errors; test is vacuous"
    );
}

#[test]
fn alpha_sweep_peaks_at_mmse() {
    let modem = modem_m2();
    let mut scratch = ModemScratch::new(8);
    let mut stream = DitherStream::new(0xA1FA, 0).unwrap();
    let mut dither = [0.0f64; 8];
    let mut x = [0.0f64; 8];
    let mut y = [0.0f64; 8];
    let mut decoded = [0i64; 8];

    let sigma = 0.30f64;
    let trials = 1500u32;
    let mut corpus = Vec::with_capacity(trials as usize);
    let mut rng = Channel::new(0xAB1A);
    for _ in 0..trials {
        let message = u128::from(rng.below(256));
        modem
            .dither_into(&mut stream, &mut dither, &mut scratch)
            .unwrap();
        modem
            .encode_into(message, &dither, &mut x, &mut scratch)
            .unwrap();
        let noise: Vec<f64> = (0..8).map(|_| sigma * rng.normal()).collect();
        corpus.push((message, dither, x, noise));
    }

    let tx_power = 0.286_740_306_601_217_13;
    let snr = tx_power / (sigma * sigma);
    let alpha_mmse = mmse_alpha(snr).unwrap();
    let mut results = Vec::new();
    for &alpha in &[alpha_mmse, 1.0, 0.5, 0.2] {
        let mut errors = 0usize;
        for (message, dither, x, noise) in &corpus {
            for (slot, (&v, &n)) in y.iter_mut().zip(x.iter().zip(noise.iter())) {
                *slot = v + n;
            }
            let recovered = modem
                .decode_with_alpha_into(alpha, &y, dither, &mut decoded, &mut scratch)
                .unwrap();
            if recovered != *message {
                errors += 1;
            }
        }
        results.push((alpha, errors));
    }

    let (mmse_errors, one_errors, half_errors, far_errors) =
        (results[0].1, results[1].1, results[2].1, results[3].1);
    assert!(
        mmse_errors <= one_errors && one_errors <= half_errors && half_errors < far_errors,
        "alpha sweep is not monotone away from MMSE: {results:?}"
    );
}

#[test]
fn skew_unimodular_basis_recovers_exact_messages() {
    // A skew unimodular Z^3 basis whose off-diagonal N = 2^27 + 1 causes
    // N^2 = 2^54 + 2^28 + 1 to lose `+1` in floating-point matrix inversion
    // (message 29 decoded as 13 under f64 inversion). Because det(B) = 1,
    // the generated lattice is Z^3, so `Zn::new(3)` is its exact quantizer.
    let n = (1i64 << 27) + 1;
    let basis = Basis::from_rows(3, 3, &[1, n, 0, 0, 1, n, 0, 0, 1]).unwrap();
    let scaled = ScaledBasis::new(basis, 1).unwrap();
    let modem = VoronoiCodec::from_scaled_basis(Zn::new(3).unwrap(), scaled, 4).unwrap();
    assert_eq!(modem.codebook(), 64);

    let mut scratch = ModemScratch::new(3);
    let mut stream = DitherStream::new(0x5CEB_0001, 0).unwrap();
    let mut dither = [0.0f64; 3];
    let mut x = [0.0f64; 3];
    let mut coords = [0i64; 3];

    for message in 0..64u128 {
        modem
            .encode_into(message, &[0.0; 3], &mut x, &mut scratch)
            .unwrap();
        let recovered = modem
            .decode_into(f64::INFINITY, &x, &[0.0; 3], &mut coords, &mut scratch)
            .unwrap();
        assert_eq!(recovered, message, "zero-dither skew message {message}");

        modem
            .dither_into(&mut stream, &mut dither, &mut scratch)
            .unwrap();
        modem
            .encode_into(message, &dither, &mut x, &mut scratch)
            .unwrap();
        let recovered = modem
            .decode_into(f64::INFINITY, &x, &dither, &mut coords, &mut scratch)
            .unwrap();
        assert_eq!(recovered, message, "dithered skew message {message}");
    }
}

#[test]
fn zn_dn_and_construction_a_constructors_and_rejections() {
    let zn_modem = VoronoiCodec::zn(4, 4).unwrap();
    assert_eq!(zn_modem.codebook(), 256);
    assert!((zn_modem.rate() - 2.0).abs() < 1e-12);
    assert_eq!(zn_modem.basis().denominator_sq(), 1);
    assert_eq!(zn_modem.fine().dim(), 4);

    let mut scratch = ModemScratch::new(4);
    let mut stream = DitherStream::new(0x2A00, 0).unwrap();
    let mut dither = [0.0f64; 4];
    let mut x = [0.0f64; 4];
    let mut coords = [0i64; 4];
    for message in 0..64u128 {
        zn_modem
            .dither_into(&mut stream, &mut dither, &mut scratch)
            .unwrap();
        zn_modem
            .encode_into(message, &dither, &mut x, &mut scratch)
            .unwrap();
        let recovered = zn_modem
            .decode_into(f64::INFINITY, &x, &dither, &mut coords, &mut scratch)
            .unwrap();
        assert_eq!(recovered, message);
    }

    let dn_modem = VoronoiCodec::dn(4, 2).unwrap();
    assert_eq!(dn_modem.codebook(), 16);
    for message in 0..16u128 {
        dn_modem
            .dither_into(&mut stream, &mut dither, &mut scratch)
            .unwrap();
        dn_modem
            .encode_into(message, &dither, &mut x, &mut scratch)
            .unwrap();
        let recovered = dn_modem
            .decode_into(f64::INFINITY, &x, &dither, &mut coords, &mut scratch)
            .unwrap();
        assert_eq!(recovered, message);
    }

    assert_eq!(VoronoiCodec::zn(0, 2).unwrap_err(), ConfigError::Degenerate);
    assert_eq!(VoronoiCodec::dn(2, 2).unwrap_err(), ConfigError::Degenerate);

    // Construction A syndrome configurations must be rejected honestly.
    let syndrome_lattice = LatticeA::new(BinaryCode::extended_hamming(3).unwrap()).unwrap();
    assert_eq!(
        VoronoiCodec::from_lattice_a(syndrome_lattice, 2).unwrap_err(),
        ConfigError::RequiresMaximumLikelihood
    );
}

#[test]
fn configuration_errors_are_typed() {
    let e8_basis = e8_scaled::<i64>().unwrap();
    assert_eq!(
        VoronoiCodec::from_scaled_basis(e8(), e8_basis.clone(), 3).unwrap_err(),
        ConfigError::UnsupportedModulus { modulus: 3 }
    );
    assert_eq!(
        VoronoiCodec::from_scaled_basis(e8(), e8_basis.clone(), 1).unwrap_err(),
        ConfigError::UnsupportedModulus { modulus: 1 }
    );
    assert_eq!(
        VoronoiCodec::from_scaled_basis(e8(), e8_basis, -2).unwrap_err(),
        ConfigError::UnsupportedModulus { modulus: -2 }
    );

    let bad_rows =
        ScaledBasis::new(Basis::from_rows(2, 3, &[1, 0, 0, 0, 1, 0]).unwrap(), 1).unwrap();
    assert_eq!(
        VoronoiCodec::from_scaled_basis(Zn::new(3).unwrap(), bad_rows, 2).unwrap_err(),
        ConfigError::DimensionMismatch {
            expected: 3,
            got: 2
        }
    );
    let bad_cols =
        ScaledBasis::new(Basis::from_rows(2, 3, &[1, 0, 0, 0, 1, 0]).unwrap(), 1).unwrap();
    assert_eq!(
        VoronoiCodec::from_scaled_basis(Zn::new(2).unwrap(), bad_cols, 2).unwrap_err(),
        ConfigError::DimensionMismatch {
            expected: 2,
            got: 3
        }
    );

    assert_eq!(
        VoronoiCodec::from_scaled_basis(
            FixedScaleQuantizer {
                dim: 0,
                scale: 1,
                fail_nearest: false
            },
            ScaledBasis::new(Basis::from_rows(1, 1, &[1]).unwrap(), 1).unwrap(),
            2
        )
        .unwrap_err(),
        ConfigError::Degenerate
    );

    let z2 = ScaledBasis::new(Basis::from_rows(2, 2, &[1, 0, 0, 1]).unwrap(), 4).unwrap();
    assert_eq!(
        VoronoiCodec::from_scaled_basis(Zn::new(2).unwrap(), z2, 2).unwrap_err(),
        ConfigError::UnsupportedScale {
            scale: 1,
            denominator_sq: 4
        }
    );
    let z2_nine = ScaledBasis::new(Basis::from_rows(2, 2, &[1, 0, 0, 1]).unwrap(), 9).unwrap();
    assert_eq!(
        VoronoiCodec::from_scaled_basis(
            FixedScaleQuantizer {
                dim: 2,
                scale: 3,
                fail_nearest: false
            },
            z2_nine,
            2
        )
        .unwrap_err(),
        ConfigError::UnsupportedScale {
            scale: 3,
            denominator_sq: 9
        }
    );

    assert_eq!(
        VoronoiCodec::zn(64, 4).unwrap_err(),
        ConfigError::ParameterTooLarge { value: 64, max: 63 }
    );
    assert_eq!(
        VoronoiCodec::zn(128, 2).unwrap_err(),
        ConfigError::ParameterTooLarge {
            value: 128,
            max: 127
        }
    );

    let singular = ScaledBasis::new(Basis::from_rows(2, 2, &[1, 0, 2, 0]).unwrap(), 1).unwrap();
    assert_eq!(
        VoronoiCodec::from_scaled_basis(Zn::new(2).unwrap(), singular, 2).unwrap_err(),
        ConfigError::Lattice(LatticeError::Singular)
    );

    let huge = (1i64 << 47) + 1;
    let huge_basis = ScaledBasis::new(Basis::from_rows(1, 1, &[huge]).unwrap(), 1).unwrap();
    assert_eq!(
        VoronoiCodec::from_scaled_basis(Zn::new(1).unwrap(), huge_basis, 2).unwrap_err(),
        ConfigError::LeaderBoundExceeded {
            bound: 2 * u128::try_from(huge).unwrap(),
            max: 1u128 << 48
        }
    );
}

#[test]
fn format_and_buffer_errors_are_typed() {
    let modem = modem_m2();
    let mut residues = [-99i64; 8];
    assert_eq!(
        modem.message_residues_into(256, &mut residues).unwrap_err(),
        CodecError::CosetIndexOutOfRange {
            index: 256,
            count: 256
        }
    );
    assert_eq!(residues, [-99; 8]);
    assert_eq!(
        modem
            .residues_message(&[-1, 0, 0, 0, 0, 0, 0, 0])
            .unwrap_err(),
        CodecError::ResidueOutOfRange {
            found: -1,
            modulus: 2
        }
    );
    assert_eq!(
        modem
            .residues_message(&[0, 0, 0, 0, 0, 0, 0, 2])
            .unwrap_err(),
        CodecError::ResidueOutOfRange {
            found: 2,
            modulus: 2
        }
    );
    let mut leader = [3.0f64; 8];
    assert_eq!(
        modem.coset_leader_into(256, &mut leader).unwrap_err(),
        CodecError::CosetIndexOutOfRange {
            index: 256,
            count: 256
        }
    );
    assert_eq!(leader, [3.0; 8]);

    let mut scratch = ModemScratch::new(8);
    let mut out = [0.0f64; 7];
    assert_eq!(
        modem
            .encode_into(0, &[0.0; 8], &mut out, &mut scratch)
            .unwrap_err(),
        CodecError::LengthMismatch {
            expected: 8,
            got: 7
        }
    );
    let mut coords = [0i64; 9];
    assert_eq!(
        modem
            .decode_into(1.0, &[0.0; 8], &[0.0; 8], &mut coords, &mut scratch)
            .unwrap_err(),
        CodecError::LengthMismatch {
            expected: 8,
            got: 9
        }
    );
}

#[test]
fn snr_alpha_and_empty_batch_checks() {
    assert_eq!(mmse_alpha(0.0).unwrap().to_bits(), 0.0f64.to_bits());
    assert_eq!(mmse_alpha(-0.0).unwrap().to_bits(), 0.0f64.to_bits());
    assert_eq!(mmse_alpha(f64::INFINITY).unwrap(), 1.0);
    assert!(matches!(
        mmse_alpha(-0.1),
        Err(CodecError::InvalidSnr { .. })
    ));
    assert!(matches!(
        mmse_alpha(f64::NEG_INFINITY),
        Err(CodecError::InvalidSnr { .. })
    ));
    assert!(matches!(
        mmse_alpha(f64::NAN),
        Err(CodecError::InvalidSnr { .. })
    ));

    let modem = modem_m2();
    let mut scratch = ModemScratch::new(8);
    let mut coords = [-77i64; 8];
    assert!(matches!(
        modem.decode_with_alpha_into(f64::NAN, &[0.0; 8], &[0.0; 8], &mut coords, &mut scratch),
        Err(CodecError::InvalidAlpha { .. })
    ));
    assert_eq!(coords, [-77; 8]);

    assert!(matches!(
        modem.decode_with_alpha_into(
            f64::INFINITY,
            &[0.0; 8],
            &[0.0; 8],
            &mut coords,
            &mut scratch
        ),
        Err(CodecError::InvalidAlpha { .. })
    ));
    assert_eq!(coords, [-77; 8]);

    let recovered = modem
        .decode_with_alpha_into(1.25, &[0.0; 8], &[0.0; 8], &mut coords, &mut scratch)
        .unwrap();
    assert_eq!(recovered, 0);

    modem
        .decode_batch_with_alpha_into(1.25, &[], &[], &mut [], &mut [], &mut scratch)
        .unwrap();
    assert!(matches!(
        modem.decode_batch_with_alpha_into(f64::NAN, &[], &[], &mut [], &mut [], &mut scratch),
        Err(CodecError::InvalidAlpha { .. })
    ));
    assert_eq!(
        modem
            .decode_batch_with_alpha_into(1.0, &[], &[0.0], &mut [], &mut [], &mut scratch)
            .unwrap_err(),
        CodecError::LengthMismatch {
            expected: 0,
            got: 1
        }
    );
    assert_eq!(
        modem
            .decode_batch_with_alpha_into(
                1.0,
                &[0.0; 7],
                &[0.0; 8],
                &mut [0; 8],
                &mut [0; 1],
                &mut scratch
            )
            .unwrap_err(),
        CodecError::LengthMismatch {
            expected: 8,
            got: 7
        }
    );
}

#[test]
fn dither_and_batch_transactional_rollbacks() {
    let failing_codec = VoronoiCodec::from_scaled_basis(
        FixedScaleQuantizer {
            dim: 2,
            scale: 1,
            fail_nearest: true,
        },
        ScaledBasis::new(Basis::from_rows(2, 2, &[1, 0, 0, 1]).unwrap(), 1).unwrap(),
        2,
    )
    .unwrap();
    let mut stream = DitherStream::new(0x1234, 0).unwrap();
    let saved_stream = stream.clone();
    let mut dither_out = [9.0f64; 2];
    let mut small_scratch = ModemScratch::new(2);
    assert!(
        failing_codec
            .dither_into(&mut stream, &mut dither_out, &mut small_scratch)
            .is_err()
    );
    assert_eq!(stream, saved_stream);
    assert_eq!(dither_out, [9.0, 9.0]);

    let sub_basis = ScaledBasis::new(Basis::from_rows(2, 2, &[2, 0, 0, 2]).unwrap(), 1).unwrap();
    let mismatch_modem =
        VoronoiCodec::from_scaled_basis(Zn::new(2).unwrap(), sub_basis, 2).unwrap();
    let y_fail_cert = [0.0, 0.0, 0.0, 0.0, 0.9, 0.9];
    let dither3 = [0.0; 6];
    let mut coords3 = [-55i64; 6];
    let mut msgs3 = [777u128; 3];
    assert_eq!(
        mismatch_modem
            .decode_batch_with_alpha_into(
                1.0,
                &y_fail_cert,
                &dither3,
                &mut coords3,
                &mut msgs3,
                &mut small_scratch
            )
            .unwrap_err(),
        CodecError::NotInLattice
    );
    assert_eq!(coords3, [-55; 6]);
    assert_eq!(msgs3, [777; 3]);

    let y_fail_nan = [0.0, 0.0, 0.0, 0.0, 0.0, f64::NAN];
    assert_eq!(
        mismatch_modem
            .decode_batch_with_alpha_into(
                1.0,
                &y_fail_nan,
                &dither3,
                &mut coords3,
                &mut msgs3,
                &mut small_scratch
            )
            .unwrap_err(),
        CodecError::Decode(DecodeError::NonFinite { index: 1 })
    );
    assert_eq!(coords3, [-55; 6]);
    assert_eq!(msgs3, [777; 3]);
}

#[test]
fn batch_decode_matches_per_vector_and_delegates_once() {
    let modem = modem_m2();
    let mut scratch = ModemScratch::new(8);
    let mut stream = DitherStream::new(0xBA7C, 0).unwrap();
    let mut rng = Channel::new(0x0B47_C001);

    let count = 16usize;
    let dim = 8usize;
    let mut dithers = vec![0.0f64; count * dim];
    let mut received = vec![0.0f64; count * dim];
    let mut x = [0.0f64; 8];

    for v in 0..count {
        let message = u128::from(rng.below(256));
        let d = &mut dithers[v * dim..v * dim + dim];
        modem.dither_into(&mut stream, d, &mut scratch).unwrap();
        modem.encode_into(message, d, &mut x, &mut scratch).unwrap();
        for (slot, &tx) in received[v * dim..v * dim + dim].iter_mut().zip(&x) {
            *slot = tx + 0.20 * rng.normal();
        }
    }

    let snr = 0.286_740_306_601_217_13 / (0.20 * 0.20);
    let mut ref_coords = vec![0i64; count * dim];
    let mut ref_messages = vec![0u128; count];
    for v in 0..count {
        ref_messages[v] = modem
            .decode_into(
                snr,
                &received[v * dim..v * dim + dim],
                &dithers[v * dim..v * dim + dim],
                &mut ref_coords[v * dim..v * dim + dim],
                &mut scratch,
            )
            .unwrap();
    }

    let mut batch_coords = vec![0i64; count * dim];
    let mut batch_messages = vec![0u128; count];
    modem
        .decode_batch_into(
            snr,
            &received,
            &dithers,
            &mut batch_coords,
            &mut batch_messages,
            &mut scratch,
        )
        .unwrap();

    assert_eq!(batch_coords, ref_coords);
    assert_eq!(batch_messages, ref_messages);

    // Verify batch routing via a mock Quantizer counter without any `internals` feature.
    let counting = CountingQuantizer::new(8);
    let zn_basis_8 = ScaledBasis::new(lattica::named::zn_basis::<i64>(8).unwrap(), 1).unwrap();
    let counting_modem = VoronoiCodec::from_scaled_basis(counting, zn_basis_8, 4).unwrap();
    counting_modem
        .decode_batch_into(
            50.0,
            &received,
            &dithers,
            &mut batch_coords,
            &mut batch_messages,
            &mut scratch,
        )
        .unwrap();
    // Each vector invokes `mod_lattice(&Scaled::new(&self.fine, M), ...)` once
    // (counting toward `single_calls`), while the fine nearest-point solve
    // dispatches through `nearest_batch` once (`batch_calls == 1`).
    assert_eq!(counting_modem.fine().batch_calls.get(), 1);
    assert_eq!(counting_modem.fine().single_calls.get(), count);

    let mut one_coords = [0i64; 8];
    for _ in 0..count {
        counting_modem
            .decode_into(
                50.0,
                &received[..8],
                &dithers[..8],
                &mut one_coords,
                &mut scratch,
            )
            .unwrap();
    }
    assert_eq!(counting_modem.fine().batch_calls.get(), 1);
    assert_eq!(counting_modem.fine().single_calls.get(), 3 * count);
}

#[test]
fn construction_a_modem_round_trips() {
    let lattice = LatticeA::new(
        BinaryCode::extended_hamming(3)
            .unwrap()
            .with_strategy_exhaustive()
            .unwrap(),
    )
    .unwrap();
    let modem: VoronoiCodec<ConstructionA<BinaryCode>> =
        VoronoiCodec::from_lattice_a(lattice, 2).unwrap();
    assert_eq!(modem.codebook(), 256);

    let mut scratch = ModemScratch::new(8);
    let mut stream = DitherStream::new(0xC0A5, 0).unwrap();
    let mut rng = Channel::new(0xC0A5_0001);
    let mut dither = [0.0f64; 8];
    let mut x = [0.0f64; 8];
    let mut y = [0.0f64; 8];
    let mut coords = [0i64; 8];

    for _ in 0..200 {
        let message = u128::from(rng.below(256));
        modem
            .dither_into(&mut stream, &mut dither, &mut scratch)
            .unwrap();
        modem
            .encode_into(message, &dither, &mut x, &mut scratch)
            .unwrap();
        for (slot, &v) in y.iter_mut().zip(&x) {
            *slot = v + 0.05 * rng.normal();
        }
        let recovered = modem
            .decode_into(400.0, &y, &dither, &mut coords, &mut scratch)
            .unwrap();
        assert_eq!(recovered, message);
    }
}
