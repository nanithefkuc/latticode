//! Modem acceptance: the frozen dither stream, the message↔coset format,
//! the shaping-gain-adjacent power properties, and the decode structure.
//!
//! The shaping gain itself (0.6539 dB) is the release gate in
//! `examples/e8_modem.rs`, run in CI; what needs unit proof here is that
//! the dither is what makes the power exact, that the format is a
//! bijection, and that errors are coset confusions, not format failures.

// Test statistics and bounded counts convert between integer types and
// `f64`; Monte-Carlo sums on dyadic-adjacent inputs justify exact
// comparisons where used.
#![allow(dead_code)]
#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]
#![allow(clippy::cast_precision_loss, clippy::cast_sign_loss, clippy::float_cmp)]
#![allow(clippy::missing_panics_doc, clippy::must_use_candidate)]
#![allow(clippy::unreadable_literal, clippy::unusual_byte_groupings)]

mod oracles;

use lattica::named::{e8 as e8_gram, e8_generator};
use lattica::nested::Nested;
use lattice_engine::e8;
use latticode::{DitherStream, ModemScratch, VoronoiCodec, mmse_alpha};

use oracles::CostRng;

/// The modem under test at `M = 2`, plus its scratch.
fn modem_m2() -> VoronoiCodec<lattice_engine::DnPlus> {
    let generator = e8_generator();
    let flat: Vec<f64> = generator.iter().flat_map(|r| r.iter().copied()).collect();
    VoronoiCodec::self_similar(e8(), &flat, 2).unwrap()
}

/// xorshift64 + polar Box–Muller for the channel noise (test-side; the
/// dither always comes from the frozen stream).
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

    // The usage tag separates streams: the same seed with usage 1 differs
    // from the first draw onward.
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

/// The message format is a bijection on residues, for every coset at
/// `M = 2` — no decode involved.
#[test]
fn message_residues_form_a_bijection_at_m2() {
    let modem = modem_m2();
    assert_eq!(modem.codebook(), 256);

    let mut residues = [0i64; 8];
    let mut leader = [0.0f64; 8];
    let generator = e8_generator();
    for message in 0..256u128 {
        modem.message_residues_into(message, &mut residues).unwrap();
        assert!(
            residues.iter().all(|&r| r == 0 || r == 1),
            "residues must be binary at M=2"
        );
        assert_eq!(modem.residues_message(&residues).unwrap(), message);

        // The leader is exactly the residues laid on the generator:
        // Σ r_i · B_i, computed here independently.
        modem.coset_leader_into(message, &mut leader).unwrap();
        let mut expected = [0.0f64; 8];
        for (row, &r) in generator.iter().zip(&residues) {
            for (dst, &b) in expected.iter_mut().zip(row) {
                *dst += r as f64 * b;
            }
        }
        for (a, b) in leader.iter().zip(&expected) {
            assert_eq!(a.to_bits(), b.to_bits(), "leader is not Σ r_i · B_i");
        }
    }
}

/// `lattica`'s coset representatives cover the same 256 classes our residue
/// format labels — the bijection between the two views of the codebook.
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
        assert!(!seen[message as usize], "two representatives in one class");
        seen[message as usize] = true;

        // Our leader for that message is in the same coset: residues match.
        modem.message_residues_into(message, &mut residues).unwrap();
        assert_eq!(class, residues, "class mismatch at index {index}");
    }
    assert!(seen.iter().all(|&s| s), "some class never covered");
}

/// The dither is what makes the power exact: with it, the average energy
/// per dimension is `σ²(Λ_s)` (known from the published gain); without it,
/// it is not.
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

    // Expected: the cube of the same volume (M^2/12 = 1/3) reduced by the
    // published E_8 gain (0.6539 dB).
    let expected = (4.0 / 12.0) / 10.0_f64.powf(0.6539 / 10.0);
    assert!(
        (dithered_per_dim - expected).abs() < 0.02,
        "dithered power {dithered_per_dim} vs exact {expected}"
    );

    // Without dither: the discrete leaders' folded energies average to
    // something measurably different.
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

/// High SNR round trip: zero word errors; moderate noise produces only
/// adjacent-coset confusions (the decoded point is within a couple of
/// minimum steps of the sent one).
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

    // Moderate channel: errors happen, and each is a nearby lattice point.
    // The confusion is measured in ambient space — E_8 has no integral
    // basis, so its Cartan Gram is not the generator's Gram, and only the
    // ambient distance is the true geometric one. A gross coordinate bug
    // would show up here as an astronomically far "confusion".
    let generator = e8_generator();
    let ambient = |coords: &[i64]| -> [f64; 8] {
        let mut out = [0.0f64; 8];
        for (&c, row) in coords.iter().zip(&generator) {
            if c == 0 {
                continue;
            }
            for (dst, &b) in out.iter_mut().zip(row) {
                *dst += c as f64 * b;
            }
        }
        out
    };
    let mut errors = 0usize;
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
        let snr = 0.286_740_306_601_217_13 / (0.25 * 0.25);
        for (slot, &v) in y.iter_mut().zip(&x) {
            *slot = v + 0.25 * rng.normal();
        }
        let recovered = modem
            .decode_into(snr, &y, &dither, &mut decoded, &mut scratch)
            .unwrap();
        if recovered != message {
            errors += 1;
            let sent_ambient = ambient(&sent_coords);
            let decoded_ambient = ambient(&decoded);
            let norm_sq: f64 = (0..8)
                .map(|k| (decoded_ambient[k] - sent_ambient[k]).powi(2))
                .sum();
            assert!(
                norm_sq <= 32.0,
                "error at ambient squared distance {norm_sq} is not a nearby coset"
            );
        }
    }
    assert!(
        errors > 0,
        "noise level produced no errors; test is vacuous"
    );
}

/// The MMSE point is the sweep's best; performance degrades monotonically
/// away from it, on a fixed corpus.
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
    // Fixed corpus: the same messages, dithers, and noise for every alpha.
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

    let snr = 1.0 / (sigma * sigma); // unit-power transmit; only ratios matter
    let alpha_mmse = mmse_alpha(snr);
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

/// Configuration and format errors name their limits.
#[test]
fn configuration_errors_are_typed() {
    let generator = e8_generator();
    let flat: Vec<f64> = generator.iter().flat_map(|r| r.iter().copied()).collect();

    assert_eq!(
        VoronoiCodec::self_similar(e8(), &flat, 3).unwrap_err(),
        latticode::ConfigError::UnsupportedModulus { q: 3 }
    );
    assert_eq!(
        VoronoiCodec::self_similar(e8(), &flat, 1).unwrap_err(),
        latticode::ConfigError::UnsupportedModulus { q: 1 }
    );
    assert_eq!(
        VoronoiCodec::self_similar(e8(), &flat[..63], 2).unwrap_err(),
        latticode::ConfigError::DimensionMismatch {
            expected: 64,
            got: 63
        }
    );
    let zeros = vec![0.0; 64];
    assert_eq!(
        VoronoiCodec::self_similar(e8(), &zeros, 2).unwrap_err(),
        latticode::ConfigError::Degenerate
    );

    let modem = modem_m2();
    assert_eq!(
        DitherStream::new(0, 0).unwrap_err(),
        latticode::ConfigError::ZeroSeed
    );

    let mut residues = [0i64; 8];
    assert_eq!(
        modem.message_residues_into(256, &mut residues).unwrap_err(),
        latticode::CodecError::CosetIndexOutOfRange {
            index: 256,
            count: 256
        }
    );
    assert_eq!(
        modem
            .residues_message(&[0, 0, 0, 0, 0, 0, 0, 2])
            .unwrap_err(),
        latticode::CodecError::ResidueOutOfRange {
            found: 2,
            modulus: 2
        }
    );

    let mut scratch = ModemScratch::new(8);
    let mut out = [0.0f64; 7];
    assert!(matches!(
        modem.encode_into(0, &[0.0; 8], &mut out, &mut scratch),
        Err(latticode::CodecError::LengthMismatch {
            expected: 8,
            got: 7
        })
    ));
    let mut coords = [0i64; 9];
    assert!(matches!(
        modem.decode_into(1.0, &[0.0; 8], &[0.0; 8], &mut coords, &mut scratch),
        Err(latticode::CodecError::LengthMismatch {
            expected: 8,
            got: 9
        })
    ));
}

/// The batch decode path is bit-identical to the per-vector path: same
/// coordinates, same messages, on the same noisy inputs. The batch method
/// exists for throughput, never for a different answer.
#[test]
fn batch_decode_matches_per_vector() {
    let modem = modem_m2();
    let mut scratch = ModemScratch::new(8);
    let mut stream = DitherStream::new(0xBA7C, 0).unwrap();
    let mut rng = Channel::new(0x0B47_C001);

    let count = 16usize;
    let dim = 8usize;
    let mut messages = vec![0u128; count];
    let mut dithers = vec![0.0f64; count * dim];
    let mut received = vec![0.0f64; count * dim];
    let mut x = [0.0f64; 8];

    for v in 0..count {
        let message = u128::from(rng.below(256));
        messages[v] = message;
        let d = &mut dithers[v * dim..v * dim + dim];
        modem.dither_into(&mut stream, d, &mut scratch).unwrap();
        modem.encode_into(message, d, &mut x, &mut scratch).unwrap();
        for (slot, &tx) in received[v * dim..v * dim + dim].iter_mut().zip(&x) {
            *slot = tx + 0.20 * rng.normal();
        }
    }

    let snr = 0.286_740_306_601_217_13 / (0.20 * 0.20);

    // Per-vector reference.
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

    // Batch.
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

    assert_eq!(batch_coords, ref_coords, "batch coordinates differ");
    assert_eq!(batch_messages, ref_messages, "batch messages differ");
}

/// A batch of many vectors is one dispatch into the engine's batch kernel,
/// not one per vector: the modem routes through `nearest_batch`. Observed
/// through the `internals` dispatch counter.
#[cfg(feature = "internals")]
#[test]
fn batch_decode_reports_one_dispatch() {
    use latticode::modem::internals::{dispatch_count, reset_dispatch_count};

    let modem = modem_m2();
    let mut scratch = ModemScratch::new(8);
    let dim = 8usize;
    // At least the engine's dispatch crossover (8 vectors).
    let count = 16usize;
    let received = vec![0.1f64; count * dim];
    let dithers = vec![0.0f64; count * dim];
    let mut coords = vec![0i64; count * dim];
    let mut messages = vec![0u128; count];

    reset_dispatch_count();
    modem
        .decode_batch_into(
            50.0,
            &received,
            &dithers,
            &mut coords,
            &mut messages,
            &mut scratch,
        )
        .unwrap();
    assert_eq!(
        dispatch_count(),
        1,
        "one batch call must be exactly one dispatch"
    );

    // A second batch is a second dispatch; per-vector decodes add none.
    let mut one_coords = [0i64; 8];
    for _ in 0..count {
        modem
            .decode_into(
                50.0,
                &received[..dim],
                &dithers[..dim],
                &mut one_coords,
                &mut scratch,
            )
            .unwrap();
    }
    assert_eq!(
        dispatch_count(),
        1,
        "per-vector decodes must not dispatch the batch kernel"
    );
}

/// The Construction A fine lattice drives the modem end to end: `E_8` built
/// from the `[8,4,4]` extended Hamming code, through the engine's
/// `CodeMembership` seam, round-trips every message on a quiet channel.
#[test]
fn construction_a_modem_round_trips() {
    use lattice_engine::ConstructionA;
    use latticode::{BinaryCode, LatticeA};

    let lattice = LatticeA::new(
        BinaryCode::extended_hamming(3)
            .unwrap()
            .with_strategy_exhaustive()
            .unwrap(),
    )
    .unwrap();
    let generator = lattice.real_generator();
    let modem: VoronoiCodec<ConstructionA<BinaryCode>> =
        VoronoiCodec::self_similar(lattice.quantizer().clone(), &generator, 2).unwrap();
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
