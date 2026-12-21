//! Criterion benchmarks for public `latticode` operations.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use lattica_engine::{CodeMembership, Quantizer, Scratch};
use latticode::{
    BinaryCode, ConstellationC, DitherStream, LatticeA, LatticeB, LatticeD, ModemScratch,
    VoronoiCodec,
};

fn bench_binary_code(c: &mut Criterion) {
    let mut group = c.benchmark_group("binary_code");

    let ext3_syndrome = BinaryCode::extended_hamming(3).unwrap();
    let ext3_exhaustive = ext3_syndrome.clone().with_strategy_exhaustive().unwrap();
    let ext4_syndrome = BinaryCode::extended_hamming(4).unwrap();
    let spc16 = BinaryCode::single_parity_check(16).unwrap();
    let rm25 = BinaryCode::reed_muller(2, 5).unwrap();
    let rm25_exhaustive = rm25.clone().with_strategy_exhaustive().unwrap();
    let rm14 = BinaryCode::reed_muller(1, 4).unwrap();
    let rm18 = BinaryCode::reed_muller(1, 8).unwrap();

    let message = [0b1011u64];
    let mut codeword = vec![0u32; ext3_syndrome.length()];
    ext3_syndrome.encode_into(&message, &mut codeword).unwrap();
    let costs_8: Vec<f64> = (0..16)
        .map(|i| f64::from((i * 7 + 3) % 13) / 16.0)
        .collect();
    let costs_16: Vec<f64> = (0..32)
        .map(|i| f64::from((i * 5 + 1) % 11) / 16.0)
        .collect();
    let costs_32: Vec<f64> = (0..64)
        .map(|i| f64::from((i * 3 + 2) % 11) / 16.0)
        .collect();
    let costs_256: Vec<f64> = (0..512)
        .map(|i| f64::from((i * 7 + 5) % 13) / 16.0)
        .collect();
    let mut decoded_8 = vec![0u32; 8];
    let mut decoded_16 = vec![0u32; 16];
    let mut decoded_32 = vec![0u32; 32];
    let mut decoded_256 = vec![0u32; 256];
    let mut msg_out = [0u64; 1];

    group.bench_function("encode_ext_hamming_3", |b| {
        b.iter(|| {
            ext3_syndrome
                .encode_into(black_box(&message), black_box(&mut codeword))
                .unwrap();
        });
    });

    group.bench_function("contains_ext_hamming_3", |b| {
        b.iter(|| black_box(ext3_syndrome.contains(black_box(&codeword))));
    });

    group.bench_function("decode_exhaustive_ext_hamming_3", |b| {
        b.iter(|| {
            ext3_exhaustive
                .decode_costs(black_box(&costs_8), black_box(&mut decoded_8))
                .unwrap();
        });
    });

    group.bench_function("decode_syndrome_ext_hamming_3", |b| {
        b.iter(|| {
            ext3_syndrome
                .decode_costs(black_box(&costs_8), black_box(&mut decoded_8))
                .unwrap();
        });
    });

    group.bench_function("decode_syndrome_ext_hamming_4", |b| {
        b.iter(|| {
            ext4_syndrome
                .decode_costs(black_box(&costs_16), black_box(&mut decoded_16))
                .unwrap();
        });
    });

    group.bench_function("decode_wagner_spc_16", |b| {
        b.iter(|| {
            spc16
                .decode_costs(black_box(&costs_16), black_box(&mut decoded_16))
                .unwrap();
        });
    });

    // `BinaryCode::reed_muller(2, 5)` defaults to `Strategy::Plotkin`.
    group.bench_function("decode_plotkin_rm2_5", |b| {
        b.iter(|| {
            rm25.decode_costs(black_box(&costs_32), black_box(&mut decoded_32))
                .unwrap();
        });
    });

    group.bench_function("decode_exhaustive_rm2_5", |b| {
        b.iter(|| {
            rm25_exhaustive
                .decode_costs(black_box(&costs_32), black_box(&mut decoded_32))
                .unwrap();
        });
    });

    group.bench_function("decode_rm1_4", |b| {
        b.iter(|| {
            rm14.decode_costs(black_box(&costs_16), black_box(&mut decoded_16))
                .unwrap();
        });
    });

    group.bench_function("decode_rm1_8", |b| {
        b.iter(|| {
            rm18.decode_costs(black_box(&costs_256), black_box(&mut decoded_256))
                .unwrap();
        });
    });

    group.bench_function("decode_message_ext_hamming_3", |b| {
        b.iter(|| {
            ext3_syndrome
                .decode_message_into(black_box(&codeword), black_box(&mut msg_out))
                .unwrap();
        });
    });

    group.finish();
}

fn bench_constructions(c: &mut Criterion) {
    let mut group = c.benchmark_group("constructions");

    let bw16_b = LatticeB::new(BinaryCode::reed_muller(1, 4).unwrap()).unwrap();
    let h24_b = LatticeB::new(BinaryCode::extended_golay24().unwrap()).unwrap();
    let rm14 = BinaryCode::reed_muller(1, 4).unwrap();
    let rm34 = BinaryCode::reed_muller(3, 4).unwrap();
    let bw16_c = ConstellationC::new(vec![rm14.clone(), rm34.clone()]).unwrap();
    let bw16_d = LatticeD::new(vec![rm14, rm34]).unwrap();
    let bw32_d = LatticeD::new(vec![
        BinaryCode::reed_muller(0, 5).unwrap(),
        BinaryCode::reed_muller(2, 5).unwrap(),
        BinaryCode::reed_muller(4, 5).unwrap(),
    ])
    .unwrap();

    let target_16 = [
        0.35, -0.42, 1.15, -0.88, 0.12, 0.67, -1.25, 0.44, -0.19, 0.78, -0.53, 1.02, 0.31, -0.95,
        0.58, -0.14,
    ];
    let target_24: Vec<f64> = (0..24)
        .map(|i| f64::from((i * 7 + 2) % 19) / 10.0 - 0.9)
        .collect();
    let target_32: Vec<f64> = (0..32)
        .map(|i| f64::from((i * 5 + 3) % 23) / 10.0 - 1.1)
        .collect();

    let mut scratch_16 = Scratch::new(16);
    let mut scratch_24 = Scratch::new(24);
    let mut scratch_32 = Scratch::new(32);
    let mut out_16 = [0i64; 16];
    let mut out_24 = [0i64; 24];
    let mut out_32 = [0i64; 32];

    group.bench_function("lattice_b_bw16_nearest", |b| {
        b.iter(|| {
            bw16_b
                .nearest(
                    black_box(&target_16),
                    black_box(&mut out_16),
                    &mut scratch_16,
                )
                .unwrap();
        });
    });

    group.bench_function("lattice_b_h24_nearest", |b| {
        b.iter(|| {
            h24_b
                .nearest(
                    black_box(&target_24),
                    black_box(&mut out_24),
                    &mut scratch_24,
                )
                .unwrap();
        });
    });

    group.bench_function("constellation_c_bw16_msd", |b| {
        b.iter(|| {
            bw16_c
                .nearest(
                    black_box(&target_16),
                    black_box(&mut out_16),
                    &mut scratch_16,
                )
                .unwrap();
        });
    });

    group.bench_function("lattice_d_bw16_msd", |b| {
        b.iter(|| {
            bw16_d
                .nearest(
                    black_box(&target_16),
                    black_box(&mut out_16),
                    &mut scratch_16,
                )
                .unwrap();
        });
    });

    group.bench_function("lattice_d_bw32_msd", |b| {
        b.iter(|| {
            bw32_d
                .nearest(
                    black_box(&target_32),
                    black_box(&mut out_32),
                    &mut scratch_32,
                )
                .unwrap();
        });
    });

    group.finish();
}

fn bench_modem_scalar(c: &mut Criterion) {
    let mut group = c.benchmark_group("voronoi_modem_scalar");

    let e8_modem = VoronoiCodec::e8(4).unwrap();
    let a_e8 = LatticeA::new(
        BinaryCode::extended_hamming(3)
            .unwrap()
            .with_strategy_exhaustive()
            .unwrap(),
    )
    .unwrap();
    let ca_modem = VoronoiCodec::from_lattice_a(a_e8, 4).unwrap();
    let bw16 = LatticeB::new(BinaryCode::reed_muller(1, 4).unwrap()).unwrap();
    let bw16_modem = VoronoiCodec::from_lattice_b(bw16, 4).unwrap();

    let mut scratch = ModemScratch::new(8);
    let mut stream = DitherStream::new(0xBEEF_0001, 0).unwrap();
    let mut dither = [0.0f64; 8];
    let mut tx = [0.0f64; 8];
    let mut coords = [0i64; 8];
    e8_modem
        .dither_into(&mut stream, &mut dither, &mut scratch)
        .unwrap();
    e8_modem
        .encode_into(42, &dither, &mut tx, &mut scratch)
        .unwrap();

    group.bench_function("e8_dither_encode_decode", |b| {
        b.iter(|| {
            e8_modem
                .dither_into(&mut stream, black_box(&mut dither), &mut scratch)
                .unwrap();
            e8_modem
                .encode_into(42, black_box(&dither), black_box(&mut tx), &mut scratch)
                .unwrap();
            black_box(
                e8_modem
                    .decode_into(
                        50.0,
                        black_box(&tx),
                        black_box(&dither),
                        black_box(&mut coords),
                        &mut scratch,
                    )
                    .unwrap(),
            )
        });
    });

    ca_modem
        .dither_into(&mut stream, &mut dither, &mut scratch)
        .unwrap();
    ca_modem
        .encode_into(42, &dither, &mut tx, &mut scratch)
        .unwrap();

    group.bench_function("construction_a_e8_encode_decode", |b| {
        b.iter(|| {
            ca_modem
                .encode_into(42, black_box(&dither), black_box(&mut tx), &mut scratch)
                .unwrap();
            black_box(
                ca_modem
                    .decode_into(
                        50.0,
                        black_box(&tx),
                        black_box(&dither),
                        black_box(&mut coords),
                        &mut scratch,
                    )
                    .unwrap(),
            )
        });
    });

    bench_bw16_modem_scalar(&mut group, &bw16_modem, &mut stream);

    group.finish();
}

fn bench_bw16_modem_scalar(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    bw16_modem: &VoronoiCodec<LatticeB>,
    stream: &mut DitherStream,
) {
    let mut scratch_16 = ModemScratch::new(16);
    let mut dither_16 = [0.0f64; 16];
    let mut tx_16 = [0.0f64; 16];
    let mut coords_16 = [0i64; 16];
    bw16_modem
        .dither_into(stream, &mut dither_16, &mut scratch_16)
        .unwrap();
    bw16_modem
        .encode_into(42, &dither_16, &mut tx_16, &mut scratch_16)
        .unwrap();

    group.bench_function("construction_b_bw16_encode_decode", |b| {
        b.iter(|| {
            bw16_modem
                .encode_into(
                    42,
                    black_box(&dither_16),
                    black_box(&mut tx_16),
                    &mut scratch_16,
                )
                .unwrap();
            black_box(
                bw16_modem
                    .decode_into(
                        50.0,
                        black_box(&tx_16),
                        black_box(&dither_16),
                        black_box(&mut coords_16),
                        &mut scratch_16,
                    )
                    .unwrap(),
            )
        });
    });
}

fn bench_modem_batch(c: &mut Criterion) {
    let mut group = c.benchmark_group("voronoi_modem_batch");

    let e8_modem = VoronoiCodec::e8(4).unwrap();
    let zn_modem = VoronoiCodec::zn(8, 4).unwrap();
    let mut scratch = ModemScratch::new(8);
    let mut stream = DitherStream::new(0xBEEF_0002, 0).unwrap();

    for count in [8usize, 16, 64] {
        let dim = 8usize;
        let mut received = vec![0.0f64; count * dim];
        let mut dithers = vec![0.0f64; count * dim];
        let mut out_coords = vec![0i64; count * dim];
        let mut messages = vec![0u128; count];
        for v in 0..count {
            let d = &mut dithers[v * dim..(v + 1) * dim];
            e8_modem.dither_into(&mut stream, d, &mut scratch).unwrap();
            e8_modem
                .encode_into(
                    u128::try_from(v).unwrap(),
                    d,
                    &mut received[v * dim..(v + 1) * dim],
                    &mut scratch,
                )
                .unwrap();
        }
        group.throughput(Throughput::Elements(u64::try_from(count).unwrap()));
        group.bench_with_input(
            BenchmarkId::new("e8_batch_decode", count),
            &count,
            |b, _| {
                b.iter(|| {
                    e8_modem
                        .decode_batch_into(
                            50.0,
                            black_box(&received),
                            black_box(&dithers),
                            black_box(&mut out_coords),
                            black_box(&mut messages),
                            &mut scratch,
                        )
                        .unwrap();
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("zn8_batch_decode", count),
            &count,
            |b, _| {
                b.iter(|| {
                    zn_modem
                        .decode_batch_into(
                            50.0,
                            black_box(&received),
                            black_box(&dithers),
                            black_box(&mut out_coords),
                            black_box(&mut messages),
                            &mut scratch,
                        )
                        .unwrap();
                });
            },
        );
    }

    group.finish();
}

#[cfg(feature = "ldlc")]
fn bench_ldlc(c: &mut Criterion) {
    use latticode::ldlc::{LdlcModem, Schedule, TriangularLdlc, WeightProfile};

    let mut group = c.benchmark_group("ldlc");
    let tri = TriangularLdlc::seeded(100, 5, &WeightProfile::OneAndInvSqrtD, 0x4245_4E43).unwrap();
    let modem = LdlcModem::with_pinned_tail(tri.clone(), 4, 4).unwrap();
    let dec = modem.decoder(Schedule::Layered, 20).unwrap();
    let mut ws = dec.workspace().unwrap();
    let mut scratch = modem.scratch();
    let mut stream = DitherStream::new(0x4245_4E44, 0).unwrap();

    let mut b_vec = [0_i64; 100];
    for (i, slot) in b_vec[..96].iter_mut().enumerate() {
        *slot = i64::try_from(i % 4).unwrap();
    }
    let mut x_out = [0.0_f64; 100];
    let mut dither = [0.0_f64; 100];
    let mut tx = [0.0_f64; 100];
    let mut out_syms = [0_i64; 100];
    let mut round_b = [0_i64; 100];
    tri.encode_lattice_into(&b_vec, &mut x_out).unwrap();
    modem
        .dither_into(&mut stream, &mut dither, &mut scratch)
        .unwrap();
    modem
        .encode_dithered_into(&b_vec, &dither, &mut tx, &mut scratch)
        .unwrap();

    group.bench_function("tri_encode_n100_d5", |b| {
        b.iter(|| {
            tri.encode_lattice_into(black_box(&b_vec), black_box(&mut x_out))
                .unwrap();
        });
    });

    group.bench_function("round_integers_n100_d5", |b| {
        b.iter(|| {
            tri.as_lattice()
                .round_integers_into(black_box(&x_out), black_box(&mut round_b))
                .unwrap();
        });
    });

    group.bench_function("modem_dither_encode_n100_d5", |b| {
        b.iter(|| {
            modem
                .dither_into(&mut stream, black_box(&mut dither), &mut scratch)
                .unwrap();
            modem
                .encode_dithered_into(
                    black_box(&b_vec),
                    black_box(&dither),
                    black_box(&mut tx),
                    &mut scratch,
                )
                .unwrap();
        });
    });

    group.bench_function("decode_bp_n100_d5", |b| {
        b.iter(|| {
            black_box(
                modem
                    .decode_dithered_into(
                        &dec,
                        black_box(&tx),
                        black_box(&dither),
                        0.008,
                        true,
                        &mut ws,
                        black_box(&mut out_syms),
                        &mut scratch,
                    )
                    .unwrap(),
            );
        });
    });

    group.finish();
}

#[cfg(feature = "ldlc")]
criterion_group!(
    benches,
    bench_binary_code,
    bench_constructions,
    bench_modem_scalar,
    bench_modem_batch,
    bench_ldlc
);
#[cfg(not(feature = "ldlc"))]
criterion_group!(
    benches,
    bench_binary_code,
    bench_constructions,
    bench_modem_scalar,
    bench_modem_batch
);
criterion_main!(benches);
