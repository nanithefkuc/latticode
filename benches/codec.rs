//! Criterion benchmarks for public `latticode` operations.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use lattica_engine::CodeMembership;
use latticode::{BinaryCode, DitherStream, LatticeA, ModemScratch, VoronoiCodec};

fn bench_binary_code(c: &mut Criterion) {
    let mut group = c.benchmark_group("binary_code");

    let ext3_syndrome = BinaryCode::extended_hamming(3).unwrap();
    let ext3_exhaustive = ext3_syndrome.clone().with_strategy_exhaustive().unwrap();
    let ext4_syndrome = BinaryCode::extended_hamming(4).unwrap();

    let message = [0b1011u64];
    let mut codeword = vec![0u32; ext3_syndrome.length()];
    ext3_syndrome.encode_into(&message, &mut codeword).unwrap();
    let costs_8: Vec<f64> = (0..16)
        .map(|i| f64::from((i * 7 + 3) % 13) / 16.0)
        .collect();
    let costs_16: Vec<f64> = (0..32)
        .map(|i| f64::from((i * 5 + 1) % 11) / 16.0)
        .collect();
    let mut decoded_8 = vec![0u32; 8];
    let mut decoded_16 = vec![0u32; 16];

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

    group.finish();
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

criterion_group!(
    benches,
    bench_binary_code,
    bench_modem_scalar,
    bench_modem_batch
);
criterion_main!(benches);
