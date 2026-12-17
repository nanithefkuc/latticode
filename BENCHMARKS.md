# Benchmarks

Codec latency, throughput, and AWGN shaping/coding gate results for `latticode`.

## How to Read These Results

- **Direction:** Lower `ns/op` and word-error counts are better; higher
  `Kelem/s` and shaping/coding gains (`dB`) are better.
- **Public-only scope (`B5`):** Only public API benchmarks (`benches/codec.rs`)
  and release gates (`examples/`) belong here.
- **Hardware scope (`B3`):** Measurements below were recorded natively on the
  AVX2-class `v3GfniCrypto` compute node. Results on an AVX-512 (`v4x`) node
  are pending and are not extrapolated here.

## Hosts & Provenance

| Host | Microarchitecture / CPU | Native Tier | OS / Kernel | Rust | Features & Revision |
| --- | --- | --- | --- | --- | --- |
| Primary compute node | Alder Lake (`12th Gen Intel(R) Core(TM) i7-12700K`) | `v3GfniCrypto` (AVX2 + GFNI) | `Linux 7.2.6-1-cachyos` | `rustc 1.100.1` | `simd, ldlc` (`--all-features`), `latticode 0.1.0` |

Reproduce the Criterion microbenchmarks on a dedicated pinned core (`B2`):

```sh
etale-bench --cwd <repo> --label "latticode-codec" -- cargo bench --bench codec --all-features -- --noplot
```

Reproduce the end-to-end shaping gain and AWGN decoding release gates:

```sh
just validate gate
# expands to:
cargo run --release --example e8_modem
cargo run --release --example construction_a_awgn
```

## Binary Code Families (`benches/codec.rs`)

| Benchmark | Block & Strategy | Median (`ns/op`) |
| --- | --- | ---: |
| `encode_ext_hamming_3` | `[8, 4, 4]` extended Hamming encode | 15.56 |
| `contains_ext_hamming_3` | `[8, 4, 4]` membership check | 18.35 |
| `decode_exhaustive_ext_hamming_3` | `[8, 4, 4]` exhaustive ML decode | 144.05 |
| `decode_syndrome_ext_hamming_3` | `[8, 4, 4]` bounded-distance syndrome decode | 16.58 |
| `decode_syndrome_ext_hamming_4` | `[16, 11, 4]` bounded-distance syndrome decode | 32.55 |
| `decode_wagner_spc_16` | `[16, 15, 2]` single-parity-check Wagner ML decode | 37.17 |
| `decode_plotkin_rm2_5` | `RM(2, 5)` (`[32, 16, 8]`) recursive Plotkin decode | 1,618,400 |
| `decode_message_ext_hamming_3` | `[8, 4, 4]` systematic/RREF message extraction | 37.70 |

## Higher Lattice & Constellation Constructions (`benches/codec.rs`)

| Benchmark | Construction & Geometry | Median (`ns/op`) |
| --- | --- | ---: |
| `lattice_b_bw16_nearest` | `LatticeB(RM(1, 4))` (`BW_16`, `dim = 16`, Gray/Wagner ML) | 2,000 |
| `lattice_b_h24_nearest` | `LatticeB(Golay_24)` (`H_24`, `dim = 24`, Gray/Wagner ML) | 216,650 |
| `constellation_c_bw16_msd` | `ConstellationC([RM(1, 4), RM(3, 4)])` (`BW_16`, `dim = 16`, MSD) | 1,097 |
| `lattice_d_bw16_msd` | `LatticeD([RM(1, 4), RM(3, 4)])` (`BW_16`, `dim = 16`, MSD) | 1,223 |
| `lattice_d_bw32_msd` | `LatticeD([RM(0, 5), RM(2, 5), RM(4, 5)])` (`BW_32`, `dim = 32`, MSD) | 1,615,800 |

## Voronoi Modem Scalar & Batch (`benches/codec.rs`)

### Scalar Dither / Encode / Decode (`M = 4`)

| Benchmark | Fine Lattice & Dimension | Median (`ns/op`) |
| --- | --- | ---: |
| `e8_dither_encode_decode` | `VoronoiCodec::e8(4)` (`dim = 8`, includes `dither_into`) | 2,423 |
| `construction_a_e8_encode_decode` | `VoronoiCodec::from_lattice_a` over `A([8, 4, 4])` (`dim = 8`) | 1,874 |
| `construction_b_bw16_encode_decode` | `VoronoiCodec::from_lattice_b` over `BW_16` (`dim = 16`) | 10,469 |

### Batched `decode_batch_into` (`dim = 8`, `M = 4`)

| Lattice | Batch Vectors | Median (`ns/op`) | Throughput (`Kelem/s`) |
| --- | ---: | ---: | ---: |
| `E_8` (`VoronoiCodec::e8(4)`) | 8 | 12,525 | 638.7 |
| `Z^8` (`VoronoiCodec::zn(8, 4)`) | 8 | 6,622 | 1,208.0 |
| `E_8` (`VoronoiCodec::e8(4)`) | 16 | 28,323 | 564.9 |
| `Z^8` (`VoronoiCodec::zn(8, 4)`) | 16 | 13,803 | 1,159.2 |
| `E_8` (`VoronoiCodec::e8(4)`) | 64 | 116,530 | 549.2 |
| `Z^8` (`VoronoiCodec::zn(8, 4)`) | 64 | 56,677 | 1,129.2 |

## Sparse-Graph LDLC (`ldlc` feature, `benches/codec.rs`)

| Benchmark | Operation & Geometry | Median (`ns/op`) |
| --- | --- | ---: |
| `tri_encode_n100_d5` | `TriangularLdlc::encode_lattice_into` (`n = 100`, `d = 5`, unit lower-triangular `OneAndInvSqrtD`) | 503.36 |
| `modem_dither_encode_n100_d5` | `LdlcModem::dither_into` + `encode_dithered_into` (`n = 100`, `d = 5`, `M = 4`, `tail = 4`) | 1,755 |
| `decode_bp_n100_d5` | `LdlcModem::decode_dithered_into` (`n = 100`, `d = 5`, `M = 4`, `tail = 4`, Layered MMSE GM-BP, 20 iters, `sigma^2 = 0.008`) | 784,160 |

## Shaping & AWGN Release Gates (`just validate gate`)

- `examples/e8_modem` (`E_8 / 4·E_8`, 400,000 shaping samples): measured `0.6503` dB (`± 0.0015` dB) vs `0.6539` dB published; MMSE decoding yields `4 / 20,000` word errors at `sigma = 0.15` (`17.08` dB SNR).
- `examples/construction_a_awgn` (`M = 4`, 300,000 samples for `Z^8`/`E_8`, 150,000 for `BW_16`): measured cube `0.0001` dB (`Z^8`), `0.6543` dB (`E_8` Construction A, `+0.6541 ± 0.0031` dB over cube), and `0.8618` dB (`BW_16` vs `0.8640` dB published); nominal coding gains `0.0000` dB (`Z^8`), `3.0103` dB (`E_8`), `4.5154` dB (`BW_16`).

## Unstable Cells

None. All 25 Criterion cases reported tight confidence intervals under exclusive core lock (`RM(2, 5)` Plotkin and `BW_32` MSD exceeded Criterion's default 5.0 s collection window with 5,050 iterations over ~8.2 s; `ldlc/decode_bp_n100_d5` collected 100 samples of 10,000 iterations in ~8.0 s).

## Competitors & Baselines (`B4`)

- **Non-copyleft Rust competitors:** *No direct non-copyleft Rust competitor found*
  combining GF(2) Construction A–D lattice lifts, exact Erez–Zamir
  self-similar Voronoi modulation, frozen deterministic dithering, exact
  rational/integer coset recovery over `Z^n`, `D_n`, `E_8`, `BW_16`, and `H_24`,
  and sparse-graph LDLCs (`ldlc`).
- Lower-layer external references and copyleft baselines (for integer lattice
  reduction and short-vector enumeration) live upstream in `lattica` and
  `lattica-engine`; no copyleft dependency or baseline code enters `latticode` (`U5`).

## Caveats & Measurement Details

- Criterion runs used default 3.0 s warmup and 100 samples under `etale-bench`
  exclusive core lock pinned to an isolated core (`taskset -c "$ETALE_CORE"`).
- Note that `constructions/lattice_d_bw32_msd` includes stage-1 recursive
  soft Plotkin decoding of `RM(2, 5)` (`1.6184` ms standalone), which dominates
  its ~1.62 ms MSD latency.
- Historical pre-restructure prototype notes were superseded by this
  post-restructure native campaign (`B1`).
