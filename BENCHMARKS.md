# Benchmarks

Codec latency, throughput, and AWGN shaping/coding gate results for `latticode`.

## How to Read These Results

- **Host order:** `Alder Lake / Willow Cove` (`-` means not measured).
- **Direction:** Lower `ns/op` and word-error counts are better; higher
  `Kelem/s` and shaping/coding gains (`dB`) are better.
- **Public-only scope (`B5`):** Only public API benchmarks (`benches/codec.rs`)
  and release gates (`examples/`) belong here.
- **Hardware scope (`B3`):** Measurements below were recorded natively on the
  AVX2+GFNI (`v3GfniCrypto`) desktop node and the AVX-512+GFNI (`v4x`) mobile
  node. ARM64/NEON/SVE2 measurements are not reported here.

## Hosts & Provenance

| Host | Microarchitecture / CPU | Native Tier | OS / Kernel | Rust | Features & Revision |
| --- | --- | --- | --- | --- | --- |
| Primary compute node | Alder Lake (`12th Gen Intel(R) Core(TM) i7-12700K`) | `v3GfniCrypto` (AVX2 + GFNI) | `Linux 7.2.6-1-cachyos` | `rustc 1.100.1` | `simd, ldlc` (`--all-features`), `latticode 0.1.0` |
| Secondary compute node | Willow Cove (`11th Gen Intel(R) Core(TM) i5-1135G7`) | `v4x` (AVX-512 + GFNI) | `Linux 7.2.7-arch1-1` | `rustc 1.100.1` | `simd, ldlc` (`--all-features`), `latticode 0.1.0` |

Resolved dependency versions for this campaign: `lattica 1.3.0`,
`lattica-engine 0.1.0`, `gfm 2.3.0`, `fgraph 0.1.1`, `bp-engine 0.1.1`.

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
| `encode_ext_hamming_3` | `[8, 4, 4]` extended Hamming encode | 15.7 / 33.6 |
| `contains_ext_hamming_3` | `[8, 4, 4]` membership check | 22.1 / 43.2 |
| `decode_exhaustive_ext_hamming_3` | `[8, 4, 4]` exhaustive ML decode | 144.0 / 408.5 |
| `decode_syndrome_ext_hamming_3` | `[8, 4, 4]` bounded-distance syndrome decode | 13.8 / 30.3 |
| `decode_syndrome_ext_hamming_4` | `[16, 11, 4]` bounded-distance syndrome decode | 24.6 / 50.1[^wc-eh4] |
| `decode_wagner_spc_16` | `[16, 15, 2]` single-parity-check Wagner ML decode | 36.0 / 56.4 |
| `decode_plotkin_rm2_5` | `RM(2, 5)` (`[32, 16, 8]`) default Plotkin decode | 156.5 / 305.3 |
| `decode_exhaustive_rm2_5` | `RM(2, 5)` (`[32, 16, 8]`) explicit exhaustive ML decode | 1,638,724 / 4,113,182 |
| `decode_rm1_4` | `RM(1, 4)` (`[16, 5, 8]`) exact FWHT ML decode | 74.3 / 158.1 |
| `decode_rm1_8` | `RM(1, 8)` (`[256, 9, 128]`) exact FWHT ML decode | 1,294.8 / 2,241.9 |
| `decode_message_ext_hamming_3` | `[8, 4, 4]` systematic/RREF message extraction | 38.2 / 70.6 |

## Higher Lattice & Constellation Constructions (`benches/codec.rs`)

| Benchmark | Construction & Geometry | Median (`ns/op`) |
| --- | --- | ---: |
| `lattice_b_bw16_nearest` | `LatticeB(RM(1, 4))` (`BW_16`, `dim = 16`, fused Gray/Wagner ML) | 1,040.3 / 2,151.2 |
| `lattice_b_h24_nearest` | `LatticeB(Golay_24)` (`H_24`, `dim = 24`, fused Gray/Wagner ML) | 106,083 / 203,275 |
| `constellation_c_bw16_msd` | `ConstellationC([RM(1, 4), RM(3, 4)])` (`BW_16`, `dim = 16`, MSD) | 513.9 / 1,013.9 |
| `lattice_d_bw16_msd` | `LatticeD([RM(1, 4), RM(3, 4)])` (`BW_16`, `dim = 16`, MSD) | 627.0 / 1,215.0 |
| `lattice_d_bw32_msd` | `LatticeD([RM(0, 5), RM(2, 5), RM(4, 5)])` (`BW_32`, `dim = 32`, MSD) | 1,873.9 / 3,665.2 |

## Voronoi Modem Scalar & Batch (`benches/codec.rs`)

### Scalar Dither / Encode / Decode (`M = 4`)

| Benchmark | Fine Lattice & Dimension | Median (`ns/op`) |
| --- | --- | ---: |
| `e8_dither_encode_decode` | `VoronoiCodec::e8(4)` (`dim = 8`, includes `dither_into`) | 608.7 / 1,113.7 |
| `construction_a_e8_encode_decode` | `VoronoiCodec::from_lattice_a` over `A([8, 4, 4])` (`dim = 8`) | 1,763.3[^al-ca] / 3,986.3 |
| `construction_b_bw16_encode_decode` | `VoronoiCodec::from_lattice_b` over `BW_16` (`dim = 16`) | 7,102.8 / 13,958.2 |

### Batched `decode_batch_into` (`dim = 8`, `M = 4`)

| Lattice | Batch Vectors | Median (`ns/op`) | Throughput (`Kelem/s`) |
| --- | ---: | ---: | ---: |
| `E_8` (`VoronoiCodec::e8(4)`) | 8 | 916.6 / 1,759.0 | 8,727.5 / 4,548.0 |
| `Z^8` (`VoronoiCodec::zn(8, 4)`) | 8 | 468.8 / 910.8 | 17,065.2 / 8,783.1 |
| `E_8` (`VoronoiCodec::e8(4)`) | 16 | 1,799.4 / 3,550.2 | 8,892.0 / 4,506.8 |
| `Z^8` (`VoronoiCodec::zn(8, 4)`) | 16 | 940.8 / 1,835.2 | 17,007.0 / 8,718.4 |
| `E_8` (`VoronoiCodec::e8(4)`) | 64 | 7,214.9 / 14,091.9 | 8,870.5 / 4,541.6 |
| `Z^8` (`VoronoiCodec::zn(8, 4)`) | 64 | 3,696.8 / 7,192.1 | 17,312.1 / 8,898.6 |

## Sparse-Graph LDLC (`ldlc` feature, `benches/codec.rs`)

| Benchmark | Operation & Geometry | Median (`ns/op`) |
| --- | --- | ---: |
| `tri_encode_n100_d5` | `TriangularLdlc::encode_lattice_into` (`n = 100`, `d = 5`, unit lower-triangular `OneAndInvSqrtD`) | 497.9 / 953.0 |
| `round_integers_n100_d5` | `LdlcLattice::round_integers_into` (`n = 100`, `d = 5`, single-pass staged) | 591.5 / 1,067.4 |
| `modem_dither_encode_n100_d5` | `LdlcModem::dither_into` + `encode_dithered_into` (`n = 100`, `d = 5`, `M = 4`, `tail = 4`) | 1,802.9[^al-ldlc] / 3,290.2 |
| `decode_bp_n100_d5` | `LdlcModem::decode_dithered_into` (`n = 100`, `d = 5`, `M = 4`, `tail = 4`, Layered MMSE GM-BP, 20 iters, `sigma^2 = 0.008`) | 758,718 / 1,526,728 |

## Shaping & AWGN Release Gates (`just validate gate`)

Outputs matched bit-identically across both compute nodes:

- `examples/e8_modem` (`E_8 / 4·E_8`, 400,000 shaping samples): measured `0.6503` dB (`± 0.0015` dB) vs `0.6539` dB published; MMSE decoding yields `4 / 20,000` word errors at `sigma = 0.15` (`17.08` dB SNR).
- `examples/construction_a_awgn` (`M = 4`, 300,000 samples for `Z^8`/`E_8`, 150,000 for `BW_16`): measured cube `0.0001` dB (`Z^8`), `0.6543` dB (`E_8` Construction A, `+0.6541 ± 0.0031` dB over cube), and `0.8618` dB (`BW_16` vs `0.8640` dB published); nominal coding gains `0.0000` dB (`Z^8`), `3.0103` dB (`E_8`), `4.5154` dB (`BW_16`).

## Unstable Cells

Cells with >5% drift between the two interleaved ABBA rounds of the same binary:

| Benchmark | Host | Round 1 (`ns/op`) | Round 2 (`ns/op`) | Drift |
| --- | --- | ---: | ---: | ---: |
| `binary_code/decode_syndrome_ext_hamming_4` | Willow Cove | 57.3 | 42.9 | 28.7% |
| `voronoi_modem_scalar/construction_a_e8_encode_decode` | Alder Lake | 1,712.8 | 1,813.8 | 5.7% |

On Willow Cove, three additional cells drifted >5% in the initial 40-sample
pass and stabilized to <1% drift in a 60-sample ABBA recheck
(`decode_rm1_4`: 0.5%, `decode_wagner_spc_16`: 0.8%, `zn8_batch_decode/64`:
0.7%); the main tables report those recheck medians. `lattice_b_h24_nearest`
was stable for the current revision on Willow Cove (204,671 / 201,879 ns) and
bimodal only on the prior revision baseline (380,820 / 433,626 ns).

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

- All 29 benchmarks ran in paired interleaved ABBA sessions (`base1`, `cand1`,
  `cand2`, `base2`) with `setarch -R` under `etale-bench` exclusive core lock
  pinned to `ETALE_CORE` (`--warm-up-time 1 --measurement-time 1.5 --sample-size 40 --noplot`;
  the 5-cell Willow Cove recheck used `--warm-up-time 1.5 --measurement-time 2.5 --sample-size 60`).
- Earlier revisions of this file recorded `decode_plotkin_rm2_5` while
  `BinaryCode::reed_muller(2, 5)` inadvertently defaulted to
  `Strategy::Exhaustive`. `RM(2, 5)` now defaults to `Strategy::Plotkin`, which
  also updates stage-1 decoding in `constructions/lattice_d_bw32_msd`. Explicit
  exhaustive ML decoding for `RM(2, 5)` is tracked separately as
  `binary_code/decode_exhaustive_rm2_5`.
- `decode_rm1_4` and `decode_rm1_8` run the exact Fast Walsh–Hadamard Transform
  under `Strategy::Exhaustive`; `round_integers_n100_d5` runs single-pass
  transactional staging.
- Scalar and batch `E_8` / `Z^8` Voronoi modem figures also reflect the
  resolved `lattica 1.3.0`, `lattica-engine 0.1.0`, and `gfm 2.3.0` releases
  relative to earlier pre-bump baselines.
- Throughput (`Kelem/s`) in the batched `decode_batch_into` table is derived
  directly from Criterion median latency (`batch_vectors * 1e6 / median_ns`).

[^wc-eh4]: Bimodal across ABBA rounds on Willow Cove; see Unstable Cells.
[^al-ca]: 5.7% drift across ABBA rounds on Alder Lake; see Unstable Cells.
[^al-ldlc]: Current revision was tight (1,814.8 / 1,791.1 ns); prior-revision baseline drifted 5.1% (1,751.3 / 1,842.2 ns).
