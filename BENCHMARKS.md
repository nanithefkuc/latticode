# Benchmarks

Codec throughput, shaping/coding gain verification, and measurement
reproduction instructions for `latticode`.

## How to Read These Results

- **Baseline status:** All numerical measurements listed in the historical
  section below (`pre-0.1.0`) were recorded against the pre-restructure git
  prototype (`lattica` + legacy `lattice-engine` floating-inverse modem) before
  exact `CoordinateMap` recovery, Cartan-aligned `e8_scaled()`, and
  transactional batch certification. A fresh matched post-`0.1.0` campaign (`B1`)
  on target compute nodes is pending. Do not cross-compare pre-restructure
  throughput rows against post-`0.1.0` runs.
- **Direction:** Lower `ns`, `µs`, and word-error counts are better.
- **Public-only scope (`B5`):** Only public API benchmarks (`benches/codec.rs`)
  and release gates (`examples/`) belong here.

## Environment & Reproduction

| Host Profile | Architecture | OS / Kernel | Rust | Features |
| --- | --- | --- | --- | --- |
| Historical prototype host | Intel Core Ultra 7 258V (`V3GfniCrypto`, AVX2) | Linux 7.1.8 | `rustc 1.93.0` | `simd` default |

Reproduce the Criterion microbenchmarks on a dedicated pinned core (`B2`):

```sh
just bench run codec
# or baseline A/B inside one session (B1):
just bench save codec
just bench compare codec
```

Reproduce the end-to-end shaping gain and AWGN decoding release gates:

```sh
just validate gate
# expands to:
cargo run --release --example e8_modem
cargo run --release --example construction_a_awgn
```

## Competitors & Baselines (`B4`)

- **Non-copyleft Rust competitors:** *No direct non-copyleft Rust crate found*
  combining GF(2) Construction A channel coding with exact Erez–Zamir
  self-similar Voronoi modulation, frozen deterministic dithering, and exact
  rational/integer coset recovery over `Z^n`, `D_n`, `E_8`, and `BW_16`.
- Lower-layer external references and copyleft baselines (including `fplll` in
  `lattica-engine`'s external harness) are documented upstream in `lattica` and
  `lattica-engine`; no copyleft dependency enters `latticode`'s build (`U5`).

---

## Historical Pre-Restructure Records (`pre-0.1.0`)

The records below document what the pre-restructure prototype verified prior
to the `0.1.0` stabilization (`U1–B5`):

- **Shaping & coding gain gates (`examples/construction_a_awgn`):**
  - Cube (`Z^8`, `M = 4`): `-0.0005 dB` vs `0.0000 dB` published; `γ_c = 0.0000 dB`.
  - Construction A `E_8` (`[8,4,4]` extended Hamming, `M = 4`): `0.6522 dB` vs
    `0.6539 dB` published (`+0.6527 dB` over cube); `γ_c = 3.0103 dB`.
  - `BW_16` (`M = 4`, via `BarnesWall16`): `0.8629 dB` vs `0.8640 dB` published;
    `γ_c = 4.5154 dB`.
- **Throughput note:** In `latticode 0.1.0`, the `VoronoiCodec::decode_batch_into`
  path invokes `lattica_engine::nearest_batch` once per batch across full
  planes; fresh post-`0.1.0` Criterion throughput tables from `benches/codec.rs`
  will populate this file after the first matched release campaign (`B1`).
