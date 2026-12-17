> [!WARNING]
> This library was made with the help of AI. While the library has tests
> to check for regressions, things may break. Audit the code yourself, or with
> your own agent before using.

> [!WARNING]
> `latticode` makes no constant-time guarantee. Handling of secrets in
> cryptographic settings requires a separate audit and is not supported by
> `latticode` natively.

# latticode

`latticode` is the Euclidean lattice-codec layer of the FEC stack: binary
code family adapters, Construction A–D lattice and constellation lifts, exact
self-similar Erez–Zamir nested-lattice modems (`Λ_f / M·Λ_f`), and optional
sparse-graph low-density lattice codes (`ldlc` feature) over AWGN.

It is a codec shell, not a standalone mathematics library:

- [`lattica`](https://github.com/nanithefkuc/lattica) provides exact lattice
  arithmetic — bases, scaled bases, Gram matrices, exact coordinate maps,
  structural enumeration, and Construction A/B/D HNF generators.
- [`lattica-engine`](https://github.com/nanithefkuc/lattica-engine) provides
  lattice-point decisions — closed-form decoders, soft-cost Construction A
  decoding, `BarnesWall16`/`Leech24` ML decoding, `mod Λ` shaping, and batched
  quantization.
- [`gfm`](https://github.com/nanithefkuc/gfm) provides `GF(2)` dense bit-matrix
  storage and single-pass PLE elimination.
- *(feature `ldlc`)* [`fgraph`](https://github.com/nanithefkuc/fgraph) provides
  field-independent bidirectional Tanner graphs and wire-pinned `SplitMix64`
  samplers, and [`bp-engine`](https://github.com/nanithefkuc/bp-engine)
  provides continuous Gaussian-mixture belief propagation.

## What `0.1.0` provides

| Surface | Contract |
| --- | --- |
| `family` (`BinaryCode`, `Strategy`) | Zero, repetition, full, single-parity-check, Hamming (`2 ≤ r ≤ 6`), extended Hamming, general Reed–Muller `RM(r, m)` (`1 ≤ m ≤ 10`), extended Golay `[24, 12, 8]`, and normalized caller generators implementing `lattica_engine::CodeMembership`, with honest ML (`Exhaustive`, `Wagner`) vs bounded-distance (`Plotkin`, `Syndrome`) strategies and `decode_message_into`. |
| `construction` (`LatticeA`, `LatticeB`, `ConstellationC`, `LatticeD`) | Binary lifts for Construction A (`2·Z^n + lift(C)`), Construction B (even-weight mod-4 sum constraint with Gray/Wagner ML and 2-stage fallback), Construction C (`2^a·Z^n + Σ 2^j·C_j` with Schur-closure predicate and MSD), and Construction D (nested-chain lattice via canonical `Ple` basis and MSD), with exact bases/Gram matrices, coset bijections, and `Quantizer` impls. |
| `modem` (`VoronoiCodec`, `ModemScratch`, `mmse_alpha`) | Self-similar Erez–Zamir modem over power-of-two scale and modulus (`M^dim ≤ u128::MAX`, `M·S ≤ 2^48`), paired constructors `from_lattice_a` / `from_lattice_b` / `from_lattice_d` (requiring ML fine lattices), Cartan-aligned `E_8`, exact allocation-free coordinate certification via `CoordinateMap<i64>`, MMSE scaling, and transactional batch decode. |
| `ldlc` *(feature `ldlc`)* (`LdlcLattice`, `TriangularLdlc`, `LdlcModem`) | Sparse-graph LDLCs (`Λ(H) = { x ∈ R^n : H·x ∈ Z^n }`), wire-pinned Latin-square and degree-capped lower-triangular expander ensembles, $O(dn)$ unit-triangular hypercube shaping with recursive `PinnedZero` tail dither, and parametric Gaussian-mixture BP decoding (`bp-engine::continuous`). |
| `dither` (`DitherStream`) | Deterministic seeded `xorshift64*` + splitmix64 domain-separated unit draw stream, rejecting zero seed and zero mixed state. |
| `wire` (`binary_modulus`, `pack_bits`, `unpack_bits`) | Frozen little-endian binary residue packing/unpacking wire conventions. |
| `account` (`Gains`, `nominal_coding_gain`, `gains_from_log2_covolume`) | Exact computation of `γ_c = d²_min / V^(2/n)` from LLL-reduced Gram matrices via `lattica::shortvec::census` (with `Gram<i128>` overflow fallback) and exact log2-covolume accounting beyond `2^128`. |

Construction D' and non-binary (`q > 2`) families are deferred to future
releases.

## Quick start

```rust
use latticode::{DitherStream, ModemScratch, VoronoiCodec};

let modem = VoronoiCodec::e8(4)?;
let mut stream = DitherStream::new(0xD17E_0001, 0)?;
let mut scratch = ModemScratch::new(8);
let mut dither = [0.0f64; 8];
let mut tx = [0.0f64; 8];
let mut coords = [0i64; 8];

modem.dither_into(&mut stream, &mut dither, &mut scratch)?;
modem.encode_into(42, &dither, &mut tx, &mut scratch)?;
let recovered = modem.decode_into(f64::INFINITY, &tx, &dither, &mut coords, &mut scratch)?;
assert_eq!(recovered, 42);
# Ok::<(), Box<dyn std::error::Error>>(())
```

Run the end-to-end `E_8` shaping and Construction A release gates:

```sh
cargo run --release --example e8_modem
cargo run --release --example construction_a_awgn
```

## Usage

The minimum supported Rust version is **1.93**, **edition 2024**.

Add `latticode` to your `Cargo.toml`:

```toml
[dependencies]
latticode = "0.1"
```

### Features

| Feature | Default | Result |
| --- | --- | --- |
| `simd` | yes | Forwards SIMD acceleration to `lattica/simd`, `lattica-engine/simd`, `gfm/simd`, and optional `fgraph`/`bp-engine`. `latticode` itself owns no SIMD or `unsafe` code. |
| `ldlc` | no | Enables sparse-graph LDLC ensembles, unit lower-triangular shaping, and continuous Gaussian-mixture BP decoding under canonical `latticode::ldlc::*` paths. |

Disable default features for portable fallback execution in lower layers:

```toml
[dependencies]
latticode = { version = "0.1", default-features = false }
```

## Validation & License

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for development and `just validate`
checks, [`BENCHMARKS.md`](BENCHMARKS.md) for benchmark methodology, and
[`LICENSE`](LICENSE) for the MIT license.
