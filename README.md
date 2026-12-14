> [!WARNING]
> This library was made with the help of AI. While the library has tests
> to check for regressions, things may break. Audit the code yourself, or with
> your own agent before using.

> [!WARNING]
> `latticode` makes no constant-time guarantee. Handling of secrets in
> cryptographic settings requires a separate audit and is not supported by
> `latticode` natively.

# latticode

`latticode` is the lattice-codec layer of the FEC stack: binary code family
adapters, Construction A lattice lifts (`Λ = 2·Z^n + lift(C)`), and exact
self-similar Erez–Zamir nested-lattice modems (`Λ_f / M·Λ_f`) over the AWGN
channel.

It is a codec shell, not a standalone mathematics library:

- [`lattica`](https://github.com/nanithefkuc/lattica) provides exact lattice
  arithmetic — bases, scaled bases, Gram matrices, exact coordinate maps,
  structural enumeration, and Construction A HNF generators.
- [`lattica-engine`](https://github.com/nanithefkuc/lattica-engine) provides
  lattice-point decisions — closed-form decoders, soft-cost Construction A
  decoding, `BarnesWall16`/`Leech24` ML decoding, `mod Λ` shaping, and batched
  quantization.
- [`gfm`](https://github.com/nanithefkuc/gfm) provides `GF(2)` dense bit-matrix
  storage and single-pass PLE elimination.

## What `0.1.0` provides

| Surface | Contract |
| --- | --- |
| `family` (`BinaryCode`, `Strategy`) | Hamming (`2 ≤ r ≤ 6`), extended Hamming, first-order Reed–Muller (`1 ≤ m ≤ 10`), and normalized caller generators implementing `lattica_engine::CodeMembership`, with honest `Exhaustive` (ML) vs `Syndrome` (bounded-distance) strategies. |
| `construction` (`LatticeA`) | Lifts `[n, k]` binary codes (`n + k ≤ 1024`) to `Λ = 2·Z^n + lift(C)` with exact `Basis<i64>`, `Gram<i64>`, covolume, minimum squared norm, and `ConstructionA<BinaryCode>` quantizer. |
| `modem` (`VoronoiCodec`, `ModemScratch`, `mmse_alpha`) | Self-similar Erez–Zamir modem over power-of-two scale and modulus (`M^dim ≤ u128::MAX`, `M·S ≤ 2^48`), Cartan-aligned `E_8`, exact allocation-free coordinate certification via `CoordinateMap<i64>`, MMSE scaling, and transactional batch decode. |
| `dither` (`DitherStream`) | Deterministic seeded `xorshift64*` + splitmix64 domain-separated unit draw stream, rejecting zero seed and zero mixed state. |
| `wire` (`binary_modulus`, `pack_bits`, `unpack_bits`) | Frozen little-endian binary residue packing/unpacking wire conventions. |
| `account` (`Gains`, `nominal_coding_gain`) | Exact computation of `γ_c = d²_min / V^(2/n)` from positive-definite Gram matrices via `lattica::shortvec::census`. |

Multilevel constructions (Constructions B–D) and non-binary families are
deferred beyond `0.1.0`.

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
| `simd` | yes | Forwards SIMD acceleration to `lattica/simd`, `lattica-engine/simd`, and `gfm/simd`. `latticode` itself owns no SIMD or `unsafe` code. |

Disable default features for portable fallback execution in lower layers:

```toml
[dependencies]
latticode = { version = "0.1", default-features = false }
```

## Validation & License

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for development and `just validate`
checks, [`BENCHMARKS.md`](BENCHMARKS.md) for benchmark methodology, and
[`LICENSE`](LICENSE) for the MIT license.
