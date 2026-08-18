> [!WARNING]
> This library was made with the help of AI. While the library has tests
> to check for regressions, things may break. Audit the code yourself, or with
> your own agent before using.

# latticode

`latticode` is the lattice-codec layer of this FEC stack: forward error
correction for the AWGN channel whose codebooks are cosets of a lattice. A
linear code becomes a fine lattice through Conway–Sloane **Constructions
A–D**, a coarse shaping lattice bounds the constellation, and the
nested-lattice modem (Erez–Zamir) transmits the quotient — dithered
modulation, MMSE scaling, lattice decoding, coset recovery.

It is a codec shell, not a library of mathematics:

- [lattica](https://github.com/nanithefkuc/lattica) computes every lattice
  fact — bases, Gram matrices, exact integer linear algebra, the code-free
  Construction A/D generators.
- [lattice-engine](https://github.com/nanithefkuc/lattice-engine) decides
  every lattice point — closed-form nearest-point decoders, budgeted
  enumeration, exact `BW_16`/Leech maximum-likelihood decoding, `mod Λ`
  shaping, and Construction A decoding through a soft-decision seam.
- [gfm](https://github.com/nanithefkuc/gfm) over
  [fgf](https://github.com/nanithefkuc/fgf) supply the GF(2)/GF(2^m) code
  algebra.

This crate owns the code families (Hamming, extended Hamming,
Reed–Muller, caller-supplied generators), the codeword↔lattice mapping —
including the `GF(2^m) → Z_{2^m}` representation choice — the message↔coset
wire format, the deterministic dither stream, and the multistage decoders
for Constructions C and D.

## Correctness law

The codec is validated against published mathematics, never against its own
output: `E_8` must fall out of Construction A applied to the `[8,4,4]`
extended Hamming code (determinant, minimum norm, and kissing number
recomputed, not stored); `BW_16` must fall out of Construction B applied to
`RM(1,4)`; the `E_8` release gate must reproduce the published `0.6539 dB`
shaping gain; nominal coding gains must match Forney's tables. Maximum-
likelihood is claimed only by decoders that provably minimize; everything
else is labeled bounded-distance with its radius.

Decision paths use IEEE-exact operations only — add, subtract, multiply,
compare, round; no fused multiply-add — so two peers on different
architectures agree at every boundary. The dither stream, residue
conventions, coset ordering, and Construction D level order are wire
formats, frozen behind fingerprint fixtures.

## Usage

The MSRV is Rust 1.89.

`latticode` is distributed through git only; it is not published to
[crates.io](https://crates.io).

```toml
[dependencies]
latticode = { git = "https://github.com/nanithefkuc/latticode" }
```

Until its git pin converts, the crate also builds against a local checkout
of `gfm` one directory up (the same interim convention `ccrlnc` uses).

### Features

| Feature | Result |
| --- | --- |
| `internals` | unstable implementation APIs (stage counters, dispatch counters, scratch types) for benchmarking and experimentation. Nothing behind it is a compatibility promise. |

## Status

`0.1`: Constructions A end to end. The binary code families, the
`GF(2^m) → Z_{2^m}` wire surface, Construction A over the engine's
soft-decision seam, and the nested-lattice modem — dither, MMSE scaling,
coset recovery, and a batch decode routed through the engine's kernel — are
in place. The release gate reproduces the published `0.6539 dB` `E_8`
shaping gain end to end, and the recorded shaping gains, coding gains, and
word-error curves live in [`BENCHMARKS.md`](BENCHMARKS.md). Constructions
B–D land next; the codec surface grows incrementally, correctness gated on
reproducing the published constants above.

## Building

```sh
cargo build
cargo test
cargo run --release --example e8_modem              # self-similar E_8 gate
cargo run --release --example construction_a_awgn   # Construction A gate
```

## License

MIT.
