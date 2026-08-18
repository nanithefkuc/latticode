# AGENTS.md

Working rules for `latticode`: the operational summary of how the crate is
built and tested.

## What this crate is

The lattice-codec layer: Constructions A–D as channel codes, the code
families that feed them, the message↔coset wire format, and the
nested-lattice modem. A codec shell — it computes no lattice facts and
decides no lattice points.

> `latticode` is a codec, not a library of mathematics. Lattice arithmetic —
> bases, Gram matrices, exact integer linear algebra, reduction, the
> code-free Construction A/D generators — comes from `lattica`. Every
> selection of a lattice point from a real target — nearest, listed,
> maximum-likelihood, `mod Λ`, dithered shaping — comes from
> `lattice-engine`. GF(2)/GF(2^m) code algebra comes from `gfm` and `fgf`.
> This crate owns the code families, the codeword↔lattice mapping,
> Constructions A–D as channel codecs, rate adaptation, and the
> message↔coset wire format. It contains no `unsafe` and no SIMD.

## Hard rules

1. **No geometry, no decisions.** Lattice facts come from `lattica`; point
   decisions from `lattice-engine`. The only integer algebra here is stack
   assembly fed to `lattica::int::hnf`. A nearest-point loop in this crate
   duplicates frozen tie rules — the worst defect available to it.
2. **The code↔lattice map is wire.** Representation maps, residue
   conventions, coset ordering, level order, and the dither stream are
   formats guarded by fingerprint tests. Changing one is a version break,
   not a refactor.
3. **Decoder honesty.** Maximum likelihood is claimed only by provably
   minimizing decoders; everything else is labeled bounded-distance with its
   radius.
4. **Decision paths: add, subtract, multiply, compare, round.** No
   `mul_add`, no transcendentals, nothing whose result could differ across
   platforms, on any path that selects a point or a codeword. Reporting
   statistics may use anything; they never feed a decode decision.
5. **No `unsafe`, no SIMD, no new dependencies.** `forbid(unsafe_code)` at
   the root; CI fails on an undeclared dependency.
6. **Bounded work.** Codebook ceilings and enumeration budgets are config,
   never infinity; exhaustion is a typed error, never an approximate answer.
7. **Zero steady-state allocation**, proven by the counting global
   allocator, not asserted.
8. **Published constants are tests, not stored values.** Determinants,
   norms, kissing numbers, gains — recomputed from `lattica`, asserted
   against literature. A hardcoded invariant makes the test circular.

## Testing

A test whose expected value came from this crate's own output is not a test.
Oracles are: brute-force cost and distance loops written independently in
`tests/oracles.rs`; `lattica`'s exact census and determinant; the engine's
enumerators; and published constants and lattice identities (Conway–Sloane,
Forney, Erez–Zamir). Wire fixtures are format — moving a file is fine,
changing an expected value is a version break. Where point identity is
tie-dependent, assert on distances under translation and negation.

## Commands

```sh
cargo test --all-features
cargo fmt --all --check
cargo clippy --all-targets --all-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --all-features --no-deps
```

## Release gate

`cargo run --release --example e8_modem` must reproduce the published
`0.6539 dB` `E_8` shaping gain through this crate's modem, within tolerance.
If the measured gain leaves the band, something is broken — the tolerance
cannot be widened to pass.
