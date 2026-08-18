# Benchmarks

Every number here carries its hardware, toolchain, corpus, and command line,
and every published constant is reproduced from `lattica` facts rather than
stored. Measurements that select a lattice point or a codeword use only the
frozen decision arithmetic; the statistics below may use anything.

## Environment

| Field | Value |
| --- | --- |
| CPU | Intel Core Ultra 7 258V (Lunar Lake) |
| OS / kernel | Arch Linux, 7.1.8 |
| Toolchain | `rustc 1.93.0` (stable), release profile |
| Engine features | default (`simd`), engine batch kernel on `x86_64` |

Reproduce the shaping-gain, coding-gain, word-error, and throughput records
below with:

```sh
cargo run --release --example construction_a_awgn
```

The dither streams, message draws, and channel noise are all seeded, so the
shaping gains, coding gains, and word-error counts are reproducible
byte-for-byte across runs; only the wall-clock throughput varies.

## Shaping gain

The release gate. A binary code becomes a Construction A fine lattice; the
nested-lattice modem shapes it three ways at the same rate (2 bits per
dimension, `M = 4`), and the transmitted power is compared to a cube of the
shaping lattice's covolume. The gain is `10·log10(V_s^{2/n}/12 / P)`,
measured end to end through `VoronoiCodec` over 300 000 samples (150 000 for
`BW_16`).

| Shaping | Fine lattice | Measured gain | Published |
| --- | --- | --- | --- |
| Cube (`Z^8`) | `Zn(8)` | `-0.0005 dB` | `0.0000 dB` |
| `E_8` | Construction A of `[8,4,4]` (this crate's `CodeMembership` seam) | `0.6522 dB` | `0.6539 dB` |
| `BW_16` | engine `BarnesWall16` (maximum-likelihood) | `0.8629 dB` | `0.8640 dB` |

The `E_8`-shaped Construction A modem beats the cube-shaped modem of matched
rate by **`0.6527 dB`**, reproducing the published `0.6539 dB` `E_8` shaping
gain (Forney, *Multidimensional Constellations II*, IEEE JSAC 7(6), 1989)
within the sampling error. The example asserts this as its gate; the
tolerance is `5·σ` of the power estimate and is never widened to pass.

## Nominal coding gain

`γ_c = d²_min / V^{2/n}`, recomputed from each lattice's Gram determinant and
`lattica`'s exact census — none stored (a stored invariant makes the check
circular). Construction A of `[8,4,4]` inherits `E_8`'s `γ_c` exactly:
rescaling a lattice does not change its coding gain.

| Lattice | Measured `γ_c` | Published |
| --- | --- | --- |
| `Z^8` | `0.0000 dB` | `0 dB` |
| `E_8` | `3.0103 dB` | `3.01 dB` |
| Construction A of `[8,4,4]` | `3.0103 dB` | `3.01 dB` |
| `BW_16` | `4.5154 dB` | `4.52 dB` |

The full published table (`Z^n`, `D_n = 2^{1−2/n}`, `D_4`, `E_8`, `BW_16`,
`Λ_24`) is reproduced from `lattica` Gram matrices in
`tests/construction_a.rs::nominal_coding_gains_reproduce_the_published_table`.
`K_12` is omitted only because `lattica` does not yet ship its Gram matrix.

## Word-error rate

WER versus channel SNR over AWGN at matched power, seeded corpus, `M = 4`
(2 bits per dimension). Errors are word errors — a decoded coset index that
differs from the sent one.

### Cube (`Z^8`), 20 000 trials per point

| sigma | SNR (dB) | word errors |
| --- | --- | --- |
| 0.400 | 9.21 | 16203 / 20000 |
| 0.320 | 11.15 | 11776 / 20000 |
| 0.260 | 12.95 | 6615 / 20000 |
| 0.210 | 14.81 | 2365 / 20000 |
| 0.170 | 16.64 | 510 / 20000 |

### `E_8` Construction A, 20 000 trials per point

| sigma | SNR (dB) | word errors |
| --- | --- | --- |
| 0.400 | 11.57 | 6495 / 20000 |
| 0.320 | 13.50 | 1591 / 20000 |
| 0.260 | 15.31 | 172 / 20000 |
| 0.210 | 17.16 | 1 / 20000 |
| 0.170 | 19.00 | 0 / 20000 |

### `BW_16`, 10 000 trials per point

| sigma | SNR (dB) | word errors |
| --- | --- | --- |
| 0.400 | 9.85 | 7849 / 10000 |
| 0.320 | 11.79 | 3729 / 10000 |
| 0.260 | 13.59 | 680 / 10000 |
| 0.210 | 15.45 | 22 / 10000 |
| 0.170 | 17.28 | 0 / 10000 |

The coding lattices reorder the curves as their `γ_c` predicts: at a fixed
error rate, `E_8` Construction A and `BW_16` clear the cube by their coding
gains, and the `E_8`-shaped modem additionally banks the shaping gain in
transmitted power.

## Decode throughput

The modem's batch decode routes the fine nearest-point step through the
engine's `nearest_batch`, so its batch kernel dispatches once per call at the
engine's 8-vector crossover rather than once per vector. That routing is
proven, not timed, in `tests/modem.rs::batch_decode_reports_one_dispatch`
(one dispatch per batch, counted through the `internals` feature).

Wall-clock, cube modem (`Z^8`, whose fine lattice has an engine batch
kernel), 16-vector batches, 40 000 repetitions:

| Path | ns / vector | Speedup |
| --- | --- | --- |
| per-vector `decode_into` | 78.4 | 1.00x |
| batched `decode_batch_into` | 76.7 | 1.02x |

The batch win is small here because the fine nearest-point step is a minority
of the modem's per-vector decode cost: the shaping modulo (`mod_lattice`) and
the `O(dim²)` coordinate recovery are per-vector and unbatched, and for the
cheap `Z^n` nearest they dominate. The kernel win itself — bit-identical to
the scalar path — is recorded upstream in `lattice-engine/BENCHMARKS.md`
(1.29x at 8 vectors); the modem inherits it on the fraction of the decode it
covers. Batch decode pays off most where the fine decode is expensive
relative to the framing.
