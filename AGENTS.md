# AGENTS.md — `latticode`

Crate-local operating guide for `latticode` (shared ecosystem rules live in
root `AGENTS.md`, `RULES.md`, and `CONTRIBUTING.md`). User-facing scope and
examples live in `README.md`; this file does not repeat them.

- **Public measurements:** `BENCHMARKS.md`
- **Release notes and migration:** `CHANGELOG.md`
- **Unsafe residue ledger:** `UNSAFE.md`
- **Branch model & release flow:** `CONTRIBUTING.md` (branch → `v0` → `main`)

---

## Scope & Tooling Quick Start

`latticode` owns binary code family adapters (`BinaryCode`), the frozen
message↔codeword/residue wire format, binary Construction A lifts (`LatticeA`),
Erez–Zamir self-similar nested-lattice modems (`VoronoiCodec`), deterministic
dithering (`DitherStream`), and gain accounting (`nominal_coding_gain`).
Constructions B–D and non-binary families are deferred beyond `0.1.0`.

Exact lattice algebra comes from `lattica`; real-vector lattice decisions and
`mod Λ` come from `lattica-engine`; GF(2) bit matrices come from `gfm`. Never
implement nearest-point lattice searches, floating-point matrix inversion, or
crate-owned SIMD kernels here.

Run all build, test, and benchmark commands on a remote compute node (`U1`);
run `just --list` for the exact recipe surface:

- `just doctor` — verify required tools and MSRV (`1.93`, edition 2024).
- `just test [ARGS]` — run tests with `cargo-nextest` (plus doctests).
- `just validate` / `just validate <check>` — full PR gate or a single check
  (`lint`, `doc`, `deps`, `features`, `miri`, `coverage`, `msrv`, `cross`,
  `gate`, `package`).
- `just bench <mode> [ARGS]` — Criterion and `perf` modes (run under
  `etale-bench`, pinned to `ETALE_CORE`, per `B2`).

---

## Closed Public Module Surface (`A1`, `A2`)

As an explicitly curated exception matching `lattica` and `lattica-engine`, the
crate root re-exports primary types while submodules remain the canonical paths:

| Module | Holds |
| --- | --- |
| crate root | Curated re-exports of `Gains`, `nominal_coding_gain`, `LatticeA`, `DitherStream`, `CodecError`, `ConfigError`, `BinaryCode`, `Strategy`, `ModemScratch`, `VoronoiCodec`, `mmse_alpha` |
| `account` | `Gains`, `nominal_coding_gain` |
| `construction` | `LatticeA` (submodule `a` is private) |
| `dither` | `DitherStream` |
| `error` | `ConfigError`, `CodecError` |
| `family` | `BinaryCode`, `Strategy`, `BINARY_MAX_LENGTH`, `HAMMING_MAX_ORDER`, `REED_MULLER_MAX_ORDER`, `EXHAUSTIVE_CEILING`, `EXHAUSTIVE_CEILING_LOG`, `EXHAUSTIVE_WORK_CEILING` (submodules `binary`, `decode` are private) |
| `modem` | `VoronoiCodec`, `ModemScratch`, `mmse_alpha`, `LEADER_BOUND_MAX` |
| `wire` | `binary_modulus`, `pack_bits`, `unpack_bits` |

`internals` is intentionally absent (`K5` does not require one); stable APIs
expose no backend dispatch details (`A2`).

---

## Error Classification (`A3`)

Following the lattice vertical (`lattica` and `lattica-engine`), `latticode`
reports configuration limits and runtime buffer/slice/domain errors through
typed `Result` variants (`ConfigError` and `CodecError`) rather than panics, so
rejected calls are observable without unwinding.

| Check | Class |
| --- | --- |
| Family order / length / row / exhaustive ceiling or work budget violation | `Result`: `ConfigError::{UnsupportedOrder, Degenerate, ParameterTooLarge, CodebookTooLarge, WorkBudgetTooLarge}` |
| Invalid modem modulus, scale mismatch, or leader bound (`M·S > 2^48`) | `Result`: `ConfigError::{UnsupportedModulus, UnsupportedScale, LeaderBoundExceeded}` |
| Syndrome-mode `LatticeA` passed to `VoronoiCodec::from_lattice_a` | `Result`: `ConfigError::RequiresMaximumLikelihood` |
| Zero dither seed or mixed zero dither state | `Result`: `ConfigError::{ZeroSeed, ZeroDitherState}` |
| Bit-matrix allocation rejection or upstream lattice rejection | `Result`: `ConfigError::{Capacity, Lattice}` |
| Caller buffer or slice length mismatch | `Result`: `CodecError::LengthMismatch` |
| Invalid SNR or non-finite explicit alpha | `Result`: `CodecError::{InvalidSnr, InvalidAlpha}` |
| Out-of-range coset index, signed residue, or stray message bits | `Result`: `CodecError::{CosetIndexOutOfRange, ResidueOutOfRange, MessageBits}` |
| Quantizer emission outside configured fine basis | `Result`: `CodecError::NotInLattice` |
| Quantizer / callback decode or finiteness failure | `Result`: `CodecError::Decode(DecodeError)` |
| Structural enumeration failure or Gram determinant overflow | `Result`: `CodecError::{Enumeration(EnumerationError), Lattice(LatticeError)}` |
| `NaN` or overflowing cost sums in `CodeMembership::decode_costs` | `Result`: `DecodeError::{NonFinite, CoordinateOutOfRange}` |
| Internal unreachable invariant | `debug_assert!` only |

---

## Dependencies, Limits, Wire Format & Gates

- **Dependencies (`U4`, `U5`):** Direct runtime dependencies use SemVer caret
  floors: `lattica = "1.2.0"`, `lattica-engine = "0.1.0"`, and `gfm = "2.2.3"`
  (`default-features = false`, `gfm/std`). Default `simd` forwards cleanly to
  `lattica/simd`, `lattica-engine/simd`, and `gfm/simd`. Never depend directly
  on `fgf`, `linear-code`, or `rand`.
- **Resource bounds:** `HAMMING_MAX_ORDER = 6`, `REED_MULLER_MAX_ORDER = 10`,
  `BINARY_MAX_LENGTH = 1024`, `EXHAUSTIVE_CEILING = 2^20`,
  `EXHAUSTIVE_WORK_CEILING = 2^25`, `LatticeA` stacked rows `n + k <= lattica::int::MAX_DIM`
  (`1024`), `VoronoiCodec` index `M^dim <= u128::MAX` and `M·S <= 2^48`.
- **Frozen wire formats:**
  - `wire` canonical membership / centered transmission rules and word bit order.
  - `family` generator conventions and little-endian `u·G` message mapping
    (FNV-1a pins in `tests/integration/wire.rs`).
  - `dither` frozen `xorshift64*` + splitmix64 draws (fingerprints in
    `tests/integration/modem.rs`).
  - `modem` Cartan-aligned `e8_scaled()` basis in `VoronoiCodec::e8`.
- **Transactionality & zero alloc (`A4`):** `VoronoiCodec::dither_into` updates
  `DitherStream` and `out` only on success; `decode_batch_with_alpha_into`
  commits caller buffers only after every vector decodes and certifies via
  `CoordinateMap::coordinates_in`; `tests/zero_alloc.rs` proves steady-state
  zero allocation under a per-item `Counting` `GlobalAlloc`.
- **Coverage & release gates (`U7`, `B1–B5`):** `COV_IGNORE = ""` at `>= 95%`
  line coverage. `just validate gate` runs `examples/e8_modem` and
  `examples/construction_a_awgn` — both must pass strict `5 * SE` shaping
  bounds and noiseless/high-SNR decode gates without widening tolerances.
