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
message↔codeword/residue wire format, binary Construction A–D lifts
(`LatticeA`, `LatticeB`, `ConstellationC`, `LatticeD`), Erez–Zamir self-similar
nested-lattice modems (`VoronoiCodec`), optional sparse-graph low-density lattice
codes behind `ldlc` (`LdlcLattice`, `TriangularLdlc`, `LdlcModem`), deterministic
dithering (`DitherStream`), and gain accounting (`nominal_coding_gain`,
`gains_from_log2_covolume`). Construction D' and non-binary (`q > 2`) algebraic
lifts remain deferred beyond `0.1.0`.

Exact lattice algebra comes from `lattica`; real-vector lattice decisions and
`mod Λ` come from `lattica-engine`; GF(2) bit matrices come from `gfm`. Under
opt-in `ldlc`, sparse graph topology comes from `fgraph` and continuous
Gaussian-mixture BP comes from `bp-engine` (`continuous`). Never implement
nearest-point lattice searches, floating-point matrix inversion, or crate-owned
SIMD kernels here.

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
| crate root | Curated re-exports of `Gains`, `nominal_coding_gain`, `LatticeA`, `LatticeB`, `ConstellationC`, `LatticeD`, `DitherStream`, `CodecError`, `ConfigError`, `BinaryCode`, `Strategy`, `ModemScratch`, `VoronoiCodec`, `mmse_alpha` |
| `account` | `Gains`, `nominal_coding_gain`, `gains_from_log2_covolume` |
| `construction` | `LatticeA`, `LatticeB`, `ConstellationC`, `LatticeD`, `MAX_LEVELS` (submodules `a`, `b`, `c`, `d` are private) |
| `dither` | `DitherStream` |
| `error` | `ConfigError`, `CodecError` |
| `family` | `BinaryCode`, `Strategy`, `BINARY_MAX_LENGTH`, `HAMMING_MAX_ORDER`, `REED_MULLER_MAX_ORDER`, `EXHAUSTIVE_CEILING`, `EXHAUSTIVE_CEILING_LOG`, `EXHAUSTIVE_WORK_CEILING` (submodules `binary`, `decode` are private) |
| `modem` | `VoronoiCodec`, `ModemScratch`, `mmse_alpha`, `LEADER_BOUND_MAX` |
| `ldlc` (`ldlc` feature) | Canonical paths only (no crate-root re-exports): `LdlcLattice`, `TriangularLdlc`, `LdlcModem`, `LdlcScratch`, `LdlcDecoder`, `LdlcWorkspace`, `WeightProfile`, `CoordinateSpec`, `Schedule`, `DecodeReport`, `MixtureConfig`, `MixtureView`, `CheckEnvelope`, `Gaussian`, `DOMAIN_LDLC_LATIN`, `DOMAIN_LDLC_TRI`, `LU_DET_MAX_DIM` |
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
| Family order / length / row / exhaustive ceiling / even-weight / nesting violation | `Result`: `ConfigError::{UnsupportedOrder, Degenerate, ParameterTooLarge, CodebookTooLarge, WorkBudgetTooLarge, RequiresEvenWeight, NotNested}` |
| Invalid modem modulus, scale mismatch, or leader bound (`M·S > 2^48`) | `Result`: `ConfigError::{UnsupportedModulus, UnsupportedScale, LeaderBoundExceeded}` |
| Non-ML `LatticeA`/`LatticeB`/`LatticeD` passed to `VoronoiCodec::from_lattice_{a,b,d}` | `Result`: `ConfigError::RequiresMaximumLikelihood` |
| Zero dither seed or mixed zero dither state | `Result`: `ConfigError::{ZeroSeed, ZeroDitherState}` |
| Bit-matrix allocation rejection or upstream lattice rejection | `Result`: `ConfigError::{Capacity, Lattice}` |
| Caller buffer or slice length mismatch | `Result`: `CodecError::LengthMismatch` |
| Invalid SNR or non-finite explicit alpha | `Result`: `CodecError::{InvalidSnr, InvalidAlpha}` |
| Out-of-range coset index, signed residue, stray message bits, or non-codeword | `Result`: `CodecError::{CosetIndexOutOfRange, ResidueOutOfRange, MessageBits, NotACodeword}` |
| Quantizer emission outside configured fine basis | `Result`: `CodecError::NotInLattice` |
| Quantizer / callback decode or finiteness failure | `Result`: `CodecError::Decode(DecodeError)` |
| Structural enumeration failure or Gram determinant overflow | `Result`: `CodecError::{Enumeration(EnumerationError), Lattice(LatticeError)}` |
| `NaN` or overflowing cost sums in `CodeMembership::decode_costs` | `Result`: `DecodeError::{NonFinite, CoordinateOutOfRange}` |
| Invalid LDLC degree, weight, upper-triangular entry, or singular `H` (`ldlc`) | `Result`: `ConfigError::{InvalidDegree, InvalidWeight, NotLowerTriangular, SingularParityCheck, Graph, BeliefPropagationConfig}` |
| Invalid LDLC AWGN variance (`<= 0` / non-finite) or BP decode failure (`ldlc`) | `Result`: `CodecError::{InvalidVariance, BeliefPropagation}` |
| Internal unreachable invariant | `debug_assert!` only |

---

## Dependencies, Limits, Wire Format & Gates

- **Dependencies (`U4`, `U5`, `U8`):** Direct runtime dependencies use SemVer
  caret floors: `lattica = "1.3.0"`, `lattica-engine = "0.1.0"`, and
  `gfm = "2.3.0"` (`default-features = false`, `gfm/std`), plus optional (`ldlc`)
  `fgraph = "0.1.1"` and `bp-engine = "0.1.1"` (`continuous`). Dev-only
  dependencies use released-tag `wchannel` (`v0.2.0`) and `criterion`. Default
  `simd` forwards cleanly to `lattica/simd`, `lattica-engine/simd`, `gfm/simd`,
  `fgraph?/simd`, and `bp-engine?/simd`. Never depend directly on `fgf`,
  `linear-code`, or runtime `rand`.
- **Resource bounds:** `HAMMING_MAX_ORDER = 6`, `REED_MULLER_MAX_ORDER = 10`,
  `BINARY_MAX_LENGTH = 1024`, `MAX_LEVELS = 30`, `LU_DET_MAX_DIM = 1024`, `EXHAUSTIVE_CEILING = 2^20`,
  `EXHAUSTIVE_WORK_CEILING = 2^25`, `LatticeA` stacked rows
  `n + k <= lattica::int::MAX_DIM` (`1024`), `LatticeB` stacked rows
  `k + 2n - 1 <= MAX_DIM` (`n <= 512`), `LatticeD` `k_{a-1} + n <= MAX_DIM`,
  `VoronoiCodec` index `M^dim <= u128::MAX` and `M·S <= 2^48`.
- **Frozen wire formats:**
  - `wire` canonical membership / centered transmission rules and word bit order.
  - `family` graded Reed–Muller `RM(r, m)`, Paley extended Golay `[24, 12, 8]`,
    and little-endian `u·G` mapping (FNV-1a pins in `tests/integration/wire.rs`).
  - `construction` frozen coset bijections for `LatticeB`, `ConstellationC`,
    and `LatticeD` (canonical `Ple(M^T)` column-rank-profile nested basis).
  - `dither` frozen `xorshift64*` + splitmix64 draws (fingerprints in
    `tests/integration/modem.rs`).
  - `modem` Cartan-aligned `e8_scaled()` basis in `VoronoiCodec::e8`.
  - `ldlc` wire-pinned `DOMAIN_LDLC_LATIN` / `DOMAIN_LDLC_TRI` `SplitMix64`
    generators, degree-capped lower-triangular expansion (`2*(d-1)`), and
    recursive `PinnedZero` tail dither.
- **Transactionality & zero alloc (`A4`):** `VoronoiCodec::dither_into` updates
  `DitherStream` and `out` only on success; `decode_batch_with_alpha_into`
  commits caller buffers only after every vector decodes and certifies via
  `CoordinateMap::coordinates_in`; `tests/zero_alloc.rs` proves steady-state
  zero allocation under a per-item `Counting` `GlobalAlloc`.
- **Coverage & release gates (`U7`, `B1–B5`):** `COV_IGNORE = ""` at `>= 95%`
  line coverage. `just validate gate` runs `examples/e8_modem` and
  `examples/construction_a_awgn` — both must pass strict `5 * SE` shaping
  bounds and noiseless/high-SNR decode gates without widening tolerances.
