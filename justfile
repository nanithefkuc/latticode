# Standalone `latticode` tooling. Run `just --list` for the public surface.
# Heavy multi-step logic lives in `scripts/`; normal `cargo` commands are fine
# for fast inner-loop work.

set shell := ["bash", "-uc"]

_default:
    @just --list --unsorted

# Verify required tools and toolchains are installed on this node.
doctor:
    @scripts/checks.sh doctor

# Run tests across all features using cargo-nextest when available.
test *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ $# -eq 0 ]] && command -v cargo-nextest >/dev/null 2>&1; then
        cargo nextest run --all-features
        cargo test --doc --all-features
    else
        cargo test --all-features "$@"
    fi

# Run PR validation gate (`all`), or one check (lint, doc, deps, features, miri, coverage, coverage-lcov, coverage-html, msrv, cross, gate, package, publish-dry).
validate CHECK="all":
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{CHECK}}" in
        all)
            just validate lint
            just validate deps
            just validate doc
            just validate features
            just validate miri
            just validate coverage
            just validate gate
            echo "latticode: validated"
            ;;
        lint)
            cargo fmt --all --check
            cargo clippy --all-targets --all-features -- -D warnings
            cargo clippy --all-targets --no-default-features -- -D warnings
            cargo clippy --all-targets --no-default-features --features ldlc -- -D warnings
            ;;
        doc)
            RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
            RUSTDOCFLAGS="-D warnings" cargo doc --all-features --no-deps
            ;;
        deps)
            scripts/checks.sh deps
            ;;
        features)
            cargo test --no-default-features
            cargo test --no-default-features --features ldlc
            cargo test --all-features
            ;;
        miri)
            scripts/checks.sh miri
            ;;
        coverage)
            scripts/coverage.sh run
            ;;
        coverage-lcov)
            scripts/coverage.sh lcov
            ;;
        coverage-html)
            scripts/coverage.sh html
            ;;
        msrv)
            scripts/checks.sh msrv
            ;;
        cross)
            cargo build --target aarch64-unknown-linux-gnu --no-default-features
            cargo build --target aarch64-unknown-linux-gnu --no-default-features --features ldlc
            cargo build --target wasm32-wasip1 --no-default-features
            cargo build --target wasm32-wasip1 --no-default-features --features ldlc
            ;;
        gate)
            cargo run --release --example e8_modem
            cargo run --release --example construction_a_awgn
            ;;
        package)
            scripts/checks.sh package
            ;;
        publish-dry)
            scripts/checks.sh publish --dry-run
            ;;
        *)
            printf 'validate: unknown check "%s"\n' "{{CHECK}}" >&2
            printf 'valid checks: all lint doc deps features miri coverage coverage-lcov coverage-html msrv cross gate package publish-dry\n' >&2
            exit 2
            ;;
    esac

# Format the crate in place.
fmt:
    cargo fmt --all

# Run crate benchmarks or profiling (`just bench help` for modes; run under `etale-bench`).
bench MODE="help" *ARGS:
    @scripts/bench.sh "{{MODE}}" {{ARGS}}

# Advisory audit of open release-target Issues and PRs before cutting a release (U9).
release-preflight VERSION BASE="":
    @scripts/release-preflight.sh "{{VERSION}}" "{{BASE}}"

# Validate, then publish cleanly.
publish:
    just validate
    scripts/checks.sh publish
