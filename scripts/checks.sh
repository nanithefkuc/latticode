#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

cmd="${1:-doctor}"
shift || true

case "${cmd}" in
    doctor)
        status=0
        check() {
            if "${@:2}" >/dev/null 2>&1; then
                printf '  ok      %s\n' "$1"
            else
                printf '  MISSING %s\n' "$1"
                status=1
            fi
        }
        echo "${CRATE} tooling:"
        check "just"                      just --version
        check "cargo"                     cargo --version
        check "rustfmt"                   cargo fmt --version
        check "clippy"                    cargo clippy --version
        check "cargo-llvm-cov"            cargo llvm-cov --version
        check "msrv toolchain ${MSRV}"    rustup run "${MSRV}" cargo --version
        check "jq"                        jq --version
        check "perf"                      perf --version
        check "taskset"                   taskset --version
        printf '  n/a     nightly miri (library forbids unsafe)\n'
        core="${ETALE_CORE:-${FEC_GOLDEN_CORE:-}}"
        if [[ -n "${core}" ]]; then
            printf '  ok      ETALE_CORE=%s\n' "${core}"
        else
            printf '  unset   ETALE_CORE (set automatically on compute nodes)\n'
        fi
        exit "${status}"
        ;;
    deps)
        check_allowlist() {
            local label="$1"
            local allow_list="$2"
            shift 2
            local allowed tree found extra
            allowed=$(printf '%s\n' ${allow_list} "${CRATE}" | sort -u)
            tree=$(cargo tree -e normal "$@" --depth 1 --prefix none) || {
                echo "cargo tree could not resolve ${label}" >&2
                exit 1
            }
            found=$(echo "${tree}" | awk 'NF {print $1}' | sed 's/^[^a-zA-Z0-9_-]*//' | sort -u)
            if [[ -z "${found}" ]] || ! echo "${found}" | grep -qxF "${CRATE}"; then
                echo "cargo tree returned unexpected direct dependency list (${label})" >&2
                exit 1
            fi
            extra=$(comm -23 <(echo "${found}") <(echo "${allowed}"))
            if [[ -n "${extra}" ]]; then
                echo "unapproved runtime dependencies (${label}, U5):" >&2
                echo "${extra}" >&2
                exit 1
            fi
        }
        check_allowlist "default features" "${ALLOWED_RUNTIME_DEFAULT}"
        check_allowlist "--all-features" "${ALLOWED_RUNTIME_ALL}" --all-features
        dups=$(cargo tree -e normal --all-features --duplicates) || {
            echo "cargo tree --duplicates could not resolve --all-features" >&2
            exit 1
        }
        dup_crates=$(echo "${dups}" | awk '/^[a-zA-Z0-9_]/ {print $1}' | sort -u)
        bad_dups=$(echo "${dup_crates}" | grep -E '^(lattica|lattica-engine|gfm|fgraph|bp-engine|softmetric|fgf|simdispatch|archmage)$' || true)
        if [[ -n "${bad_dups}" ]]; then
            echo "duplicate runtime dependency versions detected:" >&2
            echo "${dups}" >&2
            exit 1
        fi
        echo "runtime dependency set is within the allowlist"
        ;;
    miri)
        echo "${CRATE} lists no Miri targets (library forbids unsafe)"
        ;;
    msrv)
        cargo +"${MSRV}" check --all-features --all-targets
        ;;
    package)
        scratch=$(mktemp -d /tmp/latticode-package-check.XXXXXXXX)
        trap 'rm -rf "${scratch}"' EXIT
        mkdir "${scratch}/source" "${scratch}/package"
        tar --exclude=.git --exclude=target --exclude=.lucid -cf - . | tar -xf - -C "${scratch}/source"
        (cd "${scratch}/source" && cargo package --allow-dirty --no-verify)
        archives=("${scratch}/source/target/package/"*.crate)
        [[ "${#archives[@]}" -eq 1 ]] || { printf 'package_archive_count count=%s\n' "${#archives[@]}" >&2; exit 1; }
        if tar -tf "${archives[0]}" | grep -qE '(^|/)(scripts|\.github)/'; then
            echo "package-check: repository tooling leaked into the archive" >&2
            exit 1
        fi
        tar -xf "${archives[0]}" -C "${scratch}/package"
        (
            cd "${scratch}/package"/*
            cargo +"${MSRV}" check --all-features --lib --examples
        )
        ;;
    publish)
        if ! dirty=$(git status --porcelain --untracked-files=normal); then
            echo "refusing to publish: could not inspect git working tree" >&2
            exit 1
        fi
        if [[ -n "${dirty}" ]]; then
            printf 'refusing to publish: working tree has changes\n%s\n' "${dirty}" >&2
            exit 1
        fi
        cargo package --locked
        cargo publish --locked "$@"
        ;;
    *)
        printf 'checks.sh: unknown command "%s"\n' "${cmd}" >&2
        exit 2
        ;;
esac
