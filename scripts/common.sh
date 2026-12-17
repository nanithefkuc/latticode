#!/usr/bin/env bash
# Shared configuration constants for latticode tooling scripts.

CRATE="latticode"
MSRV="1.93"
COV_MIN="95"
COV_IGNORE=""

# Runtime dependency allowlists (`U5`).
ALLOWED_RUNTIME_DEFAULT="lattica lattica-engine gfm"
ALLOWED_RUNTIME_ALL="lattica lattica-engine gfm fgraph bp-engine"

# Resolve pinned benchmark core: prefer ETALE_CORE, fall back to legacy FEC_GOLDEN_CORE.
resolve_bench_core() {
    local core="${ETALE_CORE:-${FEC_GOLDEN_CORE:-}}"
    if [[ -n "${core}" ]]; then
        export ETALE_CORE="${core}"
        printf '%s\n' "${core}"
    fi
}
