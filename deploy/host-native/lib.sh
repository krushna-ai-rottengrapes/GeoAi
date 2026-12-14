#!/usr/bin/env bash
set -euo pipefail

HOST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$HOST_DIR/../.." && pwd)"
SOURCE_DIR="${GEONEMO_SOURCE_DIR:-$ROOT_DIR/geonemo}"
DATA_ROOT="${GEONEMO_HOST_DATA_ROOT:-${XDG_DATA_HOME:-$HOME/.local/share}/geonemo}"
VENV_DIR="${GEONEMO_VENV_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/uv/geonemo-venv}"
ENV_FILE="${GEONEMO_ENV_FILE:-$SOURCE_DIR/.env}"
DB_USER="${GEONEMO_DB_USER:-$(id -un)}"
DB_HOST="${GEONEMO_DB_HOST:-}"
DB_PORT="${GEONEMO_DB_PORT:-5432}"
DB_PASSWORD="${GEONEMO_DB_PASSWORD:-}"
DB_DOMAINS=(gkb catalog telemetry agents tools)
DB_NAMES=(geonemo_gkb geonemo_catalog geonemo_telemetry geonemo_agents geonemo_tools)
UV_RUN=(uv run --frozen --no-dev --all-packages --extra retrieval --extra imports)

urlencode() {
    python3 -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1], safe=""))' "$1"
}

dsn() {
    local database="$1"
    if [[ -z "$DB_HOST" ]]; then
        printf 'postgresql:///%s' "$database"
        return
    fi
    if [[ -n "$DB_PASSWORD" ]]; then
        printf 'postgresql://%s:%s@%s:%s/%s' \
            "$(urlencode "$DB_USER")" "$(urlencode "$DB_PASSWORD")" \
            "$DB_HOST" "$DB_PORT" "$database"
    else
        printf 'postgresql://%s@%s:%s/%s' \
            "$(urlencode "$DB_USER")" "$DB_HOST" "$DB_PORT" "$database"
    fi
}

require_source() {
    if [[ ! -f "$SOURCE_DIR/pyproject.toml" ]]; then
        printf 'GeoNeMo source not found at %s\n' "$SOURCE_DIR" >&2
        exit 1
    fi
}
