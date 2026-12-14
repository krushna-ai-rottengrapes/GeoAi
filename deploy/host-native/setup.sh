#!/usr/bin/env bash
set -euo pipefail

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"

force=0
for argument in "$@"; do
    case "$argument" in
        --force) force=1 ;;
        -h|--help)
            printf 'Usage: %s [--force]\n' "$0"
            exit 0
            ;;
        *)
            printf 'Unknown argument: %s\n' "$argument" >&2
            exit 2
            ;;
    esac
done

require_source
command -v uv >/dev/null 2>&1 || {
    printf 'uv is not installed\n' >&2
    exit 1
}

bind_host="${GEONEMO_BIND_HOST:-127.0.0.1}"
api_port="${GEONEMO_PORT:-8101}"
mcp_port="${GEONEMO_MCP_PORT:-8201}"

mkdir -p "$DATA_ROOT/state" "$DATA_ROOT/gkb" "$DATA_ROOT/collection-assets" \
    "$DATA_ROOT/media" "$DATA_ROOT/logs"
mkdir -p "$(dirname "$VENV_DIR")"
chmod 700 "$DATA_ROOT"

if [[ -f "$ENV_FILE" && "$force" -ne 1 ]]; then
    printf 'Using existing environment file: %s\n' "$ENV_FILE"
else
    umask 077
    temporary="$(mktemp "${ENV_FILE}.XXXXXX")"
    {
        printf 'GEONEMO_ENVIRONMENT_IDENTITY=isolated-development\n'
        printf 'GEONEMO_DEPLOYMENT=development\n'
        printf 'GEONEMO_AUTH_ENABLED=0\n'
        printf 'GEONEMO_TRUSTED_NETWORK=1\n'
        printf 'GEONEMO_HOST=%s\n' "$bind_host"
        printf 'GEONEMO_PORT=%s\n' "$api_port"
        printf 'GEONEMO_LOG_LEVEL=INFO\n'
        printf 'GEONEMO_STATE_ROOT=%s\n' "$DATA_ROOT/state"
        printf 'GEONEMO_GKB_ROOT=%s\n' "$DATA_ROOT/gkb"
        printf 'GEONEMO_COLLECTION_ASSETS_ROOT=%s\n' "$DATA_ROOT/collection-assets"
        printf 'GEONEMO_MEDIA_ROOTS=["%s"]\n' "$DATA_ROOT/media"
        printf 'GEONEMO_SERVICES_CONFIG=%s\n' "$SOURCE_DIR/deploy/configs/services.yaml"
        printf 'GEONEMO_EXTENSION_REGISTRY_ROOT=%s\n' "$SOURCE_DIR/knowledge/gkb/extensions"
        printf 'GEONEMO_INFERENCE_GATEWAYS_FILE=%s\n' "$SOURCE_DIR/deploy/configs/inference-gateways.yaml"
        printf 'GEONEMO_EMBEDDING_MODELS_FILE=%s\n' "$SOURCE_DIR/deploy/configs/embedding-models.yaml"
        printf 'GEONEMO_SERVICES_API_ENDPOINT=http://127.0.0.1:%s\n' "$api_port"
        printf 'GEONEMO_PUBLIC_SERVICES_ENDPOINT=http://127.0.0.1:%s\n' "$api_port"
        printf 'GEONEMO_MCP_PORT=%s\n' "$mcp_port"
        printf 'GEONEMO_MCP_ENDPOINT=http://127.0.0.1:%s\n' "$mcp_port"
        printf 'GEONEMO_PUBLIC_MCP_ENDPOINT=http://127.0.0.1:%s/mcp\n' "$mcp_port"
        printf 'GEONEMO_CORS_ORIGINS=["http://127.0.0.1:3000","http://localhost:3000"]\n'
        printf 'OTEL_SDK_DISABLED=true\n'
        for domain in "${DB_DOMAINS[@]}"; do
            upper="$(printf '%s' "$domain" | tr '[:lower:]' '[:upper:]')"
            value="$(dsn "geonemo_$domain")"
            printf 'GEONEMO_%s_DATABASE_URL=%s\n' "$upper" "$value"
            printf 'GEONEMO_%s_MIGRATION_DATABASE_URL=%s\n' "$upper" "$value"
        done
    } > "$temporary"
    chmod 600 "$temporary"
    mv "$temporary" "$ENV_FILE"
    printf 'Wrote environment file: %s\n' "$ENV_FILE"
fi

export UV_PROJECT_ENVIRONMENT="$VENV_DIR"
cd "$SOURCE_DIR"
"${UV_RUN[@]}" geonemo-services --help >/dev/null

printf 'Host environment ready.\n'
printf 'Source: %s\n' "$SOURCE_DIR"
printf 'Data: %s\n' "$DATA_ROOT"
printf 'Venv: %s\n' "$VENV_DIR"
printf 'Next: %s\n' "$HOST_DIR/setup-db.sh"
