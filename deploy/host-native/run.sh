#!/usr/bin/env bash
set -euo pipefail

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"

require_source

action="${1:-api}"
if [[ $# -gt 0 ]]; then
    shift
fi

export UV_PROJECT_ENVIRONMENT="$VENV_DIR"
cd "$SOURCE_DIR"

case "$action" in
    migrate)
        exec "${UV_RUN[@]}" geonemo-services database migrate "$@"
        ;;
    api)
        exec "${UV_RUN[@]}" geonemo-services api --role toolkit "$@"
        ;;
    worker)
        exec "${UV_RUN[@]}" geonemo-services gkb worker "$@"
        ;;
    maintenance)
        exec "${UV_RUN[@]}" geonemo-services gkb maintenance "$@"
        ;;
    health-monitor)
        exec "${UV_RUN[@]}" geonemo-services health-monitor "$@"
        ;;
    mcp)
        exec "${UV_RUN[@]}" geonemo-services-mcp "$@"
        ;;
    migrate-layers)
        # Collection layers keep their registry in a separate, host-local migration.
        exec "${UV_RUN[@]}" geonemo-services database migrate-layers "$@"
        ;;
    telemetry-retention)
        # Required by /v1/health/ready; enforces telemetry and status retention.
        exec "${UV_RUN[@]}" geonemo-services telemetry-retention "$@"
        ;;
    *)
        printf 'Usage: %s {migrate|migrate-layers|api|worker|maintenance|health-monitor|telemetry-retention|mcp} [args...]\n' "$0" >&2
        exit 2
        ;;
esac
