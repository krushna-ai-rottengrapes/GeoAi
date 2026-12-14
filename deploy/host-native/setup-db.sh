#!/usr/bin/env bash
set -euo pipefail

. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"

if ! command -v psql >/dev/null 2>&1; then
    printf 'psql is not installed\n' >&2
    exit 1
fi

run_as_postgres() {
    if [[ "$(id -u)" -eq 0 ]]; then
        if command -v runuser >/dev/null 2>&1; then
            runuser -u postgres -- "$@"
        else
            su -s /bin/sh postgres -c "$(printf '%q ' "$@")"
        fi
    else
        sudo -u postgres "$@"
    fi
}

psql_admin() {
    run_as_postgres psql -v ON_ERROR_STOP=1 -w "$@"
}

psql_admin -d postgres -v role="$DB_USER" -v password="$DB_PASSWORD" <<'SQL'
SELECT format('CREATE ROLE %I LOGIN', :'role')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'role')
\gexec
SELECT format('ALTER ROLE %I PASSWORD %L', :'role', :'password')
WHERE :'password' <> ''
\gexec
SQL

for database in "${DB_NAMES[@]}"; do
    exists="$(psql_admin -d postgres -tAc "SELECT 1 FROM pg_database WHERE datname = '$database'")"
    if [[ "$exists" != "1" ]]; then
        run_as_postgres createdb -O "$DB_USER" "$database"
    fi
    psql_admin -d postgres -v database="$database" -v owner="$DB_USER" <<'SQL'
SELECT format('ALTER DATABASE %I OWNER TO %I', :'database', :'owner')
\gexec
SQL
done

psql_admin -d geonemo_gkb -c 'CREATE EXTENSION IF NOT EXISTS postgis;'
psql_admin -d geonemo_catalog -c 'CREATE EXTENSION IF NOT EXISTS postgis;'

if [[ -n "$DB_HOST" ]]; then
    for database in "${DB_NAMES[@]}"; do
        PGPASSWORD="$DB_PASSWORD" psql -w -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" \
            -d "$database" -Atqc 'SELECT 1' >/dev/null
    done
else
    for database in "${DB_NAMES[@]}"; do
        psql -w -d "$database" -Atqc 'SELECT 1' >/dev/null
    done
fi

printf 'PostgreSQL ready: role=%s host=%s databases=%s\n' \
    "$DB_USER" "${DB_HOST:-unix-socket}" "${DB_NAMES[*]}"
