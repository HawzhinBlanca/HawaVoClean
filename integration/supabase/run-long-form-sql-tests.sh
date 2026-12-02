#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"

run_chain() {
  local include_aware="$1"
  local name="hawavoclean-long-sql-${RANDOM}-$$"
  trap "docker rm -f '$name' >/dev/null 2>&1 || true" RETURN
  docker run --name "$name" --network none --tmpfs /var/lib/postgresql/data -e POSTGRES_HOST_AUTH_METHOD=trust -d pgvector/pgvector:pg17 >/dev/null
  for i in {1..30}; do
    if docker exec "$name" sh -c 'case "$(readlink /proc/1/exe)" in */postgres) pg_isready -U postgres;; *) exit 1;; esac' >/dev/null 2>&1; then break; fi
    sleep 0.2
  done
  psql_test() { docker exec -i "$name" psql -X -v ON_ERROR_STOP=1 -U postgres "$@"; }
  psql_test < "$root/test-bootstrap.sql" >/dev/null
  psql_test < "$root/202611240001_audio_prototype.sql" >/dev/null
  psql_test < "$root/test-auto-bootstrap.sql" >/dev/null
  psql_test < "$root/202611240002_audio_auto.sql" >/dev/null
  psql_test < "$root/202611240003_audio_edit.sql" >/dev/null
  if [ "$include_aware" = "1" ]; then
    psql_test < "$root/202611270001_audio_aware_edit.sql" >/dev/null
  fi
  psql_test < "$root/202611300001_audio_long_form_1h.sql" >/dev/null
  # Apply a second time to prove strict idempotency!
  psql_test < "$root/202611300001_audio_long_form_1h.sql" >/dev/null
  psql_test < "$root/test-edit-bootstrap.sql" >/dev/null
  psql_test -c "grant update on storage.objects to anon, authenticated;" >/dev/null
  psql_test < "$root/test-long-form-boundaries.sql"
}

echo "=== Chain 1: 0001 -> 0002 -> 0003 -> 202611270001 -> 202611300001 (x2 idempotent) ==="
run_chain 1
echo "=== Chain 2: 0001 -> 0002 -> 0003 -> 202611300001 (direct upgrade, x2 idempotent) ==="
run_chain 0
