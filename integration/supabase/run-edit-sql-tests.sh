#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
name="hawavoclean-edit-sql-${RANDOM}-$$"
cleanup() { docker rm -f "$name" >/dev/null 2>&1 || true; }
trap cleanup EXIT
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
psql_test < "$root/test-boundaries.sql" >/dev/null
psql_test <<'SQL' >/dev/null
truncate public.audio_prototype_jobs,storage.objects,public.audio_prototype_worker_config,public.audio_auto_worker_capability,public.audio_edit_worker_capability;
update auth.users set enabled=true;
SQL
psql_test < "$root/test-auto-boundaries.sql" >/dev/null
psql_test <<'SQL' >/dev/null
truncate public.audio_prototype_jobs,storage.objects,public.audio_prototype_worker_config,public.audio_auto_worker_capability,public.audio_edit_worker_capability;
update auth.users set enabled=true;
SQL
psql_test < "$root/test-edit-bootstrap.sql" >/dev/null
psql_test < "$root/test-edit-boundaries.sql"
