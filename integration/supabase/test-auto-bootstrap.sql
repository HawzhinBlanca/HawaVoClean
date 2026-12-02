-- Isolated test-only additions; never apply to the website backend.
alter table storage.objects add column metadata jsonb not null default '{"size":1024}'::jsonb;
grant delete on storage.objects to anon;
-- Simulate unrelated permissive policies: restrictive audio guards must prevail.
create policy unrelated_public_read on storage.objects for select to anon,authenticated using(true);
create policy unrelated_public_insert on storage.objects for insert to anon,authenticated with check(true);
create policy unrelated_public_update on storage.objects for update to anon,authenticated using(true) with check(true);
create policy unrelated_public_delete on storage.objects for delete to anon,authenticated using(true);
