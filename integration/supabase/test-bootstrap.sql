-- Test-only schema for an isolated empty PostgreSQL container, never production.
create role anon nologin;
create role authenticated nologin;
create role service_role nologin bypassrls;
create schema auth;
create schema storage;
create table auth.users(id uuid primary key, enabled boolean default true);
create function auth.uid() returns uuid language sql stable as
 $$ select nullif(current_setting('request.jwt.claim.sub',true),'')::uuid $$;
create function public.has_app_access(_user_id uuid) returns boolean language sql stable security definer as
 $$ select coalesce((select enabled from auth.users where id=_user_id),false) $$;
grant usage on schema public,auth,storage to anon,authenticated,service_role;
grant execute on function auth.uid(), public.has_app_access(uuid) to authenticated,service_role;
create table storage.buckets(id text primary key,name text,public boolean,file_size_limit bigint,allowed_mime_types text[]);
create table storage.objects(bucket_id text,name text,primary key(bucket_id,name));
alter table storage.objects enable row level security;
grant select,insert on storage.objects to authenticated;
grant select,insert on storage.objects to anon;
grant all on storage.objects to service_role;
insert into auth.users(id) values('00000000-0000-0000-0000-000000000001'),('00000000-0000-0000-0000-000000000002');
