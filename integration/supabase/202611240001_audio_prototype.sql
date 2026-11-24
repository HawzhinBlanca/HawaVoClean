-- One-job prototype. Apply only after live project limits are recorded.
begin;
create table public.audio_prototype_worker_config (
 singleton boolean primary key default true check(singleton),
 token_sha256 text not null check(token_sha256 ~ '^[a-f0-9]{64}$')
);
revoke all on public.audio_prototype_worker_config from public,anon,authenticated;
alter table public.audio_prototype_worker_config enable row level security;
create function public.audio_prototype_worker_authorized()
returns boolean language sql stable security definer set search_path=public,pg_temp as $$
 select exists(select 1 from public.audio_prototype_worker_config where token_sha256=
 encode(sha256(convert_to(coalesce(nullif(current_setting('request.headers',true),'')::jsonb->>'x-hawa-audio-worker',''),'UTF8')),'hex'))
$$;
create table public.audio_prototype_jobs (
 id uuid primary key, owner_id uuid not null references auth.users(id),
 instruction text not null check(length(instruction) between 1 and 2000),
 state text not null default 'uploading' check(state in
 ('uploading','queued','running','completed','failed','cancelled')),
 message text not null default 'Upload your WAV recording.',
 created_at timestamptz not null default now(),
 expires_at timestamptz not null default now()+interval '24 hours',
 heartbeat_at timestamptz, attempt uuid, cancel_requested boolean not null default false
);
alter table public.audio_prototype_jobs enable row level security;
revoke all on public.audio_prototype_jobs from anon, authenticated;
grant select on public.audio_prototype_jobs to authenticated;
grant all on public.audio_prototype_jobs to service_role;
create policy audio_read on public.audio_prototype_jobs for select to authenticated
 using(owner_id=auth.uid() and public.has_app_access(auth.uid()) and expires_at>now());

create function public.audio_prototype_reserve(job_id uuid, instruction_text text)
returns uuid language plpgsql security definer set search_path=public,pg_temp as $$
declare existing public.audio_prototype_jobs;
begin
 if auth.uid() is null or not public.has_app_access(auth.uid()) then raise exception 'Access denied'; end if;
 perform pg_advisory_xact_lock(824031);
 -- Abandoned upload reservations must not hold the sole slot forever. Never
 -- recycle uncertain running work: only an operator can resolve that attempt.
 update public.audio_prototype_jobs set state='failed',message='Upload reservation expired. Please upload again.'
 where state='uploading' and created_at<now()-interval '10 minutes';
 update public.audio_prototype_jobs set state='cancelled',message='Job expired or access was revoked.'
 where state='queued' and (expires_at<=now() or not public.has_app_access(owner_id));
 select * into existing from public.audio_prototype_jobs where id=job_id;
 if found then
  if existing.owner_id<>auth.uid() or existing.instruction<>instruction_text then raise exception 'Request conflict'; end if;
  return job_id;
 end if;
 if exists(select 1 from public.audio_prototype_jobs where state in ('uploading','queued','running')) then
  raise exception 'The prototype is busy. Try again when the current job finishes.';
 end if;
 insert into public.audio_prototype_jobs(id,owner_id,instruction) values(job_id,auth.uid(),instruction_text);
 return job_id;
end $$;

create function public.audio_prototype_submit(job_id uuid)
returns void language plpgsql security definer set search_path=public,pg_temp as $$
begin
 if auth.uid() is null or not public.has_app_access(auth.uid()) then raise exception 'Access denied'; end if;
 if not exists(select 1 from storage.objects where bucket_id='audio-prototype'
  and name=auth.uid()::text||'/'||job_id::text||'/input.wav') then raise exception 'Upload missing'; end if;
 update public.audio_prototype_jobs set state='queued',message='Waiting for the private audio processor.'
 where id=job_id and owner_id=auth.uid() and state='uploading' and expires_at>now();
 if not found and not exists(select 1 from public.audio_prototype_jobs where id=job_id and owner_id=auth.uid() and state in ('queued','running','completed')) then raise exception 'Job unavailable'; end if;
end $$;

create function public.audio_prototype_cancel(job_id uuid)
returns void language plpgsql security definer set search_path=public,pg_temp as $$
begin
 if auth.uid() is null or not public.has_app_access(auth.uid()) then raise exception 'Access denied'; end if;
 update public.audio_prototype_jobs set cancel_requested=true,
 state=case when state in ('uploading','queued') then 'cancelled' else state end,
 message='Cancellation requested.'
 where id=job_id and owner_id=auth.uid() and state in ('uploading','queued','running');
end $$;

create function public.audio_prototype_claim()
returns setof public.audio_prototype_jobs language plpgsql security definer set search_path=public,pg_temp as $$
begin
 if not public.audio_prototype_worker_authorized() then raise exception 'Worker access denied'; end if;
 perform pg_advisory_xact_lock(824031);
 -- Never automatically overlap an uncertain running attempt after lease expiry.
 if exists(select 1 from public.audio_prototype_jobs where state='running') then return; end if;
 return query update public.audio_prototype_jobs set state='running',attempt=gen_random_uuid(),
 heartbeat_at=now(),message='Validating recording and local instruction.'
 where id=(select id from public.audio_prototype_jobs where state='queued' and expires_at>now()
 and public.has_app_access(owner_id) order by created_at limit 1 for update skip locked) returning *;
end $$;

create function public.audio_prototype_finish(job_id uuid, attempt_id uuid, succeeded boolean, safe_message text)
returns boolean language plpgsql security definer set search_path=public,pg_temp as $$
begin
 if not public.audio_prototype_worker_authorized() then raise exception 'Worker access denied'; end if;
 update public.audio_prototype_jobs set state=case when cancel_requested or not public.has_app_access(owner_id) then 'cancelled'
 when succeeded then 'completed' else 'failed' end,
 message=case when cancel_requested then 'Cancelled.' else left(safe_message,700) end
 where id=job_id and attempt=attempt_id and state='running' and expires_at>now();
 return found;
end $$;

create function public.audio_prototype_heartbeat(job_id uuid, attempt_id uuid)
returns boolean language plpgsql security definer set search_path=public,pg_temp as $$
begin
 if not public.audio_prototype_worker_authorized() then raise exception 'Worker access denied'; end if;
 update public.audio_prototype_jobs set heartbeat_at=now(),message='Cleaning your recording privately.'
 where id=job_id and attempt=attempt_id and state='running' and not cancel_requested
 and expires_at>now() and public.has_app_access(owner_id);
 return found;
end $$;

revoke all on function public.audio_prototype_reserve(uuid,text), public.audio_prototype_submit(uuid), public.audio_prototype_cancel(uuid), public.audio_prototype_claim(), public.audio_prototype_finish(uuid,uuid,boolean,text),public.audio_prototype_heartbeat(uuid,uuid) from public,anon,authenticated;
grant execute on function public.audio_prototype_reserve(uuid,text), public.audio_prototype_submit(uuid),public.audio_prototype_cancel(uuid) to authenticated;
grant execute on function public.audio_prototype_claim(),public.audio_prototype_finish(uuid,uuid,boolean,text),public.audio_prototype_heartbeat(uuid,uuid) to service_role,anon;

create function public.audio_prototype_worker_object(object_name text, uploading boolean)
returns boolean language sql stable security definer set search_path=public,pg_temp as $$
 select public.audio_prototype_worker_authorized() and exists(
 select 1 from public.audio_prototype_jobs j where j.state='running' and not j.cancel_requested
 and j.expires_at>now() and public.has_app_access(j.owner_id)
 and object_name=j.owner_id::text||'/'||j.id::text||case when uploading then '/output.wav' else '/input.wav' end)
$$;
create function public.audio_prototype_owner_object(object_name text, uploading boolean)
returns boolean language sql stable security definer set search_path=public,pg_temp as $$
 select auth.uid() is not null and public.has_app_access(auth.uid()) and exists(
 select 1 from public.audio_prototype_jobs j where j.owner_id=auth.uid() and j.expires_at>now()
 and ((uploading and j.state='uploading' and object_name=j.owner_id::text||'/'||j.id::text||'/input.wav')
 or (not uploading and (object_name=j.owner_id::text||'/'||j.id::text||'/input.wav'
 or (j.state='completed' and object_name=j.owner_id::text||'/'||j.id::text||'/output.wav')))))
$$;
revoke all on function public.audio_prototype_owner_object(text,boolean) from public;
grant execute on function public.audio_prototype_owner_object(text,boolean) to anon,authenticated;
revoke all on function public.audio_prototype_worker_authorized(),public.audio_prototype_worker_object(text,boolean) from public;
grant execute on function public.audio_prototype_worker_authorized(),public.audio_prototype_worker_object(text,boolean) to anon,authenticated,service_role;
create policy audio_worker_read on storage.objects for select to anon
 using(bucket_id='audio-prototype' and public.audio_prototype_worker_object(name,false));
create policy audio_worker_write on storage.objects for insert to anon
 with check(bucket_id='audio-prototype' and public.audio_prototype_worker_object(name,true));
insert into storage.buckets(id,name,public,file_size_limit,allowed_mime_types)
 values('audio-prototype','audio-prototype',false,20971520,array['audio/wav','audio/x-wav']);
create policy audio_upload on storage.objects for insert to authenticated with check(
 bucket_id='audio-prototype' and public.has_app_access(auth.uid()) and exists(
 select 1 from public.audio_prototype_jobs j where j.owner_id=auth.uid() and j.state='uploading'
 and j.expires_at>now() and name=j.owner_id::text||'/'||j.id::text||'/input.wav'));
create policy audio_download on storage.objects for select to authenticated using(
 bucket_id='audio-prototype' and public.has_app_access(auth.uid()) and exists(
 select 1 from public.audio_prototype_jobs j where j.owner_id=auth.uid() and j.expires_at>now()
 and (name=j.owner_id::text||'/'||j.id::text||'/input.wav' or
 (j.state='completed' and name=j.owner_id::text||'/'||j.id::text||'/output.wav'))));
-- Existing unrelated permissive Storage policies must never widen this bucket.
create policy audio_insert_guard on storage.objects as restrictive for insert to anon,authenticated
 with check(bucket_id<>'audio-prototype' or public.audio_prototype_worker_object(name,true) or public.audio_prototype_owner_object(name,true));
create policy audio_select_guard on storage.objects as restrictive for select to anon,authenticated
 using(bucket_id<>'audio-prototype' or public.audio_prototype_worker_object(name,false) or public.audio_prototype_owner_object(name,false));
create policy audio_update_guard on storage.objects as restrictive for update to anon,authenticated
 using(bucket_id<>'audio-prototype') with check(bucket_id<>'audio-prototype');
create policy audio_delete_guard on storage.objects as restrictive for delete to anon,authenticated
 using(bucket_id<>'audio-prototype');
commit;
