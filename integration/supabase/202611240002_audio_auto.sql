-- Versioned Auto Clean transport. Additive upgrade of the existing one-job service.
-- Apply only after disposable tests and worker upgrade are ready. No credentials here.
begin;

alter table public.audio_prototype_jobs
 add column request_version integer not null default 1 check(request_version in (1,2)),
 add column options jsonb,
 add column policy_revision text check(policy_revision in ('speech-preserve-v1','manual-clean-v1')),
 add column phase text,
 add column summary jsonb,
 add column manifest jsonb,
 add column reference_path text,
 add column result_path text;
alter table public.audio_prototype_jobs add constraint audio_auto_options_size
 check(options is null or octet_length(options::text)<=8192);
alter table public.audio_prototype_jobs add constraint audio_auto_summary_size
 check(summary is null or (jsonb_typeof(summary)='object' and octet_length(summary::text)<=65536));
alter table public.audio_prototype_jobs add constraint audio_auto_manifest_size
 check(manifest is null or (jsonb_typeof(manifest)='object' and octet_length(manifest::text)<=8192));
alter table public.audio_prototype_jobs add constraint audio_auto_phase
 check(phase is null or phase in ('analyzing','comparing','processing','balancing','checking','publishing','ready'));

create table public.audio_auto_worker_capability (
 singleton boolean primary key default true check(singleton),
 snapshot jsonb not null check(jsonb_typeof(snapshot)='object' and octet_length(snapshot::text)<=16384),
 updated_at timestamptz not null default now()
);
alter table public.audio_auto_worker_capability enable row level security;
revoke all on public.audio_auto_worker_capability from public,anon,authenticated;

create function public.audio_auto_publish_capabilities(snapshot jsonb)
returns void language plpgsql security definer set search_path=public,pg_temp as $$
begin
 if not public.audio_prototype_worker_authorized() then raise exception 'Worker access denied'; end if;
 if snapshot is null or jsonb_typeof(snapshot)<>'object' or octet_length(snapshot::text)>16384
 or snapshot->'version' is distinct from '1'::jsonb or snapshot->'cloud_ai' is distinct from 'false'::jsonb
 or jsonb_typeof(snapshot->'auto') is distinct from 'object'
 or jsonb_typeof(snapshot->'reconstruction') is distinct from 'object'
 or jsonb_typeof(snapshot#>'{auto,available}') is distinct from 'boolean'
 or jsonb_typeof(snapshot#>'{reconstruction,available}') is distinct from 'boolean'
 or jsonb_typeof(snapshot#>'{auto,reason}') is distinct from 'string'
 or jsonb_typeof(snapshot#>'{reconstruction,reason}') is distinct from 'string'
 or length(snapshot#>>'{auto,reason}')>500 or length(snapshot#>>'{reconstruction,reason}')>500
 or exists(select 1 from jsonb_object_keys(snapshot) k where k not in ('version','auto','reconstruction','cloud_ai','engine_revision'))
 or exists(select 1 from jsonb_object_keys(snapshot->'auto') k where k not in ('available','reason'))
 or exists(select 1 from jsonb_object_keys(snapshot->'reconstruction') k where k not in ('available','reason'))
 or (snapshot ? 'engine_revision' and (jsonb_typeof(snapshot->'engine_revision')<>'string' or length(snapshot->>'engine_revision')>100))
 then raise exception 'Invalid audio capability snapshot'; end if;
 insert into public.audio_auto_worker_capability(singleton,snapshot,updated_at) values(true,snapshot,now())
 on conflict(singleton) do update set snapshot=excluded.snapshot,updated_at=excluded.updated_at;
end $$;

create function public.audio_auto_capabilities()
returns jsonb language plpgsql stable security definer set search_path=public,pg_temp as $$
declare cap public.audio_auto_worker_capability; fresh boolean;
begin
 if auth.uid() is null or not public.has_app_access(auth.uid()) then raise exception 'Access denied'; end if;
 select * into cap from public.audio_auto_worker_capability where singleton;
 fresh:=found and cap.updated_at>now()-interval '90 seconds';
 return jsonb_build_object('version',1,'policy','speech-preserve-v1','cloud_ai',false,
 'auto',case when fresh then cap.snapshot->'auto' else jsonb_build_object('available',false,'reason','The private audio processor is offline. Please reconnect shortly.') end,
 'reconstruction',case when fresh then cap.snapshot->'reconstruction' else jsonb_build_object('available',false,'reason','Reconstruction is unavailable while the private processor is offline.') end,
 'updated_at',cap.updated_at,'expires_at',cap.updated_at+interval '90 seconds');
end $$;

create function public.audio_auto_reserve(job_id uuid, options jsonb)
returns uuid language plpgsql security definer set search_path=public,pg_temp as $$
declare existing public.audio_prototype_jobs; clean_options jsonb; text_instruction text;
 cap public.audio_auto_worker_capability; mode_name text; original_name text; content_type text;
begin
 if auth.uid() is null or not public.has_app_access(auth.uid()) then raise exception 'Access denied'; end if;
 if options is null or jsonb_typeof(options)<>'object' or octet_length(options::text)>8192
 or options->'version' is distinct from '1'::jsonb
 or coalesce(options->>'mode','') not in ('auto','manual')
 or coalesce(options->>'delivery','') not in ('natural','podcast')
 or jsonb_typeof(options->'reconstruction') is distinct from 'object'
 or jsonb_typeof(options#>'{reconstruction,allow}') is distinct from 'boolean'
 or not (options#>'{reconstruction,consent_version}' is not null)
 or exists(select 1 from jsonb_object_keys(options) k where k not in ('version','mode','instruction','delivery','reconstruction','original_name','content_type'))
 or exists(select 1 from jsonb_object_keys(options->'reconstruction') k where k not in ('allow','consent_version'))
 then raise exception 'Invalid audio request'; end if;
 mode_name:=options->>'mode';
 original_name:=options->>'original_name'; content_type:=options->>'content_type';
 if jsonb_typeof(options->'original_name') is distinct from 'string' or length(original_name) not between 1 and 255
 or position('/' in original_name)>0 or position(chr(92) in original_name)>0 or original_name ~ '[[:cntrl:]]'
 or jsonb_typeof(options->'content_type') is distinct from 'string'
 or content_type not in ('audio/wav','audio/x-wav','audio/wave','audio/mp4','audio/x-m4a','video/mp4','application/octet-stream')
 then raise exception 'Invalid original metadata'; end if;
 if options#>'{reconstruction,allow}'='true'::jsonb then
  if mode_name<>'auto' or options#>>'{reconstruction,consent_version}' is distinct from 'voice-reconstruction-v1'
  then raise exception 'Invalid reconstruction consent'; end if;
 else
  if options#>'{reconstruction,consent_version}' is distinct from 'null'::jsonb then raise exception 'Invalid reconstruction consent'; end if;
 end if;
 if mode_name='manual' then
  if jsonb_typeof(options->'instruction') is distinct from 'string' or length(btrim(options->>'instruction')) not between 1 and 2000
  then raise exception 'Invalid manual instruction'; end if;
  text_instruction:=btrim(options->>'instruction');
 else
  if options ? 'instruction' then raise exception 'Automatic request cannot contain a manual instruction'; end if;
  text_instruction:='Analyze & Auto Clean';
 end if;
 clean_options:=options;
 if mode_name='manual' then clean_options:=jsonb_set(clean_options,'{instruction}',to_jsonb(text_instruction)); end if;
 perform pg_advisory_xact_lock(824031);
 select * into existing from public.audio_prototype_jobs where id=job_id;
 if found then
  if existing.owner_id<>auth.uid() or existing.request_version<>2 or existing.options is distinct from clean_options then raise exception 'Request conflict'; end if;
  return job_id;
 end if;
 select * into cap from public.audio_auto_worker_capability where singleton;
 if not found then raise exception 'The automatic audio worker is being prepared.'; end if;
 if mode_name='auto' and (cap.updated_at<=now()-interval '90 seconds' or cap.snapshot#>'{auto,available}'<>'true'::jsonb)
 then raise exception 'Automatic cleanup is temporarily unavailable.'; end if;
 if options#>'{reconstruction,allow}'='true'::jsonb and (cap.updated_at<=now()-interval '90 seconds' or cap.snapshot#>'{reconstruction,available}'<>'true'::jsonb)
 then raise exception 'Reconstruction is temporarily unavailable.'; end if;
 perform public.audio_prototype_reserve(job_id,text_instruction);
 update public.audio_prototype_jobs set request_version=2,options=clean_options,
 policy_revision=case when mode_name='auto' then 'speech-preserve-v1' else 'manual-clean-v1' end where id=job_id;
 return job_id;
end $$;

-- Shared claim still owns the only slot. v1 finalization cannot bypass v2 fences.
create or replace function public.audio_prototype_finish(job_id uuid, attempt_id uuid, succeeded boolean, safe_message text)
returns boolean language plpgsql security definer set search_path=public,pg_temp as $$
begin
 if not public.audio_prototype_worker_authorized() then raise exception 'Worker access denied'; end if;
 update public.audio_prototype_jobs set state=case when cancel_requested or not public.has_app_access(owner_id) then 'cancelled'
 when succeeded then 'completed' else 'failed' end,
 message=case when cancel_requested then 'Cancelled.' else left(safe_message,700) end
 where id=job_id and attempt=attempt_id and request_version=1 and state='running' and expires_at>now();
 return found;
end $$;

create function public.audio_auto_heartbeat(job_id uuid, attempt_id uuid, phase text)
returns boolean language plpgsql security definer set search_path=public,pg_temp as $$
begin
 if not public.audio_prototype_worker_authorized() then raise exception 'Worker access denied'; end if;
 if phase is null or phase not in ('analyzing','comparing','processing','balancing','checking','publishing') then raise exception 'Invalid processing phase'; end if;
 update public.audio_prototype_jobs j set heartbeat_at=now(),phase=audio_auto_heartbeat.phase,
 message=case audio_auto_heartbeat.phase when 'analyzing' then 'Analyzing your recording.' when 'comparing' then 'Comparing suitable treatments.'
 when 'processing' then 'Cleaning your recording privately.' when 'balancing' then 'Balancing speech levels.' when 'checking' then 'Checking the final audio.' else 'Preparing your result.' end
 where j.id=job_id and j.attempt=attempt_id and j.request_version=2 and j.state='running' and not j.cancel_requested
 and j.expires_at>now() and public.has_app_access(j.owner_id);
 return found;
end $$;

create function public.audio_auto_finish(job_id uuid, attempt_id uuid, succeeded boolean, safe_message text, summary jsonb, manifest jsonb)
returns boolean language plpgsql security definer set search_path=public,pg_temp as $$
declare job public.audio_prototype_jobs; prefix text; ref_path text; out_path text; ref_bytes bigint; out_bytes bigint; input_bytes bigint;
 count_objects integer; total_bytes numeric; reconstruction_applied boolean;
begin
 if not public.audio_prototype_worker_authorized() then raise exception 'Worker access denied'; end if;
 select * into job from public.audio_prototype_jobs where id=job_id for update;
 if not found or job.attempt is distinct from attempt_id or job.request_version<>2 or job.state<>'running' or job.expires_at<=now() then return false; end if;
 if job.cancel_requested or not public.has_app_access(job.owner_id) then
  update public.audio_prototype_jobs set state='cancelled',message='Cancelled.',phase=null where id=job_id;
  return true;
 end if;
 if succeeded is null then raise exception 'Invalid completion status'; end if;
 if not succeeded then
  update public.audio_prototype_jobs set state='failed',message=left(coalesce(safe_message,'Processing interrupted. Your original is preserved.'),700),phase=null where id=job_id;
  return true;
 end if;
 if summary is null or jsonb_typeof(summary)<>'object' or octet_length(summary::text)>65536
 or summary->'version' is distinct from '1'::jsonb
 or summary->>'policy_revision' is distinct from job.policy_revision
 or manifest is null or jsonb_typeof(manifest)<>'object' or octet_length(manifest::text)>8192
 or manifest->'version' is distinct from '1'::jsonb
 or coalesce(manifest->>'outcome','') not in ('processed','preserved_original')
 or jsonb_typeof(manifest->'reconstruction_applied') is distinct from 'boolean'
 or summary->'outcome' is distinct from manifest->'outcome'
 or summary->'reconstruction_applied' is distinct from manifest->'reconstruction_applied'
 or exists(select 1 from jsonb_object_keys(manifest) k where k not in ('version','outcome','reference','result','audio','reconstruction_applied','source_sha256'))
 or (manifest ? 'source_sha256' and (jsonb_typeof(manifest->'source_sha256')<>'string' or coalesce(manifest->>'source_sha256','') !~ '^[a-f0-9]{64}$'))
 then raise exception 'Invalid audio result summary'; end if;
 reconstruction_applied:=(manifest->>'reconstruction_applied')::boolean;
 if reconstruction_applied and (job.options#>'{reconstruction,allow}' is distinct from 'true'::jsonb or job.options#>>'{reconstruction,consent_version}' is distinct from 'voice-reconstruction-v1')
 then raise exception 'Reconstruction was not authorized'; end if;
 if jsonb_typeof(manifest->'reference') is distinct from 'object' or jsonb_typeof(manifest->'result') is distinct from 'object'
 or jsonb_typeof(manifest->'audio') is distinct from 'object'
 or exists(select 1 from jsonb_object_keys(manifest->'reference') k where k not in ('path','bytes','sha256'))
 or exists(select 1 from jsonb_object_keys(manifest->'result') k where k not in ('path','bytes','sha256'))
 or exists(select 1 from jsonb_object_keys(manifest->'audio') k where k not in ('sample_rate','frames','channels'))
 or jsonb_typeof(manifest#>'{reference,path}') is distinct from 'string'
 or jsonb_typeof(manifest#>'{result,path}') is distinct from 'string'
 or jsonb_typeof(manifest#>'{reference,sha256}') is distinct from 'string'
 or jsonb_typeof(manifest#>'{result,sha256}') is distinct from 'string'
 or jsonb_typeof(manifest#>'{reference,bytes}') is distinct from 'number'
 or jsonb_typeof(manifest#>'{result,bytes}') is distinct from 'number'
 or jsonb_typeof(manifest#>'{audio,sample_rate}') is distinct from 'number'
 or jsonb_typeof(manifest#>'{audio,frames}') is distinct from 'number'
 or jsonb_typeof(manifest#>'{audio,channels}') is distinct from 'number'
 or coalesce(manifest#>>'{reference,sha256}','') !~ '^[a-f0-9]{64}$'
 or coalesce(manifest#>>'{result,sha256}','') !~ '^[a-f0-9]{64}$'
 or coalesce(manifest#>>'{reference,bytes}','') !~ '^[0-9]{1,9}$'
 or coalesce(manifest#>>'{result,bytes}','') !~ '^[0-9]{1,9}$'
 or coalesce(manifest#>>'{audio,sample_rate}','') !~ '^[0-9]{4,5}$'
 or coalesce(manifest#>>'{audio,frames}','') !~ '^[0-9]{1,8}$'
 or coalesce(manifest#>>'{audio,channels}','') !~ '^[12]$'
 then raise exception 'Invalid audio artifact manifest'; end if;
 if (manifest#>>'{audio,sample_rate}')::int not between 8000 and 48000
 or (manifest#>>'{audio,frames}')::bigint not between 1 and 5760000
 or (manifest#>>'{audio,frames}')::numeric/(manifest#>>'{audio,sample_rate}')::numeric>120
 then raise exception 'Invalid output timeline'; end if;
 prefix:=job.owner_id::text||'/'||job.id::text||'/'||attempt_id::text||'/';
 ref_path:=manifest#>>'{reference,path}'; out_path:=manifest#>>'{result,path}';
 ref_bytes:=(manifest#>>'{reference,bytes}')::bigint; out_bytes:=(manifest#>>'{result,bytes}')::bigint;
 if ref_path is distinct from prefix||'reference.wav' or out_path not in (prefix||'reference.wav',prefix||'result.wav')
 or ref_bytes not between 44 and 67108864 or out_bytes not between 44 and 67108864
 then raise exception 'Artifact escaped current attempt'; end if;
 if manifest->>'outcome'='preserved_original' then
  if out_path<>ref_path or reconstruction_applied or manifest->'reference' is distinct from manifest->'result'
  then raise exception 'Invalid original-preservation result'; end if;
 elsif out_path=ref_path then raise exception 'Processed output must be distinct'; end if;
 if not exists(select 1 from storage.objects where bucket_id='audio-generated' and name=ref_path and coalesce(metadata->>'size','')=ref_bytes::text)
 or not exists(select 1 from storage.objects where bucket_id='audio-generated' and name=out_path and coalesce(metadata->>'size','')=out_bytes::text)
 then raise exception 'Verified output objects are missing'; end if;
 select count(*),coalesce(sum(case when coalesce(metadata->>'size','') ~ '^[0-9]{1,12}$' then (metadata->>'size')::numeric else 1e20 end),0)
 into count_objects,total_bytes from storage.objects where bucket_id='audio-generated' and name like job.owner_id::text||'/'||job.id::text||'/%';
 select case when coalesce(metadata->>'size','') ~ '^[0-9]{1,12}$' then (metadata->>'size')::bigint else 0 end into input_bytes
 from storage.objects where bucket_id='audio-prototype' and name=job.owner_id::text||'/'||job.id::text||'/input.wav';
 if input_bytes is null or input_bytes not between 1 and 20971520 or count_objects>2 or total_bytes+input_bytes+octet_length(summary::text)>167772160
 then raise exception 'Audio artifact storage budget exceeded'; end if;
 update public.audio_prototype_jobs set state='completed',message=left(coalesce(safe_message,'Your recording is ready.'),700),phase='ready',
 summary=audio_auto_finish.summary,manifest=audio_auto_finish.manifest,reference_path=ref_path,result_path=out_path where id=job_id;
 return true;
end $$;

-- Same scoped credential, exact current-attempt paths only; never general Storage access.
create function public.audio_auto_generated_object(object_name text, uploading boolean)
returns boolean language sql stable security definer set search_path=public,pg_temp as $$
 select case when uploading then public.audio_prototype_worker_authorized() and exists(
  select 1 from public.audio_prototype_jobs j where j.request_version=2 and j.state='running' and not j.cancel_requested
  and j.expires_at>now() and public.has_app_access(j.owner_id)
  and object_name in (j.owner_id::text||'/'||j.id::text||'/'||j.attempt::text||'/reference.wav',j.owner_id::text||'/'||j.id::text||'/'||j.attempt::text||'/result.wav'))
 else auth.uid() is not null and public.has_app_access(auth.uid()) and exists(
  select 1 from public.audio_prototype_jobs j where j.request_version=2 and j.owner_id=auth.uid() and j.state='completed'
  and j.expires_at>now() and object_name in (j.reference_path,j.result_path)) end
$$;

create or replace function public.audio_prototype_worker_object(object_name text, uploading boolean)
returns boolean language sql stable security definer set search_path=public,pg_temp as $$
 select public.audio_prototype_worker_authorized() and exists(
 select 1 from public.audio_prototype_jobs j where j.state='running' and not j.cancel_requested
 and j.expires_at>now() and public.has_app_access(j.owner_id)
 and ((not uploading and object_name=j.owner_id::text||'/'||j.id::text||'/input.wav')
 or (uploading and j.request_version=1 and object_name=j.owner_id::text||'/'||j.id::text||'/output.wav')))
$$;
create or replace function public.audio_prototype_owner_object(object_name text, uploading boolean)
returns boolean language sql stable security definer set search_path=public,pg_temp as $$
 select auth.uid() is not null and public.has_app_access(auth.uid()) and exists(
 select 1 from public.audio_prototype_jobs j where j.owner_id=auth.uid() and j.expires_at>now()
 and ((uploading and j.state='uploading' and object_name=j.owner_id::text||'/'||j.id::text||'/input.wav')
 or (not uploading and (object_name=j.owner_id::text||'/'||j.id::text||'/input.wav'
 or (j.request_version=1 and j.state='completed' and object_name=j.owner_id::text||'/'||j.id::text||'/output.wav')))))
$$;

-- Expired terminal/abandoned audio only. Uncertain running work is never cleaned.
create function public.audio_auto_expired_object(bucket text, object_name text)
returns boolean language sql stable security definer set search_path=public,pg_temp as $$
 select public.audio_prototype_worker_authorized() and bucket in ('audio-prototype','audio-generated') and exists(
 select 1 from public.audio_prototype_jobs j where j.expires_at<=now() and j.state<>'running'
 and ((bucket='audio-prototype' and object_name in (j.owner_id::text||'/'||j.id::text||'/input.wav',j.owner_id::text||'/'||j.id::text||'/output.wav'))
 or (bucket='audio-generated' and left(object_name,length(j.owner_id::text||'/'||j.id::text||'/'))=j.owner_id::text||'/'||j.id::text||'/'
 and substring(object_name from length(j.owner_id::text||'/'||j.id::text||'/')+1) ~ '^[a-f0-9-]{36}/(reference|result)[.]wav$')))
$$;
create function public.audio_auto_cleanup_candidates(limit_count integer default 32)
returns table(bucket_id text,name text) language plpgsql security definer set search_path=public,pg_temp as $$
begin
 if not public.audio_prototype_worker_authorized() then raise exception 'Worker access denied'; end if;
 if limit_count is null or limit_count not between 1 and 100 then raise exception 'Invalid cleanup batch'; end if;
 return query select o.bucket_id,o.name from storage.objects o where public.audio_auto_expired_object(o.bucket_id,o.name)
 order by o.bucket_id,o.name limit limit_count;
end $$;

create function public.audio_auto_purge_expired(limit_count integer default 32)
returns integer language plpgsql security definer set search_path=public,pg_temp as $$
declare affected integer;
begin
 if not public.audio_prototype_worker_authorized() then raise exception 'Worker access denied'; end if;
 if limit_count is null or limit_count not between 1 and 100 then raise exception 'Invalid cleanup batch'; end if;
 with candidates as (
  select j.id from public.audio_prototype_jobs j where j.expires_at<=now() and j.state<>'running'
  and (j.options is not null or j.summary is not null or j.instruction<>'Expired recording removed.')
  and not exists(select 1 from storage.objects o where o.bucket_id in ('audio-prototype','audio-generated')
   and left(o.name,length(j.owner_id::text||'/'||j.id::text||'/'))=j.owner_id::text||'/'||j.id::text||'/')
  order by j.expires_at limit limit_count for update skip locked
 ) update public.audio_prototype_jobs j set instruction='Expired recording removed.',options=null,summary=null,manifest=null,
 reference_path=null,result_path=null,phase=null,message='Expired recording removed.',
 state=case when j.state in ('uploading','queued') then 'cancelled' else j.state end
 from candidates c where j.id=c.id;
 get diagnostics affected=row_count;
 return affected;
end $$;

update storage.buckets set allowed_mime_types=array['audio/wav','audio/x-wav','audio/wave','audio/mp4','audio/x-m4a','video/mp4','application/octet-stream'] where id='audio-prototype';
insert into storage.buckets(id,name,public,file_size_limit,allowed_mime_types)
 values('audio-generated','audio-generated',false,67108864,array['audio/wav','audio/x-wav']);
create policy audio_generated_insert on storage.objects for insert to anon
 with check(bucket_id='audio-generated' and public.audio_auto_generated_object(name,true));
create policy audio_generated_read on storage.objects for select to authenticated
 using(bucket_id='audio-generated' and public.audio_auto_generated_object(name,false));
create policy audio_generated_insert_guard on storage.objects as restrictive for insert to anon,authenticated
 with check(bucket_id<>'audio-generated' or public.audio_auto_generated_object(name,true));
create policy audio_generated_read_guard on storage.objects as restrictive for select to anon,authenticated
 using(bucket_id<>'audio-generated' or public.audio_auto_generated_object(name,false) or public.audio_auto_expired_object(bucket_id,name));
create policy audio_generated_update_guard on storage.objects as restrictive for update to anon,authenticated
 using(bucket_id<>'audio-generated') with check(bucket_id<>'audio-generated');
create policy audio_cleanup_read on storage.objects for select to anon
 using(public.audio_auto_expired_object(bucket_id,name));
create policy audio_cleanup_delete on storage.objects for delete to anon
 using(public.audio_auto_expired_object(bucket_id,name));
-- Restrictive policies must also defeat unrelated permissive delete/read policies.
drop policy audio_delete_guard on storage.objects;
create policy audio_delete_guard on storage.objects as restrictive for delete to anon,authenticated
 using(bucket_id not in ('audio-prototype','audio-generated') or public.audio_auto_expired_object(bucket_id,name));
drop policy audio_select_guard on storage.objects;
create policy audio_select_guard on storage.objects as restrictive for select to anon,authenticated
 using(bucket_id<>'audio-prototype' or public.audio_prototype_worker_object(name,false) or public.audio_prototype_owner_object(name,false) or public.audio_auto_expired_object(bucket_id,name));

revoke all on function public.audio_auto_publish_capabilities(jsonb),public.audio_auto_capabilities(),public.audio_auto_reserve(uuid,jsonb),public.audio_auto_heartbeat(uuid,uuid,text),public.audio_auto_finish(uuid,uuid,boolean,text,jsonb,jsonb),public.audio_auto_generated_object(text,boolean),public.audio_auto_expired_object(text,text),public.audio_auto_cleanup_candidates(integer),public.audio_auto_purge_expired(integer) from public,anon,authenticated;
grant execute on function public.audio_auto_capabilities(),public.audio_auto_reserve(uuid,jsonb) to authenticated;
grant execute on function public.audio_auto_publish_capabilities(jsonb),public.audio_auto_heartbeat(uuid,uuid,text),public.audio_auto_finish(uuid,uuid,boolean,text,jsonb,jsonb),public.audio_auto_cleanup_candidates(integer),public.audio_auto_purge_expired(integer) to anon,service_role;
grant execute on function public.audio_auto_generated_object(text,boolean),public.audio_auto_expired_object(text,text) to anon,authenticated,service_role;
notify pgrst, 'reload schema';
commit;
