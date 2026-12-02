-- Local natural-language audio editing, additive to the verified v1/v2 service.
-- Apply only after disposable tests and the version-aware worker are ready.
begin;
alter table public.audio_prototype_jobs drop constraint audio_prototype_jobs_request_version_check;
alter table public.audio_prototype_jobs add constraint audio_prototype_jobs_request_version_check check(request_version in (1,2,3));
alter table public.audio_prototype_jobs drop constraint audio_prototype_jobs_policy_revision_check;
alter table public.audio_prototype_jobs add constraint audio_prototype_jobs_policy_revision_check
 check(policy_revision in ('speech-preserve-v1','manual-clean-v1','local-audio-edit-v1'));
alter table public.audio_prototype_jobs drop constraint audio_auto_phase;
alter table public.audio_prototype_jobs add constraint audio_auto_phase check(phase is null or phase in
 ('analyzing','comparing','processing','balancing','checking','publishing','ready','understanding','loading','separating','cleaning'));

create table public.audio_edit_worker_capability (
 singleton boolean primary key default true check(singleton),
 snapshot jsonb not null check(jsonb_typeof(snapshot)='object' and octet_length(snapshot::text)<=16384),
 updated_at timestamptz not null default now()
);
alter table public.audio_edit_worker_capability enable row level security;
revoke all on public.audio_edit_worker_capability from public,anon,authenticated;

create function public.audio_edit_publish_capabilities(snapshot jsonb)
returns void language plpgsql security definer set search_path=public,pg_temp as $$
begin
 if not public.audio_prototype_worker_authorized() then raise exception 'Worker access denied'; end if;
 if snapshot is null or jsonb_typeof(snapshot)<>'object' or octet_length(snapshot::text)>16384
 or snapshot->'version' is distinct from '1'::jsonb or snapshot->'cloud_ai' is distinct from 'false'::jsonb
 or jsonb_typeof(snapshot->'chat') is distinct from 'object' or jsonb_typeof(snapshot->'separation') is distinct from 'object'
 or jsonb_typeof(snapshot#>'{chat,available}') is distinct from 'boolean'
 or jsonb_typeof(snapshot#>'{separation,available}') is distinct from 'boolean'
 or jsonb_typeof(snapshot#>'{chat,reason}') is distinct from 'string'
 or jsonb_typeof(snapshot#>'{separation,reason}') is distinct from 'string'
 or length(snapshot#>>'{chat,reason}')>500 or length(snapshot#>>'{separation,reason}')>500
 or exists(select 1 from jsonb_object_keys(snapshot) k where k not in ('version','cloud_ai','chat','separation','engine_revision'))
 or exists(select 1 from jsonb_object_keys(snapshot->'chat') k where k not in ('available','reason'))
 or exists(select 1 from jsonb_object_keys(snapshot->'separation') k where k not in ('available','reason'))
 or (snapshot ? 'engine_revision' and (jsonb_typeof(snapshot->'engine_revision')<>'string' or length(snapshot->>'engine_revision')>100))
 then raise exception 'Invalid local audio capability snapshot'; end if;
 insert into public.audio_edit_worker_capability(singleton,snapshot,updated_at) values(true,snapshot,now())
 on conflict(singleton) do update set snapshot=excluded.snapshot,updated_at=excluded.updated_at;
end $$;

create function public.audio_edit_capabilities()
returns jsonb language plpgsql stable security definer set search_path=public,pg_temp as $$
declare cap public.audio_edit_worker_capability; fresh boolean;
begin
 if auth.uid() is null or not public.has_app_access(auth.uid()) then raise exception 'Access denied'; end if;
 select * into cap from public.audio_edit_worker_capability where singleton;
 fresh:=found and cap.updated_at>now()-interval '90 seconds';
 return jsonb_build_object('version',1,'policy','local-audio-edit-v1','cloud_ai',false,
 'chat',case when fresh then cap.snapshot->'chat' else jsonb_build_object('available',false,'reason','The private audio assistant is offline. Please reconnect shortly.') end,
 'separation',case when fresh then cap.snapshot->'separation' else jsonb_build_object('available',false,'reason','Local sound separation is unavailable while the private processor is offline.') end,
 'limits',jsonb_build_object('max_source_bytes',20971520,'max_seconds',120,'max_generated_bytes',67108864,'max_job_bytes',167772160),
 'updated_at',cap.updated_at,'expires_at',cap.updated_at+interval '90 seconds');
end $$;

create function public.audio_edit_reserve(job_id uuid, options jsonb)
returns uuid language plpgsql security definer set search_path=public,pg_temp as $$
declare existing public.audio_prototype_jobs; cap public.audio_edit_worker_capability;
 clean_options jsonb; instruction_text text; item jsonb;
begin
 if auth.uid() is null or not public.has_app_access(auth.uid()) then raise exception 'Access denied'; end if;
 if options is null or jsonb_typeof(options)<>'object' or octet_length(options::text)>8192
 or options->'version' is distinct from '1'::jsonb or options->'mode' is distinct from '"edit"'::jsonb
 or jsonb_typeof(options->'instruction') is distinct from 'string'
 or length(btrim(options->>'instruction')) not between 1 and 2000
 or exists(select 1 from jsonb_object_keys(options) k where k not in ('version','mode','instruction','original_name','content_type','history'))
 then raise exception 'Invalid local audio request'; end if;
 if jsonb_typeof(options->'original_name') is distinct from 'string' or length(options->>'original_name') not between 1 and 255
 or position('/' in options->>'original_name')>0 or position(chr(92) in options->>'original_name')>0
 or options->>'original_name' ~ '[[:cntrl:]]'
 or jsonb_typeof(options->'content_type') is distinct from 'string'
 or options->>'content_type' not in ('audio/wav','audio/x-wav','audio/wave','audio/mp4','audio/x-m4a','video/mp4','application/octet-stream')
 then raise exception 'Invalid original metadata'; end if;
 if options ? 'history' then
  if jsonb_typeof(options->'history')<>'array' or jsonb_array_length(options->'history')>4 then raise exception 'Invalid audio conversation'; end if;
  for item in select value from jsonb_array_elements(options->'history') loop
   if jsonb_typeof(item)<>'object' or item->>'role' not in ('user','assistant')
   or jsonb_typeof(item->'role') is distinct from 'string'
   or jsonb_typeof(item->'content') is distinct from 'string' or length(item->>'content') not between 1 and 1000
   or exists(select 1 from jsonb_object_keys(item) k where k not in ('role','content'))
   then raise exception 'Invalid audio conversation'; end if;
  end loop;
 end if;
 instruction_text:=btrim(options->>'instruction');
 clean_options:=jsonb_set(options,'{instruction}',to_jsonb(instruction_text));
 perform pg_advisory_xact_lock(824031);
 select * into existing from public.audio_prototype_jobs where id=job_id;
 if found then
  if existing.owner_id<>auth.uid() or existing.request_version<>3 or existing.options is distinct from clean_options then raise exception 'Request conflict'; end if;
  return job_id;
 end if;
 select * into cap from public.audio_edit_worker_capability where singleton;
 if not found or cap.updated_at<=now()-interval '90 seconds'
 or cap.snapshot#>'{chat,available}' is distinct from 'true'::jsonb
 or cap.snapshot#>'{separation,available}' is distinct from 'true'::jsonb
 then raise exception 'The local audio assistant is temporarily unavailable.'; end if;
 perform public.audio_prototype_reserve(job_id,instruction_text);
 update public.audio_prototype_jobs set request_version=3,options=clean_options,policy_revision='local-audio-edit-v1' where id=job_id;
 return job_id;
end $$;

-- An older worker must leave a new request queued rather than misinterpreting it.
create or replace function public.audio_prototype_claim()
returns setof public.audio_prototype_jobs language plpgsql security definer set search_path=public,pg_temp as $$
declare max_version integer;
begin
 if not public.audio_prototype_worker_authorized() then raise exception 'Worker access denied'; end if;
 max_version:=case when coalesce(nullif(current_setting('request.headers',true),'')::jsonb->>'x-hawa-audio-version','')='3' then 3 else 2 end;
 perform pg_advisory_xact_lock(824031);
 if exists(select 1 from public.audio_prototype_jobs where state='running') then return; end if;
 return query update public.audio_prototype_jobs set state='running',attempt=gen_random_uuid(),
 heartbeat_at=now(),message='Validating recording and local instruction.'
 where id=(select id from public.audio_prototype_jobs where state='queued' and request_version<=max_version
 and expires_at>now() and public.has_app_access(owner_id) order by created_at limit 1 for update skip locked) returning *;
end $$;

create function public.audio_edit_heartbeat(job_id uuid, attempt_id uuid, phase text)
returns boolean language plpgsql security definer set search_path=public,pg_temp as $$
begin
 if not public.audio_prototype_worker_authorized() then raise exception 'Worker access denied'; end if;
 if phase is null or phase not in ('understanding','loading','separating','cleaning','checking','publishing') then raise exception 'Invalid processing phase'; end if;
 update public.audio_prototype_jobs j set heartbeat_at=now(),phase=audio_edit_heartbeat.phase,
 message=case audio_edit_heartbeat.phase when 'understanding' then 'Understanding your audio request locally.'
 when 'loading' then 'Loading the local sound model.' when 'separating' then 'Separating the requested sound privately.'
 when 'cleaning' then 'Cleaning the selected audio privately.' when 'checking' then 'Checking the final audio.' else 'Preparing your result.' end
 where j.id=job_id and j.attempt=attempt_id and j.request_version=3 and j.state='running' and not j.cancel_requested
 and j.expires_at>now() and public.has_app_access(j.owner_id);
 return found;
end $$;

create function public.audio_edit_finish(job_id uuid, attempt_id uuid, succeeded boolean, safe_message text, summary jsonb, manifest jsonb)
returns boolean language plpgsql security definer set search_path=public,pg_temp as $$
declare job public.audio_prototype_jobs; prefix text; ref_path text; out_path text; complement_path text;
 role_name text; artifact jsonb; expected_path text; artifact_bytes bigint; input_bytes bigint;
 count_objects integer; total_bytes numeric; operation text; outcome text; clarification boolean;
begin
 if not public.audio_prototype_worker_authorized() then raise exception 'Worker access denied'; end if;
 select * into job from public.audio_prototype_jobs where id=job_id for update;
 if not found or job.attempt is distinct from attempt_id or job.request_version<>3 or job.state<>'running' or job.expires_at<=now() then return false; end if;
 if job.cancel_requested or not public.has_app_access(job.owner_id) then
  update public.audio_prototype_jobs set state='cancelled',message='Cancelled.',phase=null where id=job_id;
  return true;
 end if;
 if succeeded is null then raise exception 'Invalid completion status'; end if;
 if not succeeded then
  clarification:=summary is not null and jsonb_typeof(summary)='object' and octet_length(summary::text)<=65536
   and summary->'version'='1'::jsonb and summary->>'policy_revision'=job.policy_revision
   and summary->'outcome'='"needs_clarification"'::jsonb and summary->'needs_clarification'='true'::jsonb
   and jsonb_typeof(summary->'question')='string' and length(summary->>'question') between 1 and 700
   and length(btrim(summary->>'question'))>0
   and summary->'cloud_ai'='false'::jsonb and summary->'reconstruction_applied'='false'::jsonb
   and manifest='{}'::jsonb;
  if clarification then
   clarification:=not exists(select 1 from jsonb_object_keys(summary) k where k not in
    ('version','policy_revision','outcome','needs_clarification','question','cloud_ai','reconstruction_applied'));
  end if;
  update public.audio_prototype_jobs set state='failed',phase=null,
   message=case when clarification then btrim(audio_edit_finish.summary->>'question')
    when audio_edit_finish.summary is null or audio_edit_finish.summary='{}'::jsonb then left(coalesce(safe_message,'Audio editing could not be completed. Your original is preserved.'),700)
    else 'Audio editing could not be completed. Your original is preserved.' end,
   summary=case when clarification then audio_edit_finish.summary else '{}'::jsonb end,
   manifest=null,reference_path=null,result_path=null where id=job_id;
  return true;
 end if;
 if summary is null or jsonb_typeof(summary)<>'object' or octet_length(summary::text)>65536
 or summary->'version' is distinct from '1'::jsonb or summary->>'policy_revision' is distinct from job.policy_revision
 or summary->'cloud_ai' is distinct from 'false'::jsonb or summary->'reconstruction_applied' is distinct from 'false'::jsonb
 or manifest is null or jsonb_typeof(manifest)<>'object' or octet_length(manifest::text)>8192
 or manifest->'version' is distinct from '1'::jsonb or manifest->'reconstruction_applied' is distinct from 'false'::jsonb
 or coalesce(manifest->>'outcome','') not in ('processed','preserved_original')
 or summary->'outcome' is distinct from manifest->'outcome'
 or coalesce(summary->>'operation','') not in ('clean','extract','remove')
 or summary->'operation' is distinct from manifest->'operation'
 or exists(select 1 from jsonb_object_keys(manifest) k where k not in ('version','outcome','operation','reference','result','complement','audio','reconstruction_applied','source_sha256'))
 or (manifest ? 'source_sha256' and (jsonb_typeof(manifest->'source_sha256')<>'string' or coalesce(manifest->>'source_sha256','') !~ '^[a-f0-9]{64}$'))
 then raise exception 'Invalid local audio result summary'; end if;
 operation:=summary->>'operation'; outcome:=manifest->>'outcome';
 if operation<>'clean' and outcome='preserved_original' then raise exception 'Sound separation cannot preserve an unprocessed result'; end if;
 if (operation='clean' and summary->'target' is distinct from 'null'::jsonb)
 or (operation<>'clean' and (jsonb_typeof(summary->'target') is distinct from 'string' or length(summary->>'target') not between 1 and 160 or length(btrim(summary->>'target'))=0))
 then raise exception 'Invalid local audio target'; end if;
 if outcome='processed' and operation in ('extract','remove') then
  if jsonb_typeof(summary->'provenance') is distinct from 'object'
  or coalesce(summary#>>'{provenance,provider}','') not in ('cpu','mps')
  or jsonb_typeof(summary#>'{provenance,model_sha256}') is distinct from 'string'
  or jsonb_typeof(summary#>'{provenance,config_sha256}') is distinct from 'string'
  or jsonb_typeof(summary#>'{provenance,text_encoder_sha256}') is distinct from 'string'
  or coalesce(summary#>>'{provenance,model_sha256}','') !~ '^[a-f0-9]{64}$'
  or coalesce(summary#>>'{provenance,config_sha256}','') !~ '^[a-f0-9]{64}$'
  or coalesce(summary#>>'{provenance,text_encoder_sha256}','') !~ '^[a-f0-9]{64}$'
  then raise exception 'Verified local separation provenance is required'; end if;
 end if;
 if manifest ? 'complement' and (operation='clean' or outcome<>'processed') then raise exception 'Unexpected complement artifact'; end if;
 if manifest ? 'complement' and summary->>'complement_role' is distinct from
  (case when operation='extract' then 'residual' else 'target' end)
 then raise exception 'Invalid complement role'; end if;
 if jsonb_typeof(manifest->'audio') is distinct from 'object'
 or exists(select 1 from jsonb_object_keys(manifest->'audio') k where k not in ('sample_rate','frames','channels'))
 or jsonb_typeof(manifest#>'{audio,sample_rate}') is distinct from 'number'
 or jsonb_typeof(manifest#>'{audio,frames}') is distinct from 'number'
 or jsonb_typeof(manifest#>'{audio,channels}') is distinct from 'number'
 or coalesce(manifest#>>'{audio,sample_rate}','') !~ '^[0-9]{4,5}$'
 or coalesce(manifest#>>'{audio,frames}','') !~ '^[0-9]{1,8}$'
 or coalesce(manifest#>>'{audio,channels}','') !~ '^[12]$'
 then raise exception 'Invalid output timeline'; end if;
 if (manifest#>>'{audio,sample_rate}')::int not between 8000 and 48000
 or (manifest#>>'{audio,frames}')::bigint not between 1 and 5760000
 or (manifest#>>'{audio,frames}')::numeric/(manifest#>>'{audio,sample_rate}')::numeric>120
 then raise exception 'Invalid output timeline'; end if;
 prefix:=job.owner_id::text||'/'||job.id::text||'/'||attempt_id::text||'/';
 foreach role_name in array array['reference','result','complement'] loop
  if role_name='complement' and not (manifest ? 'complement') then continue; end if;
  artifact:=manifest->role_name;
  if jsonb_typeof(artifact) is distinct from 'object'
  or exists(select 1 from jsonb_object_keys(artifact) k where k not in ('path','bytes','sha256'))
  or jsonb_typeof(artifact->'path') is distinct from 'string'
  or jsonb_typeof(artifact->'bytes') is distinct from 'number'
  or jsonb_typeof(artifact->'sha256') is distinct from 'string'
  or coalesce(artifact->>'sha256','') !~ '^[a-f0-9]{64}$'
  or coalesce(artifact->>'bytes','') !~ '^[0-9]{1,9}$'
  then raise exception 'Invalid audio artifact manifest'; end if;
  expected_path:=prefix||case when role_name='result' and outcome='preserved_original' then 'reference.wav' else role_name||'.wav' end;
  artifact_bytes:=(artifact->>'bytes')::bigint;
  if artifact->>'path' is distinct from expected_path or artifact_bytes not between 44 and 67108864 then raise exception 'Artifact escaped current attempt'; end if;
  if not exists(select 1 from storage.objects where bucket_id='audio-generated' and name=expected_path and coalesce(metadata->>'size','')=artifact_bytes::text)
  then raise exception 'Verified output objects are missing'; end if;
 end loop;
 ref_path:=manifest#>>'{reference,path}';out_path:=manifest#>>'{result,path}';
 if outcome='preserved_original' and manifest->'reference' is distinct from manifest->'result' then raise exception 'Invalid original-preservation result'; end if;
 select count(*),coalesce(sum(case when coalesce(metadata->>'size','') ~ '^[0-9]{1,12}$' then (metadata->>'size')::numeric else 1e20 end),0)
 into count_objects,total_bytes from storage.objects where bucket_id='audio-generated' and name like job.owner_id::text||'/'||job.id::text||'/%';
 select case when coalesce(metadata->>'size','') ~ '^[0-9]{1,12}$' then (metadata->>'size')::bigint else 0 end into input_bytes
 from storage.objects where bucket_id='audio-prototype' and name=job.owner_id::text||'/'||job.id::text||'/input.wav';
 if input_bytes is null or input_bytes not between 1 and 20971520 or count_objects>3 or total_bytes+input_bytes+octet_length(summary::text)>167772160
 then raise exception 'Audio artifact storage budget exceeded'; end if;
 update public.audio_prototype_jobs set state='completed',phase='ready',message=left(coalesce(safe_message,'Your audio is ready. Compare before downloading.'),700),
 summary=audio_edit_finish.summary,manifest=audio_edit_finish.manifest,reference_path=ref_path,result_path=out_path where id=job_id;
 return true;
end $$;

-- Both generations retain the same narrow Storage policies and owner boundary.
create or replace function public.audio_auto_generated_object(object_name text, uploading boolean)
returns boolean language sql stable security definer set search_path=public,pg_temp as $$
 select case when uploading then public.audio_prototype_worker_authorized() and exists(
  select 1 from public.audio_prototype_jobs j where j.request_version in (2,3) and j.state='running' and not j.cancel_requested
  and j.expires_at>now() and public.has_app_access(j.owner_id)
  and (object_name in (j.owner_id::text||'/'||j.id::text||'/'||j.attempt::text||'/reference.wav',j.owner_id::text||'/'||j.id::text||'/'||j.attempt::text||'/result.wav')
   or (j.request_version=3 and object_name=j.owner_id::text||'/'||j.id::text||'/'||j.attempt::text||'/complement.wav')))
 else auth.uid() is not null and public.has_app_access(auth.uid()) and exists(
  select 1 from public.audio_prototype_jobs j where j.request_version in (2,3) and j.owner_id=auth.uid() and j.state='completed'
  and j.expires_at>now() and (object_name in (j.reference_path,j.result_path)
   or (j.request_version=3 and object_name=j.manifest#>>'{complement,path}'))) end
$$;
create or replace function public.audio_auto_expired_object(bucket text, object_name text)
returns boolean language sql stable security definer set search_path=public,pg_temp as $$
 select public.audio_prototype_worker_authorized() and bucket in ('audio-prototype','audio-generated') and exists(
 select 1 from public.audio_prototype_jobs j where j.expires_at<=now() and j.state<>'running'
 and ((bucket='audio-prototype' and object_name in (j.owner_id::text||'/'||j.id::text||'/input.wav',j.owner_id::text||'/'||j.id::text||'/output.wav'))
 or (bucket='audio-generated' and left(object_name,length(j.owner_id::text||'/'||j.id::text||'/'))=j.owner_id::text||'/'||j.id::text||'/'
 and (substring(object_name from length(j.owner_id::text||'/'||j.id::text||'/')+1) ~ '^[a-f0-9-]{36}/(reference|result)[.]wav$'
  or (j.request_version=3 and substring(object_name from length(j.owner_id::text||'/'||j.id::text||'/')+1) ~ '^[a-f0-9-]{36}/complement[.]wav$')))))
$$;

revoke all on function public.audio_edit_publish_capabilities(jsonb),public.audio_edit_capabilities(),public.audio_edit_reserve(uuid,jsonb),public.audio_edit_heartbeat(uuid,uuid,text),public.audio_edit_finish(uuid,uuid,boolean,text,jsonb,jsonb) from public,anon,authenticated;
grant execute on function public.audio_edit_capabilities(),public.audio_edit_reserve(uuid,jsonb) to authenticated;
grant execute on function public.audio_edit_publish_capabilities(jsonb),public.audio_edit_heartbeat(uuid,uuid,text),public.audio_edit_finish(uuid,uuid,boolean,text,jsonb,jsonb) to anon,service_role;
notify pgrst, 'reload schema';
commit;
