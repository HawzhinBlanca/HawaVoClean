-- First-upload explanations, revisions and bounded regional edits. Retain the hosted storage limits.
begin;

alter table public.audio_prototype_jobs
 add column if not exists parent_job_id uuid references public.audio_prototype_jobs(id) on delete set null;

do $$
begin
 if not exists (
  select 1 from pg_constraint
  where conname='audio_edit_parent_not_self'
    and conrelid='public.audio_prototype_jobs'::regclass
 ) then
  alter table public.audio_prototype_jobs
   add constraint audio_edit_parent_not_self check(parent_job_id is null or parent_job_id<>id);
 end if;
end $$;

create index if not exists audio_prototype_jobs_parent_job_id_idx
 on public.audio_prototype_jobs(parent_job_id) where parent_job_id is not null;

create or replace function public.audio_edit_reserve(job_id uuid, options jsonb)
returns uuid language plpgsql security definer set search_path=public,pg_temp as $$
declare existing public.audio_prototype_jobs; parent_job public.audio_prototype_jobs;
 cap public.audio_edit_worker_capability; clean_options jsonb; instruction_text text;
 item jsonb; parent_id uuid; region_start numeric; region_end numeric;
begin
 if auth.uid() is null or not public.has_app_access(auth.uid()) then raise exception 'Access denied'; end if;
 if options is null or jsonb_typeof(options)<>'object' or octet_length(options::text)>8192
 or (options->'version' is distinct from '1'::jsonb and options->'version' is distinct from '2'::jsonb)
 or options->'mode' is distinct from '"edit"'::jsonb
 or jsonb_typeof(options->'instruction') is distinct from 'string'
 or length(btrim(options->>'instruction')) not between 1 and 2000
 or exists(select 1 from jsonb_object_keys(options) k where k not in ('version','mode','instruction','original_name','content_type','history','parent_job_id','region'))
 then raise exception 'Invalid local audio request'; end if;
 if jsonb_typeof(options->'original_name') is distinct from 'string' or length(options->>'original_name') not between 1 and 255
 or position('/' in options->>'original_name')>0 or position(chr(92) in options->>'original_name')>0
 or options->>'original_name' ~ '[[:cntrl:]]'
 or jsonb_typeof(options->'content_type') is distinct from 'string'
 or options->>'content_type' not in (
  'audio/wav','audio/x-wav','audio/wave','audio/mp4','audio/x-m4a','video/mp4',
  'audio/mpeg','audio/mp3','audio/flac','audio/x-flac','audio/ogg','audio/opus',
  'audio/aac','audio/x-aac','audio/aiff','audio/x-aiff','audio/webm','video/webm',
  'video/quicktime','video/x-matroska','application/octet-stream'
 )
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
 if options ? 'parent_job_id' then
  if jsonb_typeof(options->'parent_job_id') is distinct from 'string'
  or coalesce(options->>'parent_job_id','') !~* '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'
  then raise exception 'Invalid parent job reference'; end if;
  parent_id:=(options->>'parent_job_id')::uuid;
  if parent_id=job_id then raise exception 'Invalid parent job reference'; end if;
 end if;
 if options ? 'region' then
  if jsonb_typeof(options->'region') is distinct from 'object'
  or exists(select 1 from jsonb_object_keys(options->'region') k where k not in ('start_s','end_s'))
  or not (options->'region' ? 'start_s' and options->'region' ? 'end_s')
  or jsonb_typeof(options#>'{region,start_s}') is distinct from 'number'
  or jsonb_typeof(options#>'{region,end_s}') is distinct from 'number'
  or coalesce(options#>>'{region,start_s}','') !~ '^[0-9]{1,4}(\.[0-9]{1,18})?$'
  or coalesce(options#>>'{region,end_s}','') !~ '^[0-9]{1,4}(\.[0-9]{1,18})?$'
  then raise exception 'Invalid audio edit region'; end if;
  region_start:=(options#>>'{region,start_s}')::numeric;
  region_end:=(options#>>'{region,end_s}')::numeric;
  if region_start<0 or region_end>7200 or region_end-region_start<0.05
  then raise exception 'Invalid audio edit region'; end if;
 end if;
 instruction_text:=btrim(options->>'instruction');
 clean_options:=jsonb_set(options,'{instruction}',to_jsonb(instruction_text));
 if parent_id is not null then
  clean_options:=jsonb_set(clean_options,'{parent_job_id}',to_jsonb(parent_id::text));
 end if;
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
 if parent_id is not null then
  select * into parent_job from public.audio_prototype_jobs where id=parent_id;
  if not found or parent_job.owner_id<>auth.uid() or parent_job.state<>'completed' or parent_job.expires_at<=now()
  then raise exception 'Parent audio job is unavailable or not completed'; end if;
 end if;
 perform public.audio_prototype_reserve(job_id,instruction_text);
 update public.audio_prototype_jobs
  set request_version=3,options=clean_options,policy_revision='local-audio-edit-v1',parent_job_id=parent_id
  where id=job_id;
 return job_id;
end $$;

create or replace function public.audio_edit_finish(job_id uuid, attempt_id uuid, succeeded boolean, safe_message text, summary jsonb, manifest jsonb)
returns boolean language plpgsql security definer set search_path=public,pg_temp as $$
declare job public.audio_prototype_jobs; prefix text; ref_path text; out_path text;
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
 or coalesce(manifest->>'outcome','') not in ('processed','preserved_original','explain')
 or summary->'outcome' is distinct from manifest->'outcome'
 or coalesce(summary->>'operation','') not in ('clean','extract','remove','explain')
 or summary->'operation' is distinct from manifest->'operation'
 or exists(select 1 from jsonb_object_keys(manifest) k where k not in ('version','outcome','operation','reference','result','complement','audio','reconstruction_applied','source_sha256'))
 or (manifest ? 'source_sha256' and (jsonb_typeof(manifest->'source_sha256')<>'string' or coalesce(manifest->>'source_sha256','') !~ '^[a-f0-9]{64}$'))
 then raise exception 'Invalid local audio result summary'; end if;
 operation:=summary->>'operation'; outcome:=manifest->>'outcome';
 if (operation='explain')<>(outcome='explain') then raise exception 'Invalid local audio result summary'; end if;
 if operation<>'clean' and outcome='preserved_original' then raise exception 'Sound separation cannot preserve an unprocessed result'; end if;
 if (operation in ('clean','explain') and summary->'target' is distinct from 'null'::jsonb)
 or (operation not in ('clean','explain') and (jsonb_typeof(summary->'target') is distinct from 'string' or length(summary->>'target') not between 1 and 160 or length(btrim(summary->>'target'))=0))
 then raise exception 'Invalid local audio target'; end if;
 if summary ? 'parent_job_id' and summary->'parent_job_id' is distinct from 'null'::jsonb then
  if jsonb_typeof(summary->'parent_job_id') is distinct from 'string'
  or job.parent_job_id is null
  or summary->>'parent_job_id' is distinct from job.parent_job_id::text
  then raise exception 'Parent job reference mismatch'; end if;
 end if;
 if outcome='explain' then
  if manifest ? 'reference' or manifest ? 'result' or manifest ? 'complement'
  then raise exception 'Read-only explanation cannot publish audio artifacts'; end if;
  if manifest ? 'audio' then
   if jsonb_typeof(manifest->'audio') is distinct from 'object'
   or exists(select 1 from jsonb_object_keys(manifest->'audio') k where k not in ('sample_rate','frames','channels'))
   or jsonb_typeof(manifest#>'{audio,sample_rate}') is distinct from 'number'
   or jsonb_typeof(manifest#>'{audio,frames}') is distinct from 'number'
   or jsonb_typeof(manifest#>'{audio,channels}') is distinct from 'number'
   or coalesce(manifest#>>'{audio,sample_rate}','') !~ '^[0-9]{4,5}$'
   or coalesce(manifest#>>'{audio,frames}','') !~ '^[0-9]{1,9}$'
   or coalesce(manifest#>>'{audio,channels}','') !~ '^[12]$'
   then raise exception 'Invalid output timeline'; end if;
   if (manifest#>>'{audio,sample_rate}')::int not between 8000 and 48000
   or (manifest#>>'{audio,frames}')::bigint not between 1 and 345600000
   or (manifest#>>'{audio,frames}')::numeric/(manifest#>>'{audio,sample_rate}')::numeric>7200
   then raise exception 'Invalid output timeline'; end if;
  end if;
  select count(*) into count_objects from storage.objects
   where bucket_id='audio-generated' and name like job.owner_id::text||'/'||job.id::text||'/%';
  if count_objects>0 then raise exception 'Read-only explanation cannot publish audio artifacts'; end if;
  select case when coalesce(metadata->>'size','') ~ '^[0-9]{1,12}$' then (metadata->>'size')::bigint else 0 end into input_bytes
   from storage.objects where bucket_id='audio-prototype' and name=job.owner_id::text||'/'||job.id::text||'/input.wav';
  if input_bytes is null or input_bytes not between 1 and 2147483648
  or input_bytes+octet_length(summary::text)+octet_length(manifest::text)>8589934592
  then raise exception 'Audio artifact storage budget exceeded'; end if;
  update public.audio_prototype_jobs set state='completed',phase='ready',
   message=left(coalesce(safe_message,'Your recording explanation is ready.'),700),
   summary=audio_edit_finish.summary,manifest=audio_edit_finish.manifest,
   reference_path=null,result_path=null where id=job_id;
  return true;
 end if;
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
 or coalesce(manifest#>>'{audio,frames}','') !~ '^[0-9]{1,9}$'
 or coalesce(manifest#>>'{audio,channels}','') !~ '^[12]$'
 then raise exception 'Invalid output timeline'; end if;
 if (manifest#>>'{audio,sample_rate}')::int not between 8000 and 48000
 or (manifest#>>'{audio,frames}')::bigint not between 1 and 345600000
 or (manifest#>>'{audio,frames}')::numeric/(manifest#>>'{audio,sample_rate}')::numeric>7200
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
  or coalesce(artifact->>'bytes','') !~ '^[0-9]{1,10}$'
  then raise exception 'Invalid audio artifact manifest'; end if;
  expected_path:=prefix||case when role_name='result' and outcome='preserved_original' then 'reference.wav' else role_name||'.wav' end;
  artifact_bytes:=(artifact->>'bytes')::bigint;
  if artifact->>'path' is distinct from expected_path or artifact_bytes not between 44 and 2147483648 then raise exception 'Artifact escaped current attempt'; end if;
  if not exists(select 1 from storage.objects where bucket_id='audio-generated' and name=expected_path and coalesce(metadata->>'size','')=artifact_bytes::text)
  then raise exception 'Verified output objects are missing'; end if;
 end loop;
 ref_path:=manifest#>>'{reference,path}';out_path:=manifest#>>'{result,path}';
 if outcome='preserved_original' and manifest->'reference' is distinct from manifest->'result' then raise exception 'Invalid original-preservation result'; end if;
 select count(*),coalesce(sum(case when coalesce(metadata->>'size','') ~ '^[0-9]{1,12}$' then (metadata->>'size')::numeric else 1e20 end),0)
 into count_objects,total_bytes from storage.objects where bucket_id='audio-generated' and name like job.owner_id::text||'/'||job.id::text||'/%';
 select case when coalesce(metadata->>'size','') ~ '^[0-9]{1,12}$' then (metadata->>'size')::bigint else 0 end into input_bytes
 from storage.objects where bucket_id='audio-prototype' and name=job.owner_id::text||'/'||job.id::text||'/input.wav';
 if input_bytes is null or input_bytes not between 1 and 2147483648 or count_objects>3 or total_bytes+input_bytes+octet_length(summary::text)>8589934592
 then raise exception 'Audio artifact storage budget exceeded'; end if;
 update public.audio_prototype_jobs set state='completed',phase='ready',message=left(coalesce(safe_message,'Your audio is ready. Compare before downloading.'),700),
 summary=audio_edit_finish.summary,manifest=audio_edit_finish.manifest,reference_path=ref_path,result_path=out_path where id=job_id;
 return true;
end $$;

create or replace function public.audio_edit_parent_context(p_job_id uuid, p_attempt_id uuid)
returns jsonb language plpgsql stable security definer set search_path=public,pg_temp as $$
declare job public.audio_prototype_jobs; parent_job public.audio_prototype_jobs;
begin
 if not public.audio_prototype_worker_authorized() then raise exception 'Worker access denied'; end if;
 if p_job_id is null or p_attempt_id is null then raise exception 'Invalid job reference'; end if;
 select * into job from public.audio_prototype_jobs where id=p_job_id;
 if not found or job.attempt is distinct from p_attempt_id or job.request_version<>3
 or job.state<>'running' or job.cancel_requested or job.expires_at<=now()
 or not public.has_app_access(job.owner_id)
 then return null; end if;
 if job.parent_job_id is null then return null; end if;
 select * into parent_job from public.audio_prototype_jobs where id=job.parent_job_id;
 if not found or parent_job.owner_id<>job.owner_id or parent_job.state<>'completed'
 or parent_job.expires_at<=now() or parent_job.summary is null
 or jsonb_typeof(parent_job.summary)<>'object'
 or octet_length(parent_job.summary::text)>65536
 then return null; end if;
 return jsonb_build_object(
  'parent_job_id',parent_job.id::text,
  'summary',parent_job.summary,
  'source_sha256',parent_job.manifest->>'source_sha256'
 );
end $$;


revoke all on function public.audio_edit_parent_context(uuid,uuid) from public,anon,authenticated;
grant execute on function public.audio_edit_parent_context(uuid,uuid) to anon,service_role;
notify pgrst, 'reload schema';
commit;
