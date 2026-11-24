-- Test-only adversarial fixtures for an empty disposable database; never apply to production.
\set ON_ERROR_STOP on
insert into public.audio_prototype_worker_config(token_sha256) values(encode(sha256(convert_to('test-worker-token','UTF8')),'hex'));
create function public.test_expect_error(statement text, expected_message text default null)
returns void language plpgsql as $$
begin
 begin
  execute statement;
 exception when others then
  if expected_message is not null and sqlerrm not like expected_message then raise exception 'Unexpected error: % (wanted %)',sqlerrm,expected_message; end if;
  return;
 end;
 raise exception 'Expected refusal: %',statement;
end $$;
grant execute on function public.test_expect_error(text,text) to anon,authenticated;
set role anon;
select public.test_expect_error($q$select public.audio_auto_publish_capabilities('{"version":1,"cloud_ai":false,"auto":{"available":true,"reason":"ready"},"reconstruction":{"available":false,"reason":"not qualified"}}')$q$,'Worker access denied');
set request.headers='{"x-hawa-audio-worker":"test-worker-token"}';
select public.test_expect_error($q$select public.audio_auto_publish_capabilities('{"version":1,"cloud_ai":true,"auto":{"available":true,"reason":"ready"},"reconstruction":{"available":false,"reason":"not qualified"}}')$q$,'Invalid audio capability snapshot');
select public.audio_auto_publish_capabilities('{"version":1,"cloud_ai":false,"auto":{"available":true,"reason":"ready"},"reconstruction":{"available":false,"reason":"not qualified"}}');
select public.test_expect_error($q$select public.audio_auto_cleanup_candidates(null)$q$,'Invalid cleanup batch');
select public.test_expect_error($q$select public.audio_auto_purge_expired(null)$q$,'Invalid cleanup batch');
reset role;
set request.headers='{}';
set role authenticated;
set request.jwt.claim.sub='00000000-0000-0000-0000-000000000001';
do $$ begin
 if public.audio_auto_capabilities()#>'{auto,available}'<>'true'::jsonb then raise exception 'Fresh available snapshot missing'; end if;
end $$;
select public.test_expect_error($q$select public.audio_auto_publish_capabilities('{}')$q$,'permission denied%');
select public.test_expect_error($q$select public.audio_auto_reserve('10000000-0000-0000-0000-000000000001','{"version":1,"mode":"auto","delivery":"natural","reconstruction":{"allow":true,"consent_version":null},"original_name":"recording.mp4","content_type":"audio/mp4"}')$q$,'Invalid reconstruction consent');
select public.test_expect_error($q$select public.audio_auto_reserve('10000000-0000-0000-0000-000000000001','{"version":1,"mode":"auto","delivery":"natural","reconstruction":{"allow":false,"consent_version":null},"original_name":"../recording.mp4","content_type":"audio/mp4"}')$q$,'Invalid original metadata');
select public.test_expect_error($q$select public.audio_auto_reserve('10000000-0000-0000-0000-000000000001','{"version":1,"mode":"auto","delivery":"natural","reconstruction":{"allow":false,"consent_version":null},"original_name":"recording.mp4","content_type":"audio/mp4","cloud":true}')$q$,'Invalid audio request');
select public.audio_auto_reserve('10000000-0000-0000-0000-000000000001','{"version":1,"mode":"auto","delivery":"natural","reconstruction":{"allow":false,"consent_version":null},"original_name":"recording.mp4","content_type":"audio/mp4"}');
select public.audio_auto_reserve('10000000-0000-0000-0000-000000000001','{"version":1,"mode":"auto","delivery":"natural","reconstruction":{"allow":false,"consent_version":null},"original_name":"recording.mp4","content_type":"audio/mp4"}');
select public.test_expect_error($q$select public.audio_auto_reserve('10000000-0000-0000-0000-000000000001','{"version":1,"mode":"auto","delivery":"podcast","reconstruction":{"allow":false,"consent_version":null},"original_name":"recording.mp4","content_type":"audio/mp4"}')$q$,'Request conflict');
insert into storage.objects(bucket_id,name,metadata) values('audio-prototype','00000000-0000-0000-0000-000000000001/10000000-0000-0000-0000-000000000001/input.wav','{"size":10000}');
select public.audio_prototype_submit('10000000-0000-0000-0000-000000000001');
set request.jwt.claim.sub='00000000-0000-0000-0000-000000000002';
do $$ begin
 if exists(select 1 from public.audio_prototype_jobs) then raise exception 'Other owner saw job'; end if;
 if exists(select 1 from storage.objects where bucket_id in ('audio-prototype','audio-generated')) then raise exception 'Other owner saw source'; end if;
end $$;
select public.test_expect_error($q$select public.audio_auto_reserve('10000000-0000-0000-0000-000000000002','{"version":1,"mode":"manual","instruction":"Clean noise gently","delivery":"natural","reconstruction":{"allow":false,"consent_version":null},"original_name":"recording.wav","content_type":"audio/wav"}')$q$,'The prototype is busy%');
reset role;
set role anon;
set request.headers='{"x-hawa-audio-worker":"test-worker-token"}';
select id,attempt from public.audio_prototype_claim() \gset claimed_
select public.audio_auto_heartbeat(:'claimed_id',:'claimed_attempt','analyzing');
select public.test_expect_error(format('select public.audio_auto_heartbeat(%L,%L,%L)',:'claimed_id',:'claimed_attempt','invented'),'Invalid processing phase');
select public.test_expect_error(format('insert into storage.objects(bucket_id,name) values(%L,%L)','audio-generated','00000000-0000-0000-0000-000000000001/'||:'claimed_id'||'/'||gen_random_uuid()||'/result.wav'),'new row violates row-level security%');
select public.test_expect_error(format('insert into storage.objects(bucket_id,name) values(%L,%L)','audio-prototype','00000000-0000-0000-0000-000000000001/'||:'claimed_id'||'/output.wav'),'new row violates row-level security%');
insert into storage.objects(bucket_id,name,metadata) values
 ('audio-generated','00000000-0000-0000-0000-000000000001/'||:'claimed_id'||'/'||:'claimed_attempt'||'/reference.wav','{"size":20000}'),
 ('audio-generated','00000000-0000-0000-0000-000000000001/'||:'claimed_id'||'/'||:'claimed_attempt'||'/result.wav','{"size":16000}');
do $$ begin
 if exists(select 1 from storage.objects where bucket_id='audio-generated') then raise exception 'Worker could read unpublished result bytes'; end if;
end $$;
select jsonb_build_object('version',1,'outcome','processed','reference',jsonb_build_object('path','00000000-0000-0000-0000-000000000001/'||:'claimed_id'||'/'||:'claimed_attempt'||'/reference.wav','bytes',20000,'sha256',repeat('a',64)),
 'result',jsonb_build_object('path','00000000-0000-0000-0000-000000000001/'||:'claimed_id'||'/'||:'claimed_attempt'||'/result.wav','bytes',16000,'sha256',repeat('b',64)),
 'audio',jsonb_build_object('sample_rate',48000,'frames',48000,'channels',1),'reconstruction_applied',false) as manifest \gset good_
select public.test_expect_error(format('select public.audio_auto_finish(%L,%L,true,%L,%L,%L)',:'claimed_id',:'claimed_attempt','Done','{"version":1,"policy_revision":"speech-preserve-v1","outcome":"processed","reconstruction_applied":true}',:'good_manifest'),'Invalid audio result summary');
select public.test_expect_error(format('select public.audio_auto_finish(%L,%L,true,%L,%L,%L)',:'claimed_id',:'claimed_attempt','Done','{"version":1,"policy_revision":"speech-preserve-v1","outcome":"processed","reconstruction_applied":true}',jsonb_set(:'good_manifest'::jsonb,'{reconstruction_applied}','true')),'Reconstruction was not authorized');
select public.test_expect_error(format('select public.audio_auto_finish(%L,%L,true,%L,%L,%L)',:'claimed_id',:'claimed_attempt','Done','{"version":1,"policy_revision":"speech-preserve-v1","outcome":"processed","reconstruction_applied":false}',jsonb_set(:'good_manifest'::jsonb,'{result,bytes}','17000')),'Verified output objects are missing');
select public.audio_prototype_finish(:'claimed_id',:'claimed_attempt',true,'bypass') as legacy_finish \gset
\if :legacy_finish
\quit 2
\endif
select public.audio_auto_finish(:'claimed_id',gen_random_uuid(),true,'stale','{"version":1,"policy_revision":"speech-preserve-v1","outcome":"processed","reconstruction_applied":false}',:'good_manifest') as stale_finish \gset
\if :stale_finish
\quit 3
\endif
select public.audio_auto_finish(:'claimed_id',:'claimed_attempt',true,'Done','{"version":1,"policy_revision":"speech-preserve-v1","outcome":"processed","reconstruction_applied":false,"changes":["Reduced noise"]}',:'good_manifest');
reset role;
set request.headers='{}';
set role authenticated;
set request.jwt.claim.sub='00000000-0000-0000-0000-000000000001';
do $$ begin
 if (select count(*) from storage.objects where bucket_id='audio-generated')<>2 then raise exception 'Owner cannot read selected reference/result'; end if;
 if (select state from public.audio_prototype_jobs limit 1)<>'completed' then raise exception 'Not completed'; end if;
end $$;
select public.test_expect_error($q$insert into storage.objects(bucket_id,name) values('audio-generated','owner/result.wav')$q$,'new row violates row-level security%');
set request.jwt.claim.sub='00000000-0000-0000-0000-000000000002';
do $$ begin
 if exists(select 1 from storage.objects where bucket_id in ('audio-generated','audio-prototype')) then raise exception 'Cross-owner output leak'; end if;
end $$;
reset role;
update public.audio_auto_worker_capability set updated_at=now()-interval '2 minutes';
set role authenticated;
do $$ begin
 if public.audio_auto_capabilities()#>'{auto,available}'<>'false'::jsonb then raise exception 'Stale capabilities enabled auto'; end if;
end $$;
-- Manual requests remain possible after the worker has installed v2, even offline.
select public.audio_auto_reserve('10000000-0000-0000-0000-000000000002','{"version":1,"mode":"manual","instruction":"Clean noise gently","delivery":"natural","reconstruction":{"allow":false,"consent_version":null},"original_name":"recording.wav","content_type":"audio/wav"}');
select public.audio_prototype_cancel('10000000-0000-0000-0000-000000000002');
reset role;
-- Cancellation fences a late completion, even when generated bytes already exist.
set role anon;
set request.headers='{"x-hawa-audio-worker":"test-worker-token"}';
select public.audio_auto_publish_capabilities('{"version":1,"cloud_ai":false,"auto":{"available":true,"reason":"ready"},"reconstruction":{"available":true,"reason":"explicit experimental consent required"}}');
reset role;
set role authenticated;
set request.jwt.claim.sub='00000000-0000-0000-0000-000000000002';
select public.audio_auto_reserve('10000000-0000-0000-0000-000000000003','{"version":1,"mode":"auto","delivery":"natural","reconstruction":{"allow":true,"consent_version":"voice-reconstruction-v1"},"original_name":"recording.mp4","content_type":"audio/mp4"}');
insert into storage.objects(bucket_id,name,metadata) values('audio-prototype','00000000-0000-0000-0000-000000000002/10000000-0000-0000-0000-000000000003/input.wav','{"size":10000}');
select public.audio_prototype_submit('10000000-0000-0000-0000-000000000003');
reset role;
set role anon;
select id,attempt from public.audio_prototype_claim() \gset cancel_
insert into storage.objects(bucket_id,name,metadata) values('audio-generated','00000000-0000-0000-0000-000000000002/'||:'cancel_id'||'/'||:'cancel_attempt'||'/reference.wav','{"size":20000}');
reset role;
set role authenticated;
select public.audio_prototype_cancel('10000000-0000-0000-0000-000000000003');
reset role;
set role anon;
select public.audio_auto_heartbeat(:'cancel_id',:'cancel_attempt','checking') as cancelled_heartbeat \gset
\if :cancelled_heartbeat
\quit 4
\endif
select public.test_expect_error(format('insert into storage.objects(bucket_id,name) values(%L,%L)','audio-generated','00000000-0000-0000-0000-000000000002/'||:'cancel_id'||'/'||:'cancel_attempt'||'/result.wav'),'new row violates row-level security%');
select public.audio_auto_finish(:'cancel_id',:'cancel_attempt',true,'late',null,null);
reset role;
do $$ begin
 if (select state from public.audio_prototype_jobs where id='10000000-0000-0000-0000-000000000003')<>'cancelled' then raise exception 'Late finish defeated cancellation'; end if;
end $$;
-- Preserved-original results publish just one aligned reference, not a fake processed artifact.
set role authenticated;
select public.audio_auto_reserve('10000000-0000-0000-0000-000000000004','{"version":1,"mode":"auto","delivery":"natural","reconstruction":{"allow":false,"consent_version":null},"original_name":"recording.wav","content_type":"audio/wav"}');
insert into storage.objects(bucket_id,name,metadata) values('audio-prototype','00000000-0000-0000-0000-000000000002/10000000-0000-0000-0000-000000000004/input.wav','{"size":10000}');
select public.audio_prototype_submit('10000000-0000-0000-0000-000000000004');
reset role;
set role anon;
select id,attempt from public.audio_prototype_claim() \gset preserve_
insert into storage.objects(bucket_id,name,metadata) values('audio-generated','00000000-0000-0000-0000-000000000002/'||:'preserve_id'||'/'||:'preserve_attempt'||'/reference.wav','{"size":20000}');
select jsonb_build_object('version',1,'outcome','preserved_original','reference',jsonb_build_object('path','00000000-0000-0000-0000-000000000002/'||:'preserve_id'||'/'||:'preserve_attempt'||'/reference.wav','bytes',20000,'sha256',repeat('a',64)),
 'result',jsonb_build_object('path','00000000-0000-0000-0000-000000000002/'||:'preserve_id'||'/'||:'preserve_attempt'||'/reference.wav','bytes',20000,'sha256',repeat('a',64)),
 'audio',jsonb_build_object('sample_rate',44100,'frames',44100,'channels',2),'reconstruction_applied',false) as manifest \gset preserve_
select public.test_expect_error(format('select public.audio_auto_finish(%L,%L,true,%L,%L,%L)',:'preserve_id',:'preserve_attempt','Done',jsonb_build_object('version',1,'policy_revision','speech-preserve-v1','outcome','preserved_original','reconstruction_applied',false,'bad',repeat('x',66000)),:'preserve_manifest'),'Invalid audio result summary');
select public.test_expect_error(format('select public.audio_auto_finish(%L,%L,true,%L,%L,%L)',:'preserve_id',:'preserve_attempt','Done','{"version":1,"policy_revision":"speech-preserve-v1","outcome":"preserved_original","reconstruction_applied":false}',jsonb_set(:'preserve_manifest'::jsonb,'{reference,bytes}','67108865')),'Artifact escaped current attempt');
select public.audio_auto_finish(:'preserve_id',:'preserve_attempt',true,'Original preserved.','{"version":1,"policy_revision":"speech-preserve-v1","outcome":"preserved_original","reconstruction_applied":false}',:'preserve_manifest');
reset role;
do $$ begin
 if (select reference_path is distinct from result_path from public.audio_prototype_jobs where id='10000000-0000-0000-0000-000000000004') then raise exception 'Preservation reference pointers disagree'; end if;
end $$;

update public.audio_prototype_jobs set expires_at=now()-interval '1 second' where id='10000000-0000-0000-0000-000000000001';
set role anon;
set request.headers='{"x-hawa-audio-worker":"test-worker-token"}';
do $$ begin
 if (select count(*) from public.audio_auto_cleanup_candidates())<>3 then raise exception 'Expired source/reference/result cleanup missing'; end if;
 if public.audio_auto_expired_object('audio-prototype','someone/else/input.wav') then raise exception 'Cleanup escaped audio ownership'; end if;
 if public.audio_auto_expired_object('unrelated','00000000-0000-0000-0000-000000000001/10000000-0000-0000-0000-000000000001/input.wav') then raise exception 'Cleanup escaped bucket'; end if;
end $$;
select public.audio_auto_purge_expired() as not_yet_purged \gset
\if :not_yet_purged
\quit 5
\endif
delete from storage.objects where public.audio_auto_expired_object(bucket_id,name);
select public.audio_auto_purge_expired();
reset role;
do $$ begin if exists(select 1 from storage.objects where name like '00000000-0000-0000-0000-000000000001/10000000-0000-0000-0000-000000000001/%') then raise exception 'Expired objects remain'; end if; end $$;
select 'auto schema: consent, ownership, scope, immutable options, artifact fencing, publication, stale capabilities, cleanup passed' as result;
