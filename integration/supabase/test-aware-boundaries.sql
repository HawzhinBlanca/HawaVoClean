-- Disposable-only adversarial boundary checks for audio-aware editing
-- (parent_job_id ownership/state/expiry, bounded region, and read-only explain).
-- Never apply to production.
\set ON_ERROR_STOP on
insert into public.audio_prototype_worker_config(token_sha256)
 values(encode(sha256(convert_to('test-worker-token','UTF8')),'hex'));
set role anon;
set request.headers='{"x-hawa-audio-worker":"test-worker-token","x-hawa-audio-version":"3"}';
set request.jwt.claim.sub='';
select public.audio_edit_publish_capabilities('{"version":1,"cloud_ai":false,"chat":{"available":true,"reason":"ready"},"separation":{"available":true,"reason":"ready"},"engine_revision":"test-aware"}');
reset role;

-- 1. Create a completed owner-1 job (parent), a failed owner-1 job, an expired completed
--    owner-1 job, and a completed owner-2 job.
set role authenticated;
set request.headers='{}';
set request.jwt.claim.sub='00000000-0000-0000-0000-000000000001';
select public.audio_edit_reserve('20000000-0000-0000-0000-000000000001','{"version":1,"mode":"edit","instruction":"Clean noise gently","original_name":"parent.wav","content_type":"audio/wav"}');
insert into storage.objects(bucket_id,name,metadata) values('audio-prototype','00000000-0000-0000-0000-000000000001/20000000-0000-0000-0000-000000000001/input.wav','{"size":12000}');
select public.audio_prototype_submit('20000000-0000-0000-0000-000000000001');
reset role;

set role anon;
set request.jwt.claim.sub='';
set request.headers='{"x-hawa-audio-worker":"test-worker-token","x-hawa-audio-version":"3"}';
select id,attempt from public.audio_prototype_claim() \gset p1_
insert into storage.objects(bucket_id,name,metadata) values
 ('audio-generated','00000000-0000-0000-0000-000000000001/'||:'p1_id'||'/'||:'p1_attempt'||'/reference.wav','{"size":20000}'),
 ('audio-generated','00000000-0000-0000-0000-000000000001/'||:'p1_id'||'/'||:'p1_attempt'||'/result.wav','{"size":18000}');
select jsonb_build_object('version',1,'outcome','processed','operation','clean','reconstruction_applied',false,
 'reference',jsonb_build_object('path','00000000-0000-0000-0000-000000000001/'||:'p1_id'||'/'||:'p1_attempt'||'/reference.wav','bytes',20000,'sha256',repeat('a',64)),
 'result',jsonb_build_object('path','00000000-0000-0000-0000-000000000001/'||:'p1_id'||'/'||:'p1_attempt'||'/result.wav','bytes',18000,'sha256',repeat('b',64)),
 'audio',jsonb_build_object('sample_rate',48000,'frames',48000,'channels',2),'source_sha256',repeat('c',64)) as manifest \gset p1_
select public.audio_edit_finish(:'p1_id',:'p1_attempt',true,'Cleaned.','{"version":1,"policy_revision":"local-audio-edit-v1","outcome":"processed","operation":"clean","target":null,"cloud_ai":false,"reconstruction_applied":false,"evidence_summary":{"findings":[{"kind":"noise","status":"measured"}]},"compared_windows":[{"start_s":0.9,"end_s":4.23}]}',:'p1_manifest');
reset role;

-- Owner-1 failed job
set role authenticated;
set request.headers='{}';
set request.jwt.claim.sub='00000000-0000-0000-0000-000000000001';
select public.audio_edit_reserve('20000000-0000-0000-0000-000000000002','{"version":1,"mode":"edit","instruction":"Remove it","original_name":"fail.wav","content_type":"audio/wav"}');
insert into storage.objects(bucket_id,name,metadata) values('audio-prototype','00000000-0000-0000-0000-000000000001/20000000-0000-0000-0000-000000000002/input.wav','{"size":12000}');
select public.audio_prototype_submit('20000000-0000-0000-0000-000000000002');
reset role;

set role anon;
set request.jwt.claim.sub='';
set request.headers='{"x-hawa-audio-worker":"test-worker-token","x-hawa-audio-version":"3"}';
select id,attempt from public.audio_prototype_claim() \gset p2_
select public.audio_edit_finish(:'p2_id',:'p2_attempt',false,'Failed.','{}','{}');
reset role;

-- Owner-1 expired completed job
set role authenticated;
set request.headers='{}';
set request.jwt.claim.sub='00000000-0000-0000-0000-000000000001';
select public.audio_edit_reserve('20000000-0000-0000-0000-000000000003','{"version":1,"mode":"edit","instruction":"Clean noise","original_name":"old.wav","content_type":"audio/wav"}');
insert into storage.objects(bucket_id,name,metadata) values('audio-prototype','00000000-0000-0000-0000-000000000001/20000000-0000-0000-0000-000000000003/input.wav','{"size":12000}');
select public.audio_prototype_submit('20000000-0000-0000-0000-000000000003');
reset role;

set role anon;
set request.jwt.claim.sub='';
set request.headers='{"x-hawa-audio-worker":"test-worker-token","x-hawa-audio-version":"3"}';
select id,attempt from public.audio_prototype_claim() \gset p3_
select public.audio_edit_finish(:'p3_id',:'p3_attempt',true,'Explained.','{"version":1,"policy_revision":"local-audio-edit-v1","outcome":"explain","operation":"explain","target":null,"cloud_ai":false,"reconstruction_applied":false}','{"version":1,"outcome":"explain","operation":"explain","reconstruction_applied":false}');
reset role;
update public.audio_prototype_jobs set expires_at=now()-interval '1 minute' where id='20000000-0000-0000-0000-000000000003';

-- Owner-2 completed job
set role authenticated;
set request.headers='{}';
set request.jwt.claim.sub='00000000-0000-0000-0000-000000000002';
select public.audio_edit_reserve('20000000-0000-0000-0000-000000000004','{"version":1,"mode":"edit","instruction":"What needs fixing?","original_name":"other.wav","content_type":"audio/wav"}');
insert into storage.objects(bucket_id,name,metadata) values('audio-prototype','00000000-0000-0000-0000-000000000002/20000000-0000-0000-0000-000000000004/input.wav','{"size":12000}');
select public.audio_prototype_submit('20000000-0000-0000-0000-000000000004');
reset role;

set role anon;
set request.jwt.claim.sub='';
set request.headers='{"x-hawa-audio-worker":"test-worker-token","x-hawa-audio-version":"3"}';
select id,attempt from public.audio_prototype_claim() \gset p4_
select public.audio_edit_finish(:'p4_id',:'p4_attempt',true,'Explained.','{"version":1,"policy_revision":"local-audio-edit-v1","outcome":"explain","operation":"explain","target":null,"cloud_ai":false,"reconstruction_applied":false}','{"version":1,"outcome":"explain","operation":"explain","reconstruction_applied":false}');
reset role;

-- 2. Adversarial parent_job_id and region checks on audio_edit_reserve
set role authenticated;
set request.headers='{}';
set request.jwt.claim.sub='00000000-0000-0000-0000-000000000001';

-- Malformed / self / missing / failed / expired / cross-owner parent_job_id
select public.test_expect_error($q$select public.audio_edit_reserve('20000000-0000-0000-0000-000000000010','{"version":1,"mode":"edit","instruction":"Make it gentler","original_name":"clip.wav","content_type":"audio/wav","parent_job_id":"not-a-uuid"}')$q$,'Invalid parent job reference');
select public.test_expect_error($q$select public.audio_edit_reserve('20000000-0000-0000-0000-000000000010','{"version":1,"mode":"edit","instruction":"Make it gentler","original_name":"clip.wav","content_type":"audio/wav","parent_job_id":null}')$q$,'Invalid parent job reference');
select public.test_expect_error($q$select public.audio_edit_reserve('20000000-0000-0000-0000-000000000010','{"version":1,"mode":"edit","instruction":"Make it gentler","original_name":"clip.wav","content_type":"audio/wav","parent_job_id":"20000000-0000-0000-0000-000000000010"}')$q$,'Invalid parent job reference');
select public.test_expect_error($q$select public.audio_edit_reserve('20000000-0000-0000-0000-000000000010','{"version":1,"mode":"edit","instruction":"Make it gentler","original_name":"clip.wav","content_type":"audio/wav","parent_job_id":"99999999-0000-0000-0000-000000000099"}')$q$,'Parent audio job is unavailable or not completed');
select public.test_expect_error($q$select public.audio_edit_reserve('20000000-0000-0000-0000-000000000010','{"version":1,"mode":"edit","instruction":"Make it gentler","original_name":"clip.wav","content_type":"audio/wav","parent_job_id":"20000000-0000-0000-0000-000000000002"}')$q$,'Parent audio job is unavailable or not completed');
select public.test_expect_error($q$select public.audio_edit_reserve('20000000-0000-0000-0000-000000000010','{"version":1,"mode":"edit","instruction":"Make it gentler","original_name":"clip.wav","content_type":"audio/wav","parent_job_id":"20000000-0000-0000-0000-000000000003"}')$q$,'Parent audio job is unavailable or not completed');
select public.test_expect_error($q$select public.audio_edit_reserve('20000000-0000-0000-0000-000000000010','{"version":1,"mode":"edit","instruction":"Make it gentler","original_name":"clip.wav","content_type":"audio/wav","parent_job_id":"20000000-0000-0000-0000-000000000004"}')$q$,'Parent audio job is unavailable or not completed');

-- Malformed / out-of-bounds region checks
select public.test_expect_error($q$select public.audio_edit_reserve('20000000-0000-0000-0000-000000000010','{"version":1,"mode":"edit","instruction":"Clean region","original_name":"clip.wav","content_type":"audio/wav","region":"0-10"}')$q$,'Invalid audio edit region');
select public.test_expect_error($q$select public.audio_edit_reserve('20000000-0000-0000-0000-000000000010','{"version":1,"mode":"edit","instruction":"Clean region","original_name":"clip.wav","content_type":"audio/wav","region":{"start_s":0}}')$q$,'Invalid audio edit region');
select public.test_expect_error($q$select public.audio_edit_reserve('20000000-0000-0000-0000-000000000010','{"version":1,"mode":"edit","instruction":"Clean region","original_name":"clip.wav","content_type":"audio/wav","region":{"start_s":0,"end_s":5,"extra":1}}')$q$,'Invalid audio edit region');
select public.test_expect_error($q$select public.audio_edit_reserve('20000000-0000-0000-0000-000000000010','{"version":1,"mode":"edit","instruction":"Clean region","original_name":"clip.wav","content_type":"audio/wav","region":{"start_s":"0","end_s":5}}')$q$,'Invalid audio edit region');
select public.test_expect_error($q$select public.audio_edit_reserve('20000000-0000-0000-0000-000000000010','{"version":1,"mode":"edit","instruction":"Clean region","original_name":"clip.wav","content_type":"audio/wav","region":{"start_s":true,"end_s":5}}')$q$,'Invalid audio edit region');
select public.test_expect_error($q$select public.audio_edit_reserve('20000000-0000-0000-0000-000000000010','{"version":1,"mode":"edit","instruction":"Clean region","original_name":"clip.wav","content_type":"audio/wav","region":{"start_s":-1,"end_s":5}}')$q$,'Invalid audio edit region');
select public.test_expect_error($q$select public.audio_edit_reserve('20000000-0000-0000-0000-000000000010','{"version":1,"mode":"edit","instruction":"Clean region","original_name":"clip.wav","content_type":"audio/wav","region":{"start_s":5,"end_s":5}}')$q$,'Invalid audio edit region');
select public.test_expect_error($q$select public.audio_edit_reserve('20000000-0000-0000-0000-000000000010','{"version":1,"mode":"edit","instruction":"Clean region","original_name":"clip.wav","content_type":"audio/wav","region":{"start_s":10,"end_s":5}}')$q$,'Invalid audio edit region');
select public.test_expect_error($q$select public.audio_edit_reserve('20000000-0000-0000-0000-000000000010','{"version":1,"mode":"edit","instruction":"Clean region","original_name":"clip.wav","content_type":"audio/wav","region":{"start_s":1.0,"end_s":1.049}}')$q$,'Invalid audio edit region');
select public.test_expect_error($q$select public.audio_edit_reserve('20000000-0000-0000-0000-000000000010','{"version":1,"mode":"edit","instruction":"Clean region","original_name":"clip.wav","content_type":"audio/wav","region":{"start_s":0,"end_s":120.01}}')$q$,'Invalid audio edit region');
select public.test_expect_error($q$select public.audio_edit_reserve('20000000-0000-0000-0000-000000000010','{"version":1,"mode":"edit","instruction":"Clean region","original_name":"clip.wav","content_type":"audio/wav","region":{"start_s":0,"end_s":1e20}}')$q$,'Invalid audio edit region');

-- 3. Valid explain reservation with valid parent_job_id (uppercase normalized) and exact boundary region
select public.audio_edit_reserve('20000000-0000-0000-0000-000000000010','{"version":2,"mode":"edit","instruction":"What did you change here?","original_name":"parent.wav","content_type":"audio/wav","parent_job_id":"20000000-0000-0000-0000-000000000001","region":{"start_s":0,"end_s":120}}');
-- Idempotent retry with normalized UUID succeeds; conflicting region fails
select public.audio_edit_reserve('20000000-0000-0000-0000-000000000010','{"version":2,"mode":"edit","instruction":" What did you change here? ","original_name":"parent.wav","content_type":"audio/wav","parent_job_id":"20000000-0000-0000-0000-000000000001","region":{"start_s":0,"end_s":120}}');
select public.test_expect_error($q$select public.audio_edit_reserve('20000000-0000-0000-0000-000000000010','{"version":2,"mode":"edit","instruction":"What did you change here?","original_name":"parent.wav","content_type":"audio/wav","parent_job_id":"20000000-0000-0000-0000-000000000001","region":{"start_s":1,"end_s":10}}')$q$,'Request conflict');
insert into storage.objects(bucket_id,name,metadata) values('audio-prototype','00000000-0000-0000-0000-000000000001/20000000-0000-0000-0000-000000000010/input.wav','{"size":12000}');
select public.audio_prototype_submit('20000000-0000-0000-0000-000000000010');
reset role;

-- 4. Verify audio_edit_parent_context and explain finish boundaries
-- Authenticated users can never invoke worker-only parent_context RPC
set role authenticated;
set request.headers='{}';
set request.jwt.claim.sub='00000000-0000-0000-0000-000000000001';
select public.test_expect_error($q$select public.audio_edit_parent_context('20000000-0000-0000-0000-000000000010','00000000-0000-0000-0000-000000000000')$q$,'permission denied%');
reset role;

-- Anonymous caller without valid worker token is refused
set role anon;
set request.jwt.claim.sub='';
set request.headers='{}';
select public.test_expect_error($q$select public.audio_edit_parent_context('20000000-0000-0000-0000-000000000010','00000000-0000-0000-0000-000000000000')$q$,'Worker access denied');

set request.headers='{"x-hawa-audio-worker":"test-worker-token","x-hawa-audio-version":"3"}';
select id,attempt from public.audio_prototype_claim() \gset exp_

-- Stale attempt and completed jobs return null; valid running attempt returns bounded parent context
do $$ begin
 if public.audio_edit_parent_context('20000000-0000-0000-0000-000000000010',gen_random_uuid()) is not null then raise exception 'Stale attempt read parent context'; end if;
 if public.audio_edit_parent_context('20000000-0000-0000-0000-000000000001',gen_random_uuid()) is not null then raise exception 'Completed job returned parent context'; end if;
end $$;
select
 public.audio_edit_parent_context(:'exp_id',:'exp_attempt')->>'parent_job_id'='20000000-0000-0000-0000-000000000001'
 and public.audio_edit_parent_context(:'exp_id',:'exp_attempt')#>>'{summary,evidence_summary,findings,0,kind}'='noise'
 and public.audio_edit_parent_context(:'exp_id',:'exp_attempt')->>'source_sha256'=repeat('c',64)
 as ctx_ok \gset
\if :ctx_ok
\else
\quit 11
\endif

-- Expired parent, cross-owner parent, or cancelled running job must return null
reset role;
update public.audio_prototype_jobs set expires_at=now()-interval '1 minute' where id='20000000-0000-0000-0000-000000000001';
set role anon;
select public.audio_edit_parent_context(:'exp_id',:'exp_attempt') is not null as expired_ctx \gset
\if :expired_ctx
\quit 12
\endif
reset role;
update public.audio_prototype_jobs set expires_at=now()+interval '12 hours',owner_id='00000000-0000-0000-0000-000000000002' where id='20000000-0000-0000-0000-000000000001';
set role anon;
select public.audio_edit_parent_context(:'exp_id',:'exp_attempt') is not null as cross_owner_ctx \gset
\if :cross_owner_ctx
\quit 13
\endif
reset role;
update public.audio_prototype_jobs set owner_id='00000000-0000-0000-0000-000000000001' where id='20000000-0000-0000-0000-000000000001';
update public.audio_prototype_jobs set cancel_requested=true where id=:'exp_id';
set role anon;
select public.audio_edit_parent_context(:'exp_id',:'exp_attempt') is not null as cancelled_ctx \gset
\if :cancelled_ctx
\quit 14
\endif
reset role;
update public.audio_prototype_jobs set cancel_requested=false where id=:'exp_id';
set role service_role;
select public.audio_edit_parent_context(:'exp_id',:'exp_attempt')->>'parent_job_id'='20000000-0000-0000-0000-000000000001' as service_ctx_ok \gset
\if :service_ctx_ok
\else
\quit 15
\endif
reset role;

set role anon;
set request.jwt.claim.sub='';
set request.headers='{"x-hawa-audio-worker":"test-worker-token","x-hawa-audio-version":"3"}';

select public.test_expect_error(format('select public.audio_edit_finish(%L,%L,true,%L,%L,%L)',:'exp_id',:'exp_attempt','Bad','{"version":1,"policy_revision":"local-audio-edit-v1","outcome":"processed","operation":"explain","target":null,"cloud_ai":false,"reconstruction_applied":false}','{"version":1,"outcome":"processed","operation":"explain","reconstruction_applied":false}'),'Invalid local audio result summary');
select public.test_expect_error(format('select public.audio_edit_finish(%L,%L,true,%L,%L,%L)',:'exp_id',:'exp_attempt','Bad','{"version":1,"policy_revision":"local-audio-edit-v1","outcome":"explain","operation":"clean","target":null,"cloud_ai":false,"reconstruction_applied":false}','{"version":1,"outcome":"explain","operation":"clean","reconstruction_applied":false}'),'Invalid local audio result summary');
select public.test_expect_error(format('select public.audio_edit_finish(%L,%L,true,%L,%L,%L)',:'exp_id',:'exp_attempt','Bad','{"version":1,"policy_revision":"local-audio-edit-v1","outcome":"explain","operation":"explain","target":"speech","cloud_ai":false,"reconstruction_applied":false}','{"version":1,"outcome":"explain","operation":"explain","reconstruction_applied":false}'),'Invalid local audio target');
select public.test_expect_error(format('select public.audio_edit_finish(%L,%L,true,%L,%L,%L)',:'exp_id',:'exp_attempt','Bad','{"version":1,"policy_revision":"local-audio-edit-v1","outcome":"explain","operation":"explain","target":null,"parent_job_id":"20000000-0000-0000-0000-000000000099","cloud_ai":false,"reconstruction_applied":false}','{"version":1,"outcome":"explain","operation":"explain","reconstruction_applied":false}'),'Parent job reference mismatch');
select public.test_expect_error(format('select public.audio_edit_finish(%L,%L,true,%L,%L,%L)',:'exp_id',:'exp_attempt','Bad','{"version":1,"policy_revision":"local-audio-edit-v1","outcome":"explain","operation":"explain","target":null,"cloud_ai":false,"reconstruction_applied":false}','{"version":1,"outcome":"explain","operation":"explain","reconstruction_applied":false,"result":{"path":"bad","bytes":100,"sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}'),'Read-only explanation cannot publish audio artifacts');
select public.test_expect_error(format('select public.audio_edit_finish(%L,%L,true,%L,%L,%L)',:'exp_id',:'exp_attempt','Bad','{"version":1,"policy_revision":"local-audio-edit-v1","outcome":"explain","operation":"explain","target":null,"cloud_ai":false,"reconstruction_applied":false}','{"version":1,"outcome":"explain","operation":"explain","reconstruction_applied":false,"audio":{"sample_rate":48000,"frames":5760001,"channels":2}}'),'Invalid output timeline');

-- Smuggled object in audio-generated must fail explain finish
insert into storage.objects(bucket_id,name,metadata) values('audio-generated','00000000-0000-0000-0000-000000000001/'||:'exp_id'||'/'||:'exp_attempt'||'/result.wav','{"size":1000}');
select public.test_expect_error(format('select public.audio_edit_finish(%L,%L,true,%L,%L,%L)',:'exp_id',:'exp_attempt','Bad','{"version":1,"policy_revision":"local-audio-edit-v1","outcome":"explain","operation":"explain","target":null,"cloud_ai":false,"reconstruction_applied":false}','{"version":1,"outcome":"explain","operation":"explain","reconstruction_applied":false}'),'Read-only explanation cannot publish audio artifacts');
reset role;
delete from storage.objects where bucket_id='audio-generated' and name like '00000000-0000-0000-0000-000000000001/'||:'exp_id'||'/%';

-- Valid read-only explain finish with evidence_summary, compared_windows, parent_job_id, revision, and audio timeline
set role anon;
set request.jwt.claim.sub='';
set request.headers='{"x-hawa-audio-worker":"test-worker-token","x-hawa-audio-version":"3"}';
select public.audio_edit_finish(:'exp_id',:'exp_attempt',true,'Explained measured findings.',
 '{"version":1,"policy_revision":"local-audio-edit-v1","outcome":"explain","operation":"explain","target":null,"cloud_ai":false,"reconstruction_applied":false,"parent_job_id":"20000000-0000-0000-0000-000000000001","revision":2,"evidence_summary":{"findings":[{"kind":"hum_50hz","status":"measured"}]},"compared_windows":[{"start_s":0.9,"end_s":4.23}]}',
 '{"version":1,"outcome":"explain","operation":"explain","reconstruction_applied":false,"audio":{"sample_rate":48000,"frames":5760000,"channels":2},"source_sha256":"dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"}');
reset role;

do $$ begin
 if not exists(
  select 1 from public.audio_prototype_jobs
  where id='20000000-0000-0000-0000-000000000010'
  and state='completed' and phase='ready'
  and parent_job_id='20000000-0000-0000-0000-000000000001'
  and reference_path is null and result_path is null
  and summary->>'outcome'='explain'
  and summary->'revision'='2'::jsonb
 ) then raise exception 'Explain completion row state invalid'; end if;
end $$;

-- 5. Follow-up revision referencing completed explain job + exact 0.05s min region
set role authenticated;
set request.headers='{}';
set request.jwt.claim.sub='00000000-0000-0000-0000-000000000001';
select public.audio_edit_reserve('20000000-0000-0000-0000-000000000011','{"version":1,"mode":"edit","instruction":"Make it gentler here","original_name":"parent.wav","content_type":"audio/wav","parent_job_id":"20000000-0000-0000-0000-000000000010","region":{"start_s":0.1,"end_s":0.15}}');
insert into storage.objects(bucket_id,name,metadata) values('audio-prototype','00000000-0000-0000-0000-000000000001/20000000-0000-0000-0000-000000000011/input.wav','{"size":12000}');
select public.audio_prototype_submit('20000000-0000-0000-0000-000000000011');
reset role;

set role anon;
set request.jwt.claim.sub='';
set request.headers='{"x-hawa-audio-worker":"test-worker-token","x-hawa-audio-version":"3"}';
select id,attempt from public.audio_prototype_claim() \gset rev_
insert into storage.objects(bucket_id,name,metadata) values
 ('audio-generated','00000000-0000-0000-0000-000000000001/'||:'rev_id'||'/'||:'rev_attempt'||'/reference.wav','{"size":20000}'),
 ('audio-generated','00000000-0000-0000-0000-000000000001/'||:'rev_id'||'/'||:'rev_attempt'||'/result.wav','{"size":18000}');
select jsonb_build_object('version',1,'outcome','processed','operation','clean','reconstruction_applied',false,
 'reference',jsonb_build_object('path','00000000-0000-0000-0000-000000000001/'||:'rev_id'||'/'||:'rev_attempt'||'/reference.wav','bytes',20000,'sha256',repeat('e',64)),
 'result',jsonb_build_object('path','00000000-0000-0000-0000-000000000001/'||:'rev_id'||'/'||:'rev_attempt'||'/result.wav','bytes',18000,'sha256',repeat('f',64)),
 'audio',jsonb_build_object('sample_rate',48000,'frames',48000,'channels',2),'source_sha256',repeat('a',64)) as manifest \gset rev_
select public.audio_edit_finish(:'rev_id',:'rev_attempt',true,'Revised gently.','{"version":1,"policy_revision":"local-audio-edit-v1","outcome":"processed","operation":"clean","target":null,"parent_job_id":"20000000-0000-0000-0000-000000000010","revision":3,"cloud_ai":false,"reconstruction_applied":false}',:'rev_manifest');
reset role;

select 'audio-aware parent lineage, region bounds, and read-only explain boundaries passed' as result;
