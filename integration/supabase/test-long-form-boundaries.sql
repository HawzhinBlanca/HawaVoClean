-- Boundary verification for 202611300001_audio_long_form_1h.sql (2 GB / 2h + scoped TUS RLS).
\set ON_ERROR_STOP on
do $$
declare
 u1 constant uuid := '00000000-0000-0000-0000-000000000001';
 u2 constant uuid := '00000000-0000-0000-0000-000000000002';
 j1 constant uuid := '40000000-0000-0000-0000-000000000001';
 j2 constant uuid := '40000000-0000-0000-0000-000000000002';
 j3 constant uuid := '40000000-0000-0000-0000-000000000003';
 attempt1 uuid;
 attempt2 uuid;
 cap jsonb;
 ok boolean;
 prefix text;
 h constant text := repeat('a', 64);
 limit_proto bigint;
 limit_gen bigint;
begin
 insert into public.audio_prototype_worker_config(singleton,token_sha256)
  values(true,encode(sha256('worker-secret'::bytea),'hex'))
  on conflict(singleton) do update set token_sha256=excluded.token_sha256;

 -- 1. Verify storage bucket limits and expanded MIME types
 select file_size_limit into limit_proto from storage.buckets where id='audio-prototype';
 select file_size_limit into limit_gen from storage.buckets where id='audio-generated';
 assert limit_proto = 2000000000, 'audio-prototype limit mismatch';
 assert limit_gen = 2000000000, 'audio-generated limit mismatch';
 assert exists(select 1 from storage.buckets where id='audio-prototype' and 'audio/mpeg' = any(allowed_mime_types) and 'audio/flac' = any(allowed_mime_types) and 'video/quicktime' = any(allowed_mime_types)), 'expanded mime types missing';

 -- Publish worker capabilities
 perform set_config('request.headers', json_build_object('x-hawa-audio-worker','worker-secret','x-hawa-audio-version','3')::text, true);
 set local role anon;
 perform public.audio_auto_publish_capabilities(jsonb_build_object(
  'version',1,'cloud_ai',false,
  'auto',jsonb_build_object('available',true,'reason','ready'),
  'reconstruction',jsonb_build_object('available',false,'reason','off')
 ));
 perform public.audio_edit_publish_capabilities(jsonb_build_object(
  'version',1,'cloud_ai',false,
  'chat',jsonb_build_object('available',true,'reason','ready'),
  'separation',jsonb_build_object('available',true,'reason','ready')
 ));
 reset role;

 -- 2. Verify capabilities publish the new 2 GB / 2 hour limits
 perform set_config('request.jwt.claim.sub', u1::text, true);
 set local role authenticated;
 cap := public.audio_auto_capabilities();
 assert (cap#>>'{limits,max_source_bytes}')::bigint = 2000000000, 'auto max_source_bytes mismatch';
 assert (cap#>>'{limits,max_seconds}')::int = 7200, 'auto max_seconds mismatch';
 assert (cap#>>'{limits,max_job_bytes}')::bigint = 5000000000, 'auto max_job_bytes mismatch';
 cap := public.audio_edit_capabilities();
 assert (cap#>>'{limits,max_source_bytes}')::bigint = 2000000000, 'edit max_source_bytes mismatch';
 assert (cap#>>'{limits,max_seconds}')::int = 7200, 'edit max_seconds mismatch';
 assert (cap#>>'{limits,max_separation_seconds}')::int = 180, 'edit max_separation_seconds mismatch';

 -- 3. Reserve 1-hour FLAC auto job, verify scoped TUS UPDATE works ONLY while uploading
 perform public.audio_auto_reserve(j1, jsonb_build_object(
  'version',1,'mode','auto','delivery','natural',
  'reconstruction',jsonb_build_object('allow',false,'consent_version',null),
  'original_name','podcast-hour.flac','content_type','audio/flac'
 ));
 insert into storage.objects(bucket_id,name,metadata)
  values('audio-prototype', u1::text||'/'||j1::text||'/input.wav', jsonb_build_object('size','650000000'));
 update storage.objects set metadata=jsonb_build_object('size','989000000')
  where bucket_id='audio-prototype' and name=u1::text||'/'||j1::text||'/input.wav';
 perform public.audio_prototype_submit(j1);
 -- After submit, owner UPDATE must be blocked by RLS (0 rows updated)
 update storage.objects set metadata=jsonb_build_object('size','1')
  where bucket_id='audio-prototype' and name=u1::text||'/'||j1::text||'/input.wav';
 reset role;
 assert exists(select 1 from storage.objects where bucket_id='audio-prototype' and name=u1::text||'/'||j1::text||'/input.wav' and metadata->>'size'='989000000'), 'post-submit input mutated';

 -- 4. Worker claims, TUS-uploads 1-hour stereo PCM24 (1,036,800,044 bytes) outputs, and finishes
 perform set_config('request.headers', json_build_object('x-hawa-audio-worker','worker-secret','x-hawa-audio-version','3')::text, true);
 set local role anon;
 select attempt into attempt1 from public.audio_prototype_claim();
 assert attempt1 is not null, 'claim j1 failed';
 prefix := u1::text||'/'||j1::text||'/'||attempt1::text||'/';
 insert into storage.objects(bucket_id,name,metadata)
  values('audio-generated', prefix||'reference.wav', jsonb_build_object('size','500000000'));
 -- Worker TUS UPDATE while running succeeds
 update storage.objects set metadata=jsonb_build_object('size','1036800044')
  where bucket_id='audio-generated' and name=prefix||'reference.wav';
 insert into storage.objects(bucket_id,name,metadata)
  values('audio-generated', prefix||'result.wav', jsonb_build_object('size','1036800044'));
 -- 1 hour (3600s) stereo 48 kHz = 172,800,000 frames succeeds!
 ok := public.audio_auto_finish(
  j1, attempt1, true, 'Ready.',
  jsonb_build_object('version',1,'policy_revision','speech-preserve-v1','outcome','processed','reconstruction_applied',false),
  jsonb_build_object(
   'version',1,'outcome','processed','reconstruction_applied',false,'source_sha256',h,
   'audio',jsonb_build_object('sample_rate',48000,'frames',172800000,'channels',2),
   'reference',jsonb_build_object('path',prefix||'reference.wav','bytes',1036800044,'sha256',h),
   'result',jsonb_build_object('path',prefix||'result.wav','bytes',1036800044,'sha256',h)
  )
 );
 assert ok, '1h auto finish failed';
 -- After completion, worker UPDATE on audio-generated must be blocked (0 rows updated)
 update storage.objects set metadata=jsonb_build_object('size','1')
  where bucket_id='audio-generated' and name=prefix||'result.wav';
 reset role;
 assert exists(select 1 from storage.objects where bucket_id='audio-generated' and name=prefix||'result.wav' and metadata->>'size'='1036800044'), 'post-finish output mutated';

 -- 5. Test 2-hour edit with region > 120s (e.g. 3500..3600s) and fail-closed > 7200s
 perform set_config('request.jwt.claim.sub', u1::text, true);
 set local role authenticated;
 begin
  perform public.audio_edit_reserve(j2, jsonb_build_object(
   'version',2,'mode','edit','instruction','Clean noise gently',
   'original_name','lecture.mp3','content_type','audio/mpeg',
   'region',jsonb_build_object('start_s',7190,'end_s',7201)
  ));
  raise exception 'should have rejected region > 7200';
 exception when others then
  assert sqlerrm like '%Invalid audio edit region%', 'unexpected region error: ' || sqlerrm;
 end;
 perform public.audio_edit_reserve(j2, jsonb_build_object(
  'version',2,'mode','edit','instruction','Clean noise gently',
  'original_name','lecture.mp3','content_type','audio/mpeg',
  'region',jsonb_build_object('start_s',3500.5,'end_s',3600.0)
 ));
 insert into storage.objects(bucket_id,name,metadata)
  values('audio-prototype', u1::text||'/'||j2::text||'/input.wav', jsonb_build_object('size','120000000'));
 perform public.audio_prototype_submit(j2);
 reset role;

 -- Worker claims j2: reject > 7200s (345600001 frames), accept exact 7200s (345600000 frames)
 perform set_config('request.headers', json_build_object('x-hawa-audio-worker','worker-secret','x-hawa-audio-version','3')::text, true);
 set local role anon;
 select attempt into attempt2 from public.audio_prototype_claim();
 assert attempt2 is not null, 'claim j2 failed';
 prefix := u1::text||'/'||j2::text||'/'||attempt2::text||'/';
 insert into storage.objects(bucket_id,name,metadata)
  values('audio-generated', prefix||'reference.wav', jsonb_build_object('size','1382400044')),
        ('audio-generated', prefix||'result.wav', jsonb_build_object('size','1382400044'));
 begin
  perform public.audio_edit_finish(
   j2, attempt2, true, 'Too long.',
   jsonb_build_object('version',1,'policy_revision','local-audio-edit-v1','outcome','processed','operation','clean','target',null,'cloud_ai',false,'reconstruction_applied',false),
   jsonb_build_object(
    'version',1,'outcome','processed','operation','clean','reconstruction_applied',false,'source_sha256',h,
    'audio',jsonb_build_object('sample_rate',48000,'frames',345600001,'channels',2),
    'reference',jsonb_build_object('path',prefix||'reference.wav','bytes',1382400044,'sha256',h),
    'result',jsonb_build_object('path',prefix||'result.wav','bytes',1382400044,'sha256',h)
   )
  );
  raise exception 'should have rejected >7200s';
 exception when others then
  assert sqlerrm like '%Invalid output timeline%', 'unexpected timeline error: ' || sqlerrm;
 end;

 ok := public.audio_edit_finish(
  j2, attempt2, true, 'Ready.',
  jsonb_build_object('version',1,'policy_revision','local-audio-edit-v1','outcome','processed','operation','clean','target',null,'cloud_ai',false,'reconstruction_applied',false),
  jsonb_build_object(
   'version',1,'outcome','processed','operation','clean','reconstruction_applied',false,'source_sha256',h,
   'audio',jsonb_build_object('sample_rate',48000,'frames',345600000,'channels',2),
   'reference',jsonb_build_object('path',prefix||'reference.wav','bytes',1382400044,'sha256',h),
   'result',jsonb_build_object('path',prefix||'result.wav','bytes',1382400044,'sha256',h)
  )
 );
 assert ok, '2h edit finish failed';
 reset role;

 -- 6. Cross-user isolation: u2 cannot update u1's uploading slot
 perform set_config('request.jwt.claim.sub', u1::text, true);
 set local role authenticated;
 perform public.audio_auto_reserve(j3, jsonb_build_object(
  'version',1,'mode','auto','delivery','natural',
  'reconstruction',jsonb_build_object('allow',false,'consent_version',null),
  'original_name','u1.wav','content_type','audio/wav'
 ));
 insert into storage.objects(bucket_id,name,metadata)
  values('audio-prototype', u1::text||'/'||j3::text||'/input.wav', jsonb_build_object('size','1024'));
 reset role;
 perform set_config('request.jwt.claim.sub', u2::text, true);
 set local role authenticated;
 update storage.objects set metadata=jsonb_build_object('size','9999')
  where bucket_id='audio-prototype' and name=u1::text||'/'||j3::text||'/input.wav';
 reset role;
 assert exists(select 1 from storage.objects where bucket_id='audio-prototype' and name=u1::text||'/'||j3::text||'/input.wav' and metadata->>'size'='1024'), 'cross-user TUS update leaked';

 raise notice 'ALL LONG-FORM 2GB/2H SQL BOUNDARY TESTS PASSED';
end $$;
