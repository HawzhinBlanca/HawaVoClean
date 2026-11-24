\set ON_ERROR_STOP on
insert into public.audio_prototype_worker_config(token_sha256) values(encode(sha256(convert_to('test-worker-token','UTF8')),'hex'));
set role authenticated;
set request.jwt.claim.sub='00000000-0000-0000-0000-000000000001';
select public.audio_prototype_reserve('10000000-0000-0000-0000-000000000001','Clean noise');
-- Repeated acceptance recovers the same reservation.
select public.audio_prototype_reserve('10000000-0000-0000-0000-000000000001','Clean noise');
insert into storage.objects values('audio-prototype','00000000-0000-0000-0000-000000000001/10000000-0000-0000-0000-000000000001/input.wav');
select public.audio_prototype_submit('10000000-0000-0000-0000-000000000001');
set request.jwt.claim.sub='00000000-0000-0000-0000-000000000002';
do $$ begin
 if exists(select 1 from public.audio_prototype_jobs) then raise exception 'Cross-account job visible'; end if;
 if exists(select 1 from storage.objects) then raise exception 'Cross-account object visible'; end if;
 begin
  perform public.audio_prototype_reserve('10000000-0000-0000-0000-000000000002','Clean noise');
  raise exception 'Second admission unexpectedly succeeded';
 exception when raise_exception then
  if sqlerrm not like 'The prototype is busy%' then raise; end if;
 end;
 begin
  perform public.audio_prototype_claim(); raise exception 'Browser claimed work';
 exception when insufficient_privilege then null; end;
end $$;
select public.audio_prototype_cancel('10000000-0000-0000-0000-000000000001');
reset role;
do $$ begin
 if (select cancel_requested from public.audio_prototype_jobs limit 1) then raise exception 'Cross-account cancel'; end if;
end $$;
set role service_role;
set request.headers='{"x-hawa-audio-worker":"test-worker-token"}';
select public.audio_prototype_claim();
reset role;
set role anon;
do $$ begin
 if (select count(*) from storage.objects)<>1 then raise exception 'Worker source access failed'; end if;
 begin
  insert into storage.objects values('audio-prototype','another-owner/output.wav');
  raise exception 'Worker escaped assignment';
 exception when insufficient_privilege then null; end;
 begin
  perform * from public.audio_prototype_worker_config;
  raise exception 'Worker could read credential hash';
 exception when insufficient_privilege then null; end;
end $$;
set request.headers='{}';
do $$ begin
 begin
  perform public.audio_prototype_claim(); raise exception 'Anonymous caller claimed work';
 exception when raise_exception then
  if sqlerrm<>'Worker access denied' then raise; end if;
 end;
end $$;
set request.headers='{"x-hawa-audio-worker":"test-worker-token"}';
reset role;
set role service_role;
do $$ begin
 if exists(select 1 from public.audio_prototype_claim()) then raise exception 'Overlapping claim'; end if;
 if public.audio_prototype_finish('10000000-0000-0000-0000-000000000001',gen_random_uuid(),true,'bad') then raise exception 'Stale receipt accepted'; end if;
 if public.audio_prototype_heartbeat('10000000-0000-0000-0000-000000000001',gen_random_uuid()) then raise exception 'Stale heartbeat accepted'; end if;
end $$;
reset role;
set request.headers='{}';
set role authenticated;
set request.jwt.claim.sub='00000000-0000-0000-0000-000000000001';
select public.audio_prototype_cancel('10000000-0000-0000-0000-000000000001');
reset role;
do $$ declare receipt uuid; begin
 perform set_config('request.headers','{"x-hawa-audio-worker":"test-worker-token"}',true);
 select attempt into receipt from public.audio_prototype_jobs limit 1;
 if public.audio_prototype_heartbeat('10000000-0000-0000-0000-000000000001',receipt) then raise exception 'Cancelled work continued'; end if;
 perform public.audio_prototype_finish('10000000-0000-0000-0000-000000000001',receipt,true,'late completion');
 if (select state from public.audio_prototype_jobs limit 1)<>'cancelled' then raise exception 'Cancellation lost'; end if;
end $$;
update auth.users set enabled=false where id='00000000-0000-0000-0000-000000000001';
set role authenticated;
do $$ begin
 if exists(select 1 from public.audio_prototype_jobs) then raise exception 'Revoked account can read'; end if;
end $$;
reset role;
-- A browser lost mid-upload must not block all future visitors indefinitely.
set role authenticated;
set request.jwt.claim.sub='00000000-0000-0000-0000-000000000002';
select public.audio_prototype_reserve('10000000-0000-0000-0000-000000000002','Clean noise');
reset role;
update public.audio_prototype_jobs set created_at=now()-interval '11 minutes' where id='10000000-0000-0000-0000-000000000002';
set role authenticated;
select public.audio_prototype_reserve('10000000-0000-0000-0000-000000000003','Clean noise');
reset role;
do $$ begin
 if (select state from public.audio_prototype_jobs where id='10000000-0000-0000-0000-000000000002')<>'failed' then raise exception 'Abandoned upload blocked admission'; end if;
end $$;
select 'ownership, idempotency, global admission, worker authorization, fencing, cancellation and revocation passed' as result;
