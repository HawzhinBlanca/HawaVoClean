-- Test-only helpers; never apply this file to production.
create or replace function public.test_expect_error(statement text, expected_message text default null)
returns void language plpgsql as $$
begin
 begin execute statement;
 exception when others then
  if expected_message is not null and sqlerrm not like expected_message then raise exception 'Unexpected error: % (wanted %)',sqlerrm,expected_message; end if;
  return;
 end;
 raise exception 'Expected refusal: %',statement;
end $$;
grant execute on function public.test_expect_error(text,text) to anon,authenticated;
