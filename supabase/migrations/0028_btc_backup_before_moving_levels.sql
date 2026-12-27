-- ALREADY APPLIED to production on 2026-12-27 (Supabase migration 20261227063330,
-- "btc_backup_before_moving_levels"). Kept here as a record — do not re-run.

-- Snapshot of the BTC levels, log and flags before the levels start to follow the
-- 200-week average (0029) and guests' views come out of the flags (0030), so
-- either can be undone.
create table public.btc_key_levels_backup_20261227 as table public.btc_key_levels;
create table public.btc_signal_log_backup_20261227 as table public.btc_signal_log;
create table public.btc_context_flags_backup_20261227 as table public.btc_context_flags;
-- Keep the backups private (no API access)
alter table public.btc_key_levels_backup_20261227 enable row level security;
alter table public.btc_signal_log_backup_20261227 enable row level security;
alter table public.btc_context_flags_backup_20261227 enable row level security;
comment on table public.btc_key_levels_backup_20261227 is 'Snapshot before the BTC levels began to follow the 200-week average on 2026-12-27. Safe to drop once happy.';
comment on table public.btc_signal_log_backup_20261227 is 'Snapshot before the BTC levels began to follow the 200-week average on 2026-12-27. Safe to drop once happy.';
comment on table public.btc_context_flags_backup_20261227 is 'Snapshot before guests'' views came out of the BTC flags on 2026-12-27. Safe to drop once happy.';
