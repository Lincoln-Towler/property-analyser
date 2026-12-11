-- ALREADY APPLIED to production on 2026-12-12 (Supabase migration 20261211220622,
-- "btc_backup_before_band_buffer_20261212"). Kept here as a record — do not re-run.

-- Snapshot of the BTC log and price levels before the 2.5% band buffer and the
-- trial-run marking (0019), so either can be undone.
create table public.btc_signal_log_backup_20261212 as table public.btc_signal_log;
create table public.btc_key_levels_backup_20261212 as table public.btc_key_levels;
-- Keep the backups private (no API access)
alter table public.btc_signal_log_backup_20261212 enable row level security;
alter table public.btc_key_levels_backup_20261212 enable row level security;
comment on table public.btc_signal_log_backup_20261212 is 'Snapshot before the BTC band buffer on 2026-12-12. Safe to drop once happy.';
comment on table public.btc_key_levels_backup_20261212 is 'Snapshot before the BTC band buffer on 2026-12-12. Safe to drop once happy.';
