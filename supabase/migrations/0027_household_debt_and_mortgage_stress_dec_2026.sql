-- ALREADY APPLIED to production on 2026-12-16 (Supabase migration 20261216015054,
-- "household_debt_and_mortgage_stress_dec_2026"). Kept here as a record — do not re-run.

-- Household debt and mortgage stress brought up to date, from the publishers'
-- own releases. Approved by Lincoln on 16 Dec 2026.
--
-- Household debt to GDP: the Bank for International Settlements (BIS) series
-- "Credit from All sectors to Households & NPISHs at Market value, Percentage
-- of GDP, Adjusted for breaks", release of 7 Dec 2026
-- (https://data.bis.org/topics/TOTAL_CREDIT/BIS,WS_TC,2.0/Q.AU.H.A.M.770.A).
--   * New: March 2026 114.1, June 2026 115.2. September 2026 is due 15 Mar 2027.
--   * Revised by the BIS since they were saved: September 2025 113.4 -> 113.2,
--     December 2025 114.0 -> 113.8.
--   * June 2025 stays at 113.7, the same in both. It was labelled "ABS" and the
--     other two "BIS via Trading Economics"; all five now carry one BIS label.
--     Trading Economics republishes this BIS series, so it's one series throughout.
--
-- Mortgage stress: Roy Morgan's share of mortgage holders "At Risk", three
-- months to October 2026: 30.9, published 8 Dec 2026
-- (https://www.roymorgan.com/findings/10408-mortgage-stress-risk-october-2026).
-- The release compares it with September (31.8) and January (23.9), as saved here.
--
-- The market score doesn't change: 37.17 on 16 Dec 2026, before and after.
--
-- To undo: delete the three new rows, and copy value and source back for the
-- other three from economic_indicators_backup_20261216.

create table public.economic_indicators_backup_20261216 as table public.economic_indicators;
-- Keep the backup private (no API access)
alter table public.economic_indicators_backup_20261216 enable row level security;
comment on table public.economic_indicators_backup_20261216 is 'Snapshot before the household debt and mortgage stress update on 2026-12-16. Safe to drop once happy.';

DO $$
DECLARE n integer;
BEGIN
  -- Stop if the rows aren't what Lincoln was shown
  SELECT count(*) INTO n FROM public.economic_indicators
   WHERE indicator_name = 'household_debt_gdp'
     AND (date, round(value::numeric, 1)) IN (('2025-06-01', 113.7), ('2025-09-01', 113.4), ('2025-12-01', 114.0));
  IF n <> 3 THEN RAISE EXCEPTION 'Expected the three household debt readings as they were, found %', n; END IF;

  SELECT count(*) INTO n FROM public.economic_indicators_combined
   WHERE (indicator_name = 'household_debt_gdp' AND date > '2025-12-01')
      OR (indicator_name = 'mortgage_stress_rate' AND date > '2026-09-01');
  IF n <> 0 THEN RAISE EXCEPTION 'Newer readings are already saved (%)', n; END IF;

  INSERT INTO public.economic_indicators (date, indicator_name, value, source) VALUES
    ('2026-03-01', 'household_debt_gdp',   114.1, 'BIS total credit, households, Q1 2026 (Dec 2026 release)'),
    ('2026-06-01', 'household_debt_gdp',   115.2, 'BIS total credit, households, Q2 2026 (Dec 2026 release)'),
    ('2026-10-01', 'mortgage_stress_rate',  30.9, 'Roy Morgan Mortgage Stress Oct 2026');

  UPDATE public.economic_indicators e
     SET value = v.value, source = v.source
    FROM (VALUES
      (DATE '2025-06-01', 113.7, 'BIS total credit, households, Q2 2025 (Dec 2026 release)'),
      (DATE '2025-09-01', 113.2, 'BIS total credit, households, Q3 2025 (Dec 2026 release)'),
      (DATE '2025-12-01', 113.8, 'BIS total credit, households, Q4 2025 (Dec 2026 release)')
    ) AS v(date, value, source)
   WHERE e.indicator_name = 'household_debt_gdp' AND e.date = v.date;
  GET DIAGNOSTICS n = ROW_COUNT;
  IF n <> 3 THEN RAISE EXCEPTION 'Expected to update 3 rows, updated %', n; END IF;
END $$;
