-- Backfill template for a gappy or single-point indicator series.
--
-- WHY THIS EXISTS
-- Several scored indicators carry full weight off one stale reading, so they
-- hold the score in place instead of informing it. As of Aug 2026:
--   household_debt_gdp  1 reading, 2025-06-30, weight 25 (18.5% of the score)
--   mortgage_stress_rate 1 reading, 2026-03-24, weight 15 (11.1%)
--   credit_growth        missing 2026-03 and 2026-04
--   wage_growth          missing the 2025-12 quarter
-- With 3+ points in the window the engine's own trend and volatility
-- machinery starts working and the problem dissolves — no engine change.
--
-- ⚠️ PICK ONE SOURCE AND STAY WITH IT.
-- Published household-debt-to-GDP figures for Australia differ by up to 10
-- percentage points depending on methodology (IMF FSI ~110, Trading
-- Economics ~113.4, CEIC ~120.3 for the same quarter). That spread crosses
-- this project's own warning (110) and danger (120) thresholds, so mixing
-- sources inside one series will move the score for no real-world reason.
--
-- SERIES IDENTIFIED (Dec 2026, correcting the Aug 2026 note that said ABS
-- 5232.0): household_debt_gdp is the Bank for International Settlements (BIS)
-- series "Credit from All sectors to Households & NPISHs at Market value,
-- Percentage of GDP, Adjusted for breaks", key Q.AU.H.A.M.770.A. Trading
-- Economics republishes it. It is NOT the IMF FSI family (108-112) and NOT
-- CEIC (119-120). The BIS revises recent quarters by 0.1 or 0.2 with each
-- release, so refresh those when adding a new one (migration 0027 did).
--
-- ⚠️ AND NOTE WHAT A BACKFILL WILL AND WILL NOT FIX.
-- History makes the chart real and gives context. It will NOT unfreeze the
-- weight: household_debt_gdp is quarterly, and the engine needs 2 readings
-- inside 3 months to trend and 3 inside 6 months to measure volatility. A
-- quarterly series reliably supplies 1 and 2. Verified in
-- web/tests/window-context.test.ts: a complete 12-quarter backfill still
-- reports can_trend=false and can_measure_volatility=false. Only
-- frequency-aware windows would change that — a scoring change, so it is
-- deliberately not made here.
--
-- WHERE TO GET THE NUMBERS
--   household_debt_gdp   BIS total credit: each March, June, September and
--                        December, 5 to 6 months after the quarter ends. Free,
--                        no key, with the header
--                        Accept: application/vnd.sdmx.data+csv;version=1.0.0
--                        https://stats.bis.org/api/v1/data/WS_TC/Q.AU.H.A.M.770.A/all?startPeriod=2025
--   mortgage_stress_rate Roy Morgan's share of mortgage holders "At Risk":
--                        monthly, 3 to 6 weeks after the month ends
--                        (Digital Finance Analytics publishes a different series)
--   credit_growth        RBA D1 Growth in Financial Aggregates (monthly)
--   wage_growth          ABS 6345.0 Wage Price Index (quarterly)
--
-- HOW TO USE
-- Manual readings belong in economic_indicators (the n8n feed owns
-- economic_indicators_history). Edit the VALUES list and run in the
-- Supabase SQL editor. Safe to re-run: ON CONFLICT updates in place.
-- Migration 0001 constrains indicator_name and 0006 rejects implausible
-- values, so a typo or a bad figure fails loudly rather than landing.

INSERT INTO public.economic_indicators (date, indicator_name, value, source)
VALUES
    -- Date each reading the 1st of its month, or of its quarter's last month.
    -- date        indicator               value   source (be specific — it shows on /audit)
    ('2026-09-01', 'household_debt_gdp',    000.0, 'BIS total credit, households, Q3 2026 (Mar 2027 release)'),
    ('2026-11-01', 'mortgage_stress_rate',  000.0, 'Roy Morgan Mortgage Stress Nov 2026')
ON CONFLICT (date, indicator_name)
DO UPDATE SET value = EXCLUDED.value, source = EXCLUDED.source;

-- Check what landed:
-- SELECT date, value, source FROM economic_indicators_combined
-- WHERE indicator_name = 'household_debt_gdp' ORDER BY date;
--
-- Then reload /audit — the indicator should drop out of the
-- "riding on data that can't move" panel once it has 2+ recent readings.
