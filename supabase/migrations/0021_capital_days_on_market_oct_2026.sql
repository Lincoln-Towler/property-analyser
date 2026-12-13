-- ALREADY APPLIED to production on 2026-12-14 (Supabase migration 20261213231426,
-- "capital_days_on_market_oct_2026"). Kept here as a record — do not re-run.

-- Days on market for the four capitals, three months to October 2026, from
-- Cotality's Monthly Housing Chart Pack (November 2026 edition, "Median days
-- on market", page 21). Approved by Lincoln on 14 Dec 2026.
--
-- Same series as the August 2026 capital readings ("Cotality/HtAG Aug 2026"):
-- Cotality's median days on market over three months, all dwellings.
--
--   Sydney    42 -> 46
--   Brisbane  28 -> 41   (now over 30, so it loses the location score's +10)
--   Adelaide  24 -> 37   (same)
--   Perth     18 -> 28
--
-- The regional locations aren't updated. HtAG, their August source, now locks
-- days on market behind a paid plan; PRD's next Tamworth report is due in early
-- 2027; and Domain's free figures are a different measure (12-month average,
-- 3-bed houses), so mixing them in would move scores for no market reason.
--
-- Insert only: no existing row changes, so there's no backup table. The August
-- readings stay as history. To undo, delete these four rows.

DO $$
DECLARE n integer;
BEGIN
  SELECT count(*) INTO n FROM public.property_data
   WHERE metric_name = 'days_on_market' AND date = '2026-10-01'
     AND location IN ('Sydney NSW', 'Brisbane QLD', 'Adelaide SA', 'Perth WA');
  IF n <> 0 THEN RAISE EXCEPTION 'October 2026 days on market already saved for % capital(s)', n; END IF;

  INSERT INTO public.property_data (date, location, metric_name, value, source) VALUES
    ('2026-10-01', 'Sydney NSW',   'days_on_market', 46, 'Cotality chart pack Nov 2026: median, 3 months to Oct'),
    ('2026-10-01', 'Brisbane QLD', 'days_on_market', 41, 'Cotality chart pack Nov 2026: median, 3 months to Oct'),
    ('2026-10-01', 'Adelaide SA',  'days_on_market', 37, 'Cotality chart pack Nov 2026: median, 3 months to Oct'),
    ('2026-10-01', 'Perth WA',     'days_on_market', 28, 'Cotality chart pack Nov 2026: median, 3 months to Oct');
  GET DIAGNOSTICS n = ROW_COUNT;
  IF n <> 4 THEN RAISE EXCEPTION 'Expected to insert 4 rows, inserted %', n; END IF;
END $$;
