-- ALREADY APPLIED to production on 2026-12-14 (Supabase migration 20261213231746,
-- "wodonga_days_on_market_nov_2026"). Kept here as a record — do not re-run.

-- Days on market for Wodonga, November 2026, from Hotspotting (Thermometer
-- Score page, snapshot 30 Nov 2026: "median selling time of 33 days").
-- Lincoln supplied the figure on 14 Dec 2026 and asked for it to be added.
--
-- Wodonga's earlier readings: 36 in April 2026 (Hotspotting) and 32 in
-- August 2026 (HtAG, which now locks days on market behind a paid plan).
-- 33 is still over 30, so the location score doesn't change.
--
-- Only days on market is taken from that page. Its vacancy (1.3%) and
-- 12-month growth (+7.0%, sold prices) measure different things from the
-- SQM figures the Monday feed saves for every location, so they stay out.
--
-- Insert only. To undo, delete this one row.

DO $$
DECLARE n integer;
BEGIN
  SELECT count(*) INTO n FROM public.property_data
   WHERE metric_name = 'days_on_market' AND location = 'Wodonga VIC' AND date = '2026-11-01';
  IF n <> 0 THEN RAISE EXCEPTION 'November 2026 days on market already saved for Wodonga'; END IF;

  INSERT INTO public.property_data (date, location, metric_name, value, source)
  VALUES ('2026-11-01', 'Wodonga VIC', 'days_on_market', 33, 'Hotspotting Nov 2026: median selling time (snapshot 30 Nov)');
END $$;
