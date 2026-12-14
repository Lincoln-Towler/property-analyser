-- ALREADY APPLIED to production on 2026-12-14 (Supabase migration 20261214023410,
-- "location_pages_tables"). Kept here as a record — do not re-run.
--
-- Two new tables for the location pages (/locations/[slug]). Lincoln agreed to
-- them on 14 Dec 2026. Nothing that existed before changes, so there was nothing
-- to back up. Like every table here, the public can only read them: 0015's
-- default privileges leave anon and authenticated without write permissions,
-- and RLS lets them SELECT. n8n and the site write with the service role.

-- 1. location_facts: the slower figures behind each location page.
--    ABS population, migration, building approvals and industry mix; DEWR's
--    Small Area Labour Markets; SQM's long asking-price and listings history.
--    Loaded by supabase/loaders/location_facts.mjs.
--
--    as_of is the date a figure applies to:
--    - a stock: the day it was measured (population at 30 June)
--    - a total over a period: the period's last day (a financial year's
--      approvals on 30 June, a quarter's labour figures on the quarter's last
--      day, a month's listings on the month's last day)
--    - Census figures: Census night
--    - SQM's asking price: the weekly reading the 13-week average ends on
CREATE TABLE public.location_facts (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  location text NOT NULL,           -- as in property_data, e.g. 'Wodonga VIC'
  metric_name text NOT NULL,        -- e.g. 'population', 'unemployment_rate', 'listings'
  detail text NOT NULL DEFAULT '',  -- a breakdown inside the metric: the industry, the listing age
  as_of date NOT NULL,
  value numeric NOT NULL,
  source text NOT NULL,
  source_url text,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (location, metric_name, detail, as_of)
);

-- 2. location_projects: infrastructure and investment projects, entered by hand
--    and checked against the council, government or company behind each one.
--    Hotspotting's list is only a lead list: a project goes in once a primary
--    source confirms it, and source_url points there.
--    Status 'committed' means funded and approved but not started. The
--    EMPIRICAL Infrastructure test counts committed and under_construction.
CREATE TABLE public.location_projects (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  location text NOT NULL,
  name text NOT NULL,
  category text NOT NULL,           -- health, energy, education, housing, industry, water, transport…
  status text NOT NULL CHECK (status IN ('proposed', 'committed', 'under_construction', 'complete', 'cancelled')),
  value_m numeric,                  -- $ million as the source states it; NULL when it doesn't say
  start_year int,
  finish_year int,                  -- expected, or actual once complete
  distance_km numeric,              -- approximate, from the town centre
  summary text NOT NULL,            -- one line, in our own words
  source_name text NOT NULL,
  source_url text NOT NULL,
  checked_on date NOT NULL,         -- when it was last confirmed against the source
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (location, name)
);

ALTER TABLE public.location_facts ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.location_projects ENABLE ROW LEVEL SECURITY;

CREATE POLICY public_read ON public.location_facts FOR SELECT TO anon, authenticated USING (true);
CREATE POLICY public_read ON public.location_projects FOR SELECT TO anon, authenticated USING (true);

-- 0015's default privileges already do this for tables postgres creates; say it anyway.
REVOKE INSERT, UPDATE, DELETE, TRUNCATE, REFERENCES, TRIGGER
  ON public.location_facts, public.location_projects FROM anon, authenticated;
