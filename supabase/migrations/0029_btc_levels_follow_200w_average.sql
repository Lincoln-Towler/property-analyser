-- ALREADY APPLIED to production on 2026-12-27 (Supabase migration 20261227063433,
-- "btc_levels_follow_200w_average"). Kept here as a record — do not re-run.

-- The price levels follow the 200-week average (Lincoln, 27 Dec 2026). The
-- snapshot taken first is migration 0028.
--
-- They used to be dollar figures set by hand, so they went stale as the average
-- rose. By December the level named after it had to be raised by 14%, and that
-- redraw (0020) would have needed doing again within months. Now each level is a
-- whole percentage of the average: the nearest to where it stood, so none starts
-- more than $300 from its old figure. They all move together, so they can't
-- cross each other, and every base score stays as it was.
--
-- 1) btc_200w_average keeps each week's average. The site's daily job works it
--    out from Coin Metrics' closes (web/src/lib/btc-levels.ts) and hands it to
--    set_btc_200w_average(), which saves it and rewrites every level_usd.
-- 2) The band is remembered by its level's id (btc_signal_log.band_id), as its
--    dollar figure now moves. Once a level has crept up, its old figure falls in
--    the band below, and a price inside the 2.5% buffer would have dropped a band
--    for no reason. btc_band_for_price() itself doesn't change.
-- 3) Levels are named for where they sit. "Realized Price (~$54K)" or "70% drop
--    from $126K" stop being true once a level moves. Where each one came from is
--    in its notes, and the old wording is in the snapshot.

-- 1. The average, one row a week
CREATE TABLE public.btc_200w_average (
  week_ending date PRIMARY KEY CHECK (extract(isodow FROM week_ending) = 7),
  average_usd numeric NOT NULL CHECK (average_usd > 0),
  checked_at  timestamptz NOT NULL DEFAULT now()
);
ALTER TABLE public.btc_200w_average ENABLE ROW LEVEL SECURITY;  -- no policy: server-side only, like the other BTC tables
COMMENT ON TABLE public.btc_200w_average IS
  'Bitcoin''s 200-week average: the mean of the last 200 weekly closes (Sundays, UTC), from Coin Metrics. The newest row sets the price levels.';
COMMENT ON COLUMN public.btc_200w_average.checked_at IS
  'When the site''s daily job last worked this week out. The health check reads it.';

-- 2. The levels as percentages of it
ALTER TABLE public.btc_key_levels ADD COLUMN pct_of_200w_avg integer CHECK (pct_of_200w_avg > 0);
COMMENT ON COLUMN public.btc_key_levels.pct_of_200w_avg IS
  'Where the level sits, as a percentage of the 200-week average. Change this to move a level.';
COMMENT ON COLUMN public.btc_key_levels.level_usd IS
  'The level today, to the nearest $100. set_btc_200w_average() rewrites it, so change pct_of_200w_avg instead.';
COMMENT ON COLUMN public.btc_key_levels.tracks IS
  'Unused since 0029, when every level began to follow the average. Kept so the site works while it''s redeployed. Safe to drop.';

-- Matched on the old figure as well, so a ladder that isn't the expected one stops here
DO $$
DECLARE n integer;
BEGIN
  UPDATE public.btc_key_levels k
     SET pct_of_200w_avg = v.pct,
         label = CASE WHEN v.pct > 100 THEN format('%s%% above average', v.pct - 100)
                      WHEN v.pct < 100 THEN format('%s%% below average', 100 - v.pct)
                      ELSE '200-week average' END,
         notes = v.notes,
         tracks = NULL,
         updated_at = now()
    FROM (VALUES
      ( 1, 83000, 121, 'First set at $83,000, the May 2026 high, which October’s rally couldn’t hold.'),
      ( 2, 75000, 109, 'First set at $75,000, inside 2026’s bull-market support band of about $73,000 to $77,000. No new buying here.'),
      ( 3, 72000, 105, 'Where small, staged buying begins. First set at $69,000 in April 2026.'),
      ( 5, 68500, 100, 'The average of Bitcoin’s last 200 weekly closes, from Coin Metrics. The main buying zone starts here.'),
      (15, 57000,  83, 'First set at $57,000, the low of 1 July 2026. That was ten times the low of June 2018.'),
      ( 6, 55000,  80, 'First set at $55,000. Bitcoin has rarely stayed below its 200-week average for long.'),
      (11, 54000,  79, 'First set at $54,000, the realized price at the time, which is roughly what the average coin last sold for. Cowen notes that every earlier cycle low went below it.'),
      ( 7, 50000,  73, 'First set at $50,000, below the realized price and near $48,000, where an average midterm-year fall would have ended.'),
      ( 8, 45000,  66, 'First set at $45,000, from Cowen’s model in which each cycle falls less than the last.'),
      (12, 42000,  61, 'First set at $42,000, a 67% fall from the $126,000 high, and below the price when the ETFs launched.'),
      ( 9, 40000,  58, 'First set at $40,000, close to where Cowen’s models put the cycle low.'),
      (14, 38000,  55, 'First set at $38,000, a 70% fall from the $126,000 high and close to the balance price. It was Cowen’s base case in 2026.'),
      (10, 31750,  46, 'First set at $31,750, the floor in Cowen’s model of smaller falls each cycle.')
    ) AS v(id, was, pct, notes)
   WHERE k.id = v.id AND k.level_usd = v.was;
  GET DIAGNOSTICS n = ROW_COUNT;
  IF n <> 13 OR (SELECT count(*) FROM public.btc_key_levels) <> 13 THEN
    RAISE EXCEPTION 'Expected 13 known levels, matched %', n;
  END IF;
END $$;
ALTER TABLE public.btc_key_levels ALTER COLUMN pct_of_200w_avg SET NOT NULL;

-- Checked once a statement is done instead of row by row, because all the levels
-- move in one statement and one can land where another has just been
ALTER TABLE public.btc_key_levels DROP CONSTRAINT btc_key_levels_level_usd_key;
ALTER TABLE public.btc_key_levels ADD CONSTRAINT btc_key_levels_level_usd_key UNIQUE (level_usd) DEFERRABLE INITIALLY IMMEDIATE;

-- 3. The band remembered by its level
ALTER TABLE public.btc_signal_log ADD COLUMN band_id integer;
COMMENT ON COLUMN public.btc_signal_log.band_id IS
  'btc_key_levels.id of the band that set the score. NULL when the price is below every level, and before 12 Dec 2026.';
COMMENT ON COLUMN public.btc_signal_log.band_level IS
  'What the level of the band that set the score was that day (NULL = below every level). With the 2.5% buffer it can differ from support_level.';
-- The readings made on this ladder, so after the redraw on 12 Dec (0020)
UPDATE public.btc_signal_log l SET band_id = k.id
  FROM public.btc_key_levels k
 WHERE k.level_usd = l.band_level AND l.logged_at > '2026-12-11 22:45:09+00' AND NOT l.is_test;

-- 4. Saves a week's average and moves every level with it. Returns how many moved.
CREATE OR REPLACE FUNCTION public.set_btc_200w_average(new_week date, new_average numeric)
 RETURNS integer
 LANGUAGE plpgsql
 SET search_path TO 'public'
AS $function$
DECLARE
  -- One week swaps 1 close of 200. It would take one near $300,000 to move today's
  -- average this much, so a bigger jump is a fault in the data.
  max_weekly_move CONSTANT numeric := 0.02;
  saved RECORD;
  weeks integer;
  moved integer;
BEGIN
  IF new_week IS NULL OR new_average IS NULL OR new_week > current_date THEN
    RAISE EXCEPTION 'Not a usable 200-week average: % for the week ending %', new_average, new_week;
  END IF;

  SELECT * INTO saved FROM btc_200w_average ORDER BY week_ending DESC LIMIT 1;
  IF FOUND THEN
    IF new_week < saved.week_ending THEN
      RAISE EXCEPTION 'The week ending % is older than the one saved, %', new_week, saved.week_ending;
    END IF;
    weeks := greatest(1, (new_week - saved.week_ending) / 7);
    IF abs(new_average / saved.average_usd - 1) > max_weekly_move * weeks THEN
      RAISE EXCEPTION 'The 200-week average can''t have gone from % to % in % week(s)', saved.average_usd, new_average, weeks;
    END IF;
  END IF;

  INSERT INTO btc_200w_average (week_ending, average_usd) VALUES (new_week, round(new_average, 2))
  ON CONFLICT (week_ending) DO UPDATE SET average_usd = excluded.average_usd, checked_at = now();

  UPDATE btc_key_levels SET level_usd = round(pct_of_200w_avg * new_average / 100, -2), updated_at = now()
   WHERE level_usd <> round(pct_of_200w_avg * new_average / 100, -2);
  GET DIAGNOSTICS moved = ROW_COUNT;
  RETURN moved;
END;
$function$;

-- Same as in 0019 except for the last reading's band, the band's name and band_id
CREATE OR REPLACE FUNCTION public.preview_btc_signal(price_usd numeric)
 RETURNS json
 LANGUAGE plpgsql
 STABLE
 SET search_path TO 'public'
AS $function$
DECLARE
  modifier_cap     CONSTANT NUMERIC := 2.0;   -- max combined effect of all active flags (±)
  lower_lvl        RECORD;
  upper_lvl        RECORD;
  band_lvl         RECORD;
  previous_band    INTEGER;
  band_usd         INTEGER;
  next_pct         INTEGER;
  band_name        TEXT;
  base_score       NUMERIC(3,1);
  raw_modifier     NUMERIC(5,1);
  modifier_total   NUMERIC(3,1);
  final_score      NUMERIC(3,1);
  signal_text      TEXT;
  intensity_text   TEXT;
  summary_line     TEXT;
  pct_to_resist    NUMERIC(5,1);
  pct_to_support   NUMERIC(5,1);
  active_flags     JSON;
BEGIN
  -- Nearest levels either side of the price: support and resistance
  SELECT * INTO lower_lvl FROM btc_key_levels WHERE level_usd <= price_usd ORDER BY level_usd DESC LIMIT 1;
  SELECT * INTO upper_lvl FROM btc_key_levels WHERE level_usd > price_usd ORDER BY level_usd ASC LIMIT 1;

  -- The band that sets the score moves only once the price is 2.5% past a
  -- level. The first reading ever just takes the price's own band. The last
  -- band is found by its level's id and taken at today's figure, because levels
  -- move; a reading from before they did has only the figure.
  SELECT coalesce((SELECT k.level_usd FROM btc_key_levels k WHERE k.id = l.band_id), l.band_level)
    INTO previous_band FROM btc_signal_log l
   WHERE NOT l.is_test ORDER BY l.logged_at DESC, l.id DESC LIMIT 1;
  IF FOUND THEN
    band_usd := btc_band_for_price(price_usd, previous_band);
  ELSE
    band_usd := lower_lvl.level_usd;
  END IF;
  SELECT * INTO band_lvl FROM btc_key_levels WHERE level_usd = band_usd ORDER BY id LIMIT 1;

  -- A band runs from its own level up to the next: '27–34% below the 200-week average'
  SELECT pct_of_200w_avg INTO next_pct FROM btc_key_levels WHERE level_usd > band_usd ORDER BY level_usd ASC LIMIT 1;
  band_name := CASE
    WHEN band_usd IS NULL THEN 'Below every level'
    WHEN next_pct IS NULL THEN format('More than %s%% above the 200-week average', band_lvl.pct_of_200w_avg - 100)
    WHEN band_lvl.pct_of_200w_avg >= 100 THEN format('%s–%s%% above the 200-week average', band_lvl.pct_of_200w_avg - 100, next_pct - 100)
    ELSE format('%s–%s%% below the 200-week average', 100 - next_pct, 100 - band_lvl.pct_of_200w_avg)
  END;

  -- Below every level, the deepest band's score applies
  base_score := COALESCE(band_lvl.base_score, (SELECT max(k.base_score) FROM btc_key_levels k));

  SELECT COALESCE(SUM(score_modifier), 0) INTO raw_modifier FROM btc_context_flags WHERE is_active = true;
  modifier_total := GREATEST(-modifier_cap, LEAST(modifier_cap, raw_modifier));
  final_score := GREATEST(1.0, LEAST(10.0, base_score + modifier_total));

  signal_text := CASE
    WHEN final_score >= 9.0 THEN 'MAX BUY'
    WHEN final_score >= 7.5 THEN 'STRONG BUY'
    WHEN final_score >= 6.0 THEN 'BUY'
    WHEN final_score >= 5.0 THEN 'LIGHT BUY'
    WHEN final_score >= 4.0 THEN 'HOLD'
    WHEN final_score >= 2.5 THEN 'CAUTION / REDUCE'
    ELSE 'SELL / TAKE PROFIT'
  END;

  intensity_text := CASE
    WHEN final_score >= 9.0 THEN 'Aggressive — deploy significant capital, high conviction zone'
    WHEN final_score >= 7.5 THEN 'Moderate — scale in steadily, strong value area'
    WHEN final_score >= 6.0 THEN 'Light — small staged positions, patience still rewarded'
    WHEN final_score >= 5.0 THEN 'Cautious light — only tiny nibbles, wait for better levels'
    WHEN final_score >= 4.0 THEN 'Hold — no new entries, protect capital'
    WHEN final_score >= 2.5 THEN 'Reduce — trim longs on any bounce, risk is elevated'
    ELSE 'Take profit — near or above key resistance, not a buy zone'
  END;

  pct_to_resist := CASE WHEN upper_lvl.level_usd IS NOT NULL
    THEN ROUND(((upper_lvl.level_usd - price_usd) / price_usd) * 100, 1) ELSE NULL END;
  pct_to_support := CASE WHEN lower_lvl.level_usd IS NOT NULL
    THEN ROUND(((price_usd - lower_lvl.level_usd) / price_usd) * 100, 1) ELSE NULL END;

  SELECT json_agg(flag_label ORDER BY score_modifier ASC) INTO active_flags
  FROM btc_context_flags WHERE is_active = true;

  summary_line := format('%s | Score %s/10 | %s', signal_text, final_score, intensity_text);

  RETURN json_build_object(
    'price_usd',       price_usd,
    'signal',          signal_text,
    'intensity',       intensity_text,
    'score',           final_score,
    'score_breakdown', json_build_object(
                         'base_score',         base_score,
                         'modifier_total',     modifier_total,
                         'raw_modifier_total', raw_modifier,
                         'modifier_cap',       modifier_cap,
                         'active_flags',       active_flags
                       ),
    'current_band',    band_name,
    'band_id',         band_lvl.id,
    'band_level',      band_usd,
    'resistance',      json_build_object('level', upper_lvl.level_usd, 'label', upper_lvl.label, 'pct_away', pct_to_resist),
    'support',         json_build_object('level', lower_lvl.level_usd, 'label', lower_lvl.label, 'pct_away', pct_to_support),
    'summary_line',    summary_line
  );
END;
$function$;

-- Same as in 0019, plus band_id
CREATE OR REPLACE FUNCTION public.get_btc_signal(price_usd numeric)
 RETURNS json
 LANGUAGE plpgsql
 SET search_path TO 'public'
AS $function$
DECLARE
  r json;
BEGIN
  r := preview_btc_signal(price_usd);
  INSERT INTO btc_signal_log (
    price_usd, signal, intensity, score, base_score, modifier_total, current_band, band_id, band_level,
    resistance_level, support_level, pct_to_resistance, pct_to_support, summary_line
  ) VALUES (
    price_usd, r->>'signal', r->>'intensity', (r->>'score')::numeric,
    (r->'score_breakdown'->>'base_score')::numeric, (r->'score_breakdown'->>'modifier_total')::numeric,
    r->>'current_band', (r->>'band_id')::integer, (r->>'band_level')::integer,
    (r->'resistance'->>'level')::integer, (r->'support'->>'level')::integer,
    (r->'resistance'->>'pct_away')::numeric, (r->'support'->>'pct_away')::numeric, r->>'summary_line'
  );
  RETURN r;
END;
$function$;

-- Server-side only, like the others (CREATE OR REPLACE keeps the permissions of the two above)
REVOKE EXECUTE ON FUNCTION public.set_btc_200w_average(date, numeric) FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION public.set_btc_200w_average(date, numeric) TO service_role;

-- 5. Start from the average for the week to 20 Dec 2026
SELECT public.set_btc_200w_average('2026-12-20', 68694.64);

-- Undo the lot if anything isn't as planned
DO $$
DECLARE
  last RECORD;
  r json;
  furthest integer;
BEGIN
  SELECT max(abs(k.level_usd - b.level_usd)) INTO furthest
    FROM public.btc_key_levels k JOIN public.btc_key_levels_backup_20261227 b USING (id);
  IF furthest > 300 THEN RAISE EXCEPTION 'A level moved by $%', furthest; END IF;

  -- A lower price must never score lower: base scores rise as the levels fall
  IF EXISTS (
    SELECT 1 FROM (
      SELECT base_score, lag(base_score) OVER (ORDER BY level_usd DESC) AS above FROM public.btc_key_levels
    ) x WHERE above IS NOT NULL AND base_score <= above
  ) THEN
    RAISE EXCEPTION 'Base scores are out of order';
  END IF;

  -- The latest reading keeps its band
  SELECT * INTO last FROM public.btc_signal_log WHERE NOT is_test ORDER BY logged_at DESC, id DESC LIMIT 1;
  r := public.preview_btc_signal(last.price_usd);
  IF last.band_id IS NULL OR (r->>'band_id')::integer IS DISTINCT FROM last.band_id
     OR (r->'score_breakdown'->>'base_score')::numeric <> last.base_score THEN
    RAISE EXCEPTION 'The latest reading would change band: % to %', last.band_id, r->>'band_id';
  END IF;
END $$;
