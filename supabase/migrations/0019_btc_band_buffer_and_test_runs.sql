-- ALREADY APPLIED to production on 2026-12-12 (Supabase migration 20261211220735,
-- "btc_band_buffer_and_test_runs"). Kept here as a record — do not re-run.

-- Fixes from the 11 Dec 2026 review of the BTC signal (backtest notes in the
-- Changelog). The snapshot taken first is migration 0018.
--
-- 1) A 2.5% buffer at every price level. The band that sets the score used to
--    change the moment the price crossed a level, so the signal flip-flopped:
--    12 changes in the 37 mornings after 3 Nov, 9 of them around $60K on
--    moves as small as 0.6%. Now the band changes only once the price is 2.5%
--    past a level. Replayed over the 201 mornings logged so far: 11 signal
--    changes instead of 25, and none undone within a week (was 11).
--    Support and resistance still report the nearest levels to the price.
-- 2) Trial runs stay out of the log. The 43 rows with made-up round prices
--    (19 and 24 Apr, 14 and 16 Jul) are marked is_test rather than deleted.
--    preview_btc_signal() answers "what would a reading at this price say?"
--    without writing anything. get_btc_signal() keeps its signature, so the
--    n8n workflow needs no change.
-- 3) btc_key_levels.tracks: which levels are named after a moving indicator,
--    so the BTC page can warn when one has drifted from the live value.
--
-- The buffer is also in web/src/lib/btc-view.ts (BTC_BAND_BUFFER). Keep the two in step.

ALTER TABLE public.btc_signal_log
  ADD COLUMN is_test boolean NOT NULL DEFAULT false,
  ADD COLUMN band_level integer;
COMMENT ON COLUMN public.btc_signal_log.is_test IS
  'A trial call with a made-up price, not a reading. The BTC page and the band buffer ignore these rows.';
COMMENT ON COLUMN public.btc_signal_log.band_level IS
  'Level of the band that set the score (NULL = below every level). With the 2.5% buffer it can differ from support_level.';

ALTER TABLE public.btc_key_levels
  ADD COLUMN tracks text CHECK (tracks IN ('200w_avg', 'realized_price'));
COMMENT ON COLUMN public.btc_key_levels.tracks IS
  'Set when the level is named after a moving indicator. The BTC page warns when it is more than 5% from the live value.';

-- Before the buffer, the band was always the nearest level at or below the price.
UPDATE public.btc_signal_log SET band_level = support_level;

-- Mark the trial runs: every price that is a whole thousand. Checked to be
-- exactly the 43 rows listed above; anything else stops the migration.
DO $$
DECLARE n integer;
BEGIN
  UPDATE public.btc_signal_log SET is_test = true
   WHERE price_usd % 1000 = 0 AND logged_at < '2026-12-12';
  GET DIAGNOSTICS n = ROW_COUNT;
  IF n <> 43 THEN RAISE EXCEPTION 'Expected 43 trial rows, found %', n; END IF;
END $$;

UPDATE public.btc_key_levels SET tracks = '200w_avg' WHERE level_usd = 60000;        -- "200W MA — core accumulate zone"
UPDATE public.btc_key_levels SET tracks = 'realized_price' WHERE level_usd = 54000;  -- "Realized Price (~$54K)"

-- The band that sets the score, with the buffer. previous_band is the band the
-- last reading used (NULL = below every level). Returns the new band's level,
-- or NULL when the price is below every level.
CREATE OR REPLACE FUNCTION public.btc_band_for_price(price_usd numeric, previous_band integer)
 RETURNS integer
 LANGUAGE plpgsql
 STABLE
 SET search_path TO 'public'
AS $function$
DECLARE
  band_buffer CONSTANT numeric := 0.025;  -- the price must be 2.5% past a level to change band
  held integer;
  up   integer;
  dn   integer;
BEGIN
  -- The previous band on today's ladder (a level that has since moved maps to the band it now sits in)
  SELECT max(level_usd) INTO held FROM btc_key_levels WHERE level_usd <= previous_band;
  -- The highest level the price is at least 2.5% above, and the highest it is less than 2.5% below
  SELECT max(level_usd) INTO up FROM btc_key_levels WHERE level_usd * (1 + band_buffer) <= price_usd;
  SELECT max(level_usd) INTO dn FROM btc_key_levels WHERE level_usd * (1 - band_buffer) <= price_usd;
  IF coalesce(up, -1) > coalesce(held, -1) THEN RETURN up; END IF;  -- clearly above the next level: move up
  IF coalesce(dn, -1) < coalesce(held, -1) THEN RETURN dn; END IF;  -- clearly below the band's level: move down
  RETURN held;                                                       -- within 2.5%: stay put
END;
$function$;

-- What a reading at this price would say, without logging it. Same answer as
-- get_btc_signal(), which calls this and then logs the result. Use this one to
-- try prices out.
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
  -- level. The first reading ever just takes the price's own band.
  SELECT l.band_level INTO previous_band FROM btc_signal_log l
   WHERE NOT l.is_test ORDER BY l.logged_at DESC, l.id DESC LIMIT 1;
  IF FOUND THEN
    band_usd := btc_band_for_price(price_usd, previous_band);
  ELSE
    band_usd := lower_lvl.level_usd;
  END IF;
  SELECT * INTO band_lvl FROM btc_key_levels WHERE level_usd = band_usd ORDER BY id LIMIT 1;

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
    'current_band',    COALESCE(band_lvl.label, 'Below all defined levels'),
    'band_level',      band_usd,
    'resistance',      json_build_object('level', upper_lvl.level_usd, 'label', upper_lvl.label, 'pct_away', pct_to_resist),
    'support',         json_build_object('level', lower_lvl.level_usd, 'label', lower_lvl.label, 'pct_away', pct_to_support),
    'summary_line',    summary_line
  );
END;
$function$;

-- The daily reading the n8n workflow asks for: the preview, logged.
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
    price_usd, signal, intensity, score, base_score, modifier_total, current_band, band_level,
    resistance_level, support_level, pct_to_resistance, pct_to_support, summary_line
  ) VALUES (
    price_usd, r->>'signal', r->>'intensity', (r->>'score')::numeric,
    (r->'score_breakdown'->>'base_score')::numeric, (r->'score_breakdown'->>'modifier_total')::numeric,
    r->>'current_band', (r->>'band_level')::integer,
    (r->'resistance'->>'level')::integer, (r->'support'->>'level')::integer,
    (r->'resistance'->>'pct_away')::numeric, (r->'support'->>'pct_away')::numeric, r->>'summary_line'
  );
  RETURN r;
END;
$function$;

-- Server-side only, like get_btc_signal since 0015
REVOKE EXECUTE ON FUNCTION public.btc_band_for_price(numeric, integer) FROM PUBLIC, anon, authenticated;
REVOKE EXECUTE ON FUNCTION public.preview_btc_signal(numeric) FROM PUBLIC, anon, authenticated;
REVOKE EXECUTE ON FUNCTION public.get_btc_signal(numeric) FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION public.btc_band_for_price(numeric, integer) TO service_role;
GRANT EXECUTE ON FUNCTION public.preview_btc_signal(numeric) TO service_role;
GRANT EXECUTE ON FUNCTION public.get_btc_signal(numeric) TO service_role;
