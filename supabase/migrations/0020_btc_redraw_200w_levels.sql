-- ALREADY APPLIED to production on 2026-12-12 (Supabase migration 20261211224508,
-- "btc_redraw_200w_levels"). Kept here as a record — do not re-run.

-- Redraw of the levels drawn around the 200-week average, approved by Lincoln
-- on 12 Dec 2026. They were set in April around an average of ~$60K; on
-- 10 Dec it was $68,455 (Coin Metrics). The ladder before this is in
-- btc_key_levels_backup_20261212 (migration 0018).
--
--   $60K "200W MA — core accumulate zone" (7.5)   → $68,500, same name
--   $69K "Begin DCA — above 200W MA" (5.5)        → $72,000, ~5% above the average
--   $65K "Approach 200W MA — watch zone" (6.5)    → removed: $65K is now below the average
--   $42K label: the maths was off (65% below $126K is ~$44K; $42K is ~67%)
--
-- Unchanged on purpose: $54K (Cowen still quotes the realized price at ~$54K),
-- $55K and $57K (labels still true), and $75K/$83K (the selling side, to be
-- redesigned once the price is back above the 200-week average).
--
-- The average keeps rising, so these will need moving again. /btc warns once
-- the $68.5K level is more than 5% below it: around March–August 2027 if the
-- price holds between $75K and $47K (projected 12 Dec 2026).

DO $$
DECLARE n integer;
BEGIN
  UPDATE public.btc_key_levels
     SET level_usd = 68500,
         notes = '200-week average $68,455 on 10 Dec 2026 (Coin Metrics), up from ~$60K when this level was set in April. Moved with it on 12 Dec 2026.',
         updated_at = now()
   WHERE level_usd = 60000 AND label = '200W MA — core accumulate zone';
  GET DIAGNOSTICS n = ROW_COUNT;
  IF n <> 1 THEN RAISE EXCEPTION '$60K level: expected 1 row, got %', n; END IF;

  UPDATE public.btc_key_levels
     SET level_usd = 72000,
         label = 'Begin DCA — about 5% above the 200W MA',
         notes = 'Small, staged positions. Moved from $69K on 12 Dec 2026: $69K sat ~15% above a $60K average in April and is now right on it.',
         updated_at = now()
   WHERE level_usd = 69000;
  GET DIAGNOSTICS n = ROW_COUNT;
  IF n <> 1 THEN RAISE EXCEPTION '$69K level: expected 1 row, got %', n; END IF;

  DELETE FROM public.btc_key_levels WHERE level_usd = 65000;
  GET DIAGNOSTICS n = ROW_COUNT;
  IF n <> 1 THEN RAISE EXCEPTION '$65K level: expected 1 row, got %', n; END IF;

  UPDATE public.btc_key_levels
     SET label = '~67% drop from the $126K high / below the ETF launch price',
         updated_at = now()
   WHERE level_usd = 42000;
  GET DIAGNOSTICS n = ROW_COUNT;
  IF n <> 1 THEN RAISE EXCEPTION '$42K level: expected 1 row, got %', n; END IF;

  -- A lower price must never score lower: base scores rise as the levels fall
  IF EXISTS (
    SELECT 1 FROM (
      SELECT base_score, lag(base_score) OVER (ORDER BY level_usd DESC) AS above
      FROM public.btc_key_levels
    ) x WHERE above IS NOT NULL AND base_score <= above
  ) THEN
    RAISE EXCEPTION 'Base scores are out of order after the redraw';
  END IF;
END $$;
