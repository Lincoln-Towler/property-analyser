-- ALREADY APPLIED to production on 2026-12-27 (Supabase migration 20261227063459,
-- "btc_flags_cowen_only"). Kept here as a record — do not re-run.

-- Only Cowen's own views count in the BTC score (Lincoln, 27 Dec 2026). From now on
-- the Cowen workflow ignores guests (n8n/README.md). This puts the flags where his
-- own videos alone would have left them, found by replaying every change since
-- 3 Nov without the 15 that came from guests' videos. The snapshot taken first is
-- migration 0028.
--
-- Off: three flags guests added, and the IPO one, which Cowen had dropped himself
--   and the Saylor interview switched back on.
-- Off: a flag of size 0. A fault, now fixed, gave it a place on 27 Dec, and that
--   pushed out the stablecoin flag.
-- Back on: the stablecoin flag, and four more of Cowen's that guests' videos
--   retired to make room for their own. Each gets back the note from the last of
--   his own videos to mention it.
--
-- 20 flags are active before and after. They go from -1.7 to -2.1, which counts as -2.

DO $$
DECLARE
  n integer;
  total numeric;
BEGIN
  SELECT count(*), sum(score_modifier) INTO n, total FROM public.btc_context_flags WHERE is_active;
  IF n <> 20 OR total <> -1.7 THEN
    RAISE EXCEPTION 'The flags have changed since this was worked out: % active, adding up to %', n, total;
  END IF;

  INSERT INTO public.btc_flag_suggestions (action, flag_key, is_active, reason) VALUES
    ('retire', 'qe_debasement_catalyst_2027', false, 'A guest’s view (Cem Karsan). Only Cowen’s own count now.'),
    ('retire', 'treasury_yields_25yr_high_headwind', false, 'A guest’s view (Mike McGlone). Only Cowen’s own count now.'),
    ('retire', 'eighteen_year_cycle_late_recession_risk', false, 'A guest’s view (Jason Pizzino). Only Cowen’s own count now.'),
    ('retire', 'ipo_liquidity_drain_anthropic', false, 'Cowen had dropped this himself. The Michael Saylor interview switched it back on, and only Cowen’s own views count now.'),
    ('retire', 'summer_2027_high_aug_sep_low', false, 'It had no size, so all it did was take a place from the stablecoin flag.');

  -- The numbers are the log rows holding his last note on each
  INSERT INTO public.btc_flag_suggestions (action, flag_key, is_active, current_value, reason)
  SELECT 'update', s.flag_key, true, s.current_value, v.reason
    FROM (VALUES
      (169, 'Back on. A flag of size 0 pushed it out on 27 December.'),
      (188, 'Back on. It was retired on 12 December to make room for a guest’s flag.'),
      (208, 'Back on. It was retired on 15 December to make room for a guest’s flag.'),
      (212, 'Back on. It was retired on 21 December to make room for a flag from a guest’s interview.'),
      (232, 'Back on. It was retired on 19 December to make room for a guest’s flag.')
    ) AS v(id, reason)
    JOIN public.btc_flag_suggestions s ON s.id = v.id
   ORDER BY v.id;

  -- Undo the lot if the result isn't exactly what was planned
  IF EXISTS (SELECT 1 FROM public.btc_flag_suggestions WHERE created_at = now() AND (status <> 'applied' OR apply_note IS NOT NULL)) THEN
    RAISE EXCEPTION 'A flag change failed, or pushed another flag out';
  END IF;
  SELECT count(*), sum(score_modifier) INTO n, total FROM public.btc_context_flags WHERE is_active;
  IF n <> 20 OR total <> -2.1 THEN
    RAISE EXCEPTION 'Expected 20 active flags adding up to -2.1, got % and %', n, total;
  END IF;
END $$;
