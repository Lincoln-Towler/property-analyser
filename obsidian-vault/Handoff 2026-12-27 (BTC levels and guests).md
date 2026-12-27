# Handoff 2026-12-27 (BTC levels and guests)

> **Status, 27 Dec 2026:** the database changes are live. The site follows when this pull request is merged, and the workflow when Lincoln imports it into n8n.

Lincoln asked for the BTC score to be reviewed, then chose both changes it suggested: "Build both" (27 Dec). They also asked for the Cowen workflow's time to be moved.

## What changes

1. **Every price level follows the 200-week average,** as a set percentage of it. Nothing is left to edit by hand.
2. **Only Cowen's own views count,** not his guests'. A flag that does nothing can't take one of the 20 places any more either.
3. **The Cowen workflow runs at 5:30am,** not 8:30, so the 6:00 brief has that morning's changes.

The morning brief itself needs no change. It prints the band's name as the database gives it, which is now "27–34% below the 200-week average".

## Going live, in this order

1. **Database: done** on 27 Dec at 5:05pm, after Lincoln's OK. `0028` (backup), `0029` (levels) and `0030` (flags) went on as written, and the live functions match the files exactly. It went first because the new pages read the new columns.
2. **Site:** merge the pull request. Until then the old page shows the wrong range for the band, and nothing moves the levels.
3. **n8n:** Lincoln imports `n8n/workflows/Cowen Videos - BTC Flag Suggestions.json` over the old workflow. Until then guests still count, and it still runs at 8:30am.

**Then check:**
- **The first weekly move.** The week to Sunday 27 Dec should arrive on Tuesday 29 Dec at about 7:30am Adelaide time. The date in the "Price levels" panel on `/btc` shows it.
- **The first video with a guest.** In n8n, open that morning's run and look at `who_speaks` in *Ask Claude*'s answer. The new instructions haven't been tried on a real one.

## The levels

The average was $68,694.64 for the week to 20 Dec. Each percentage is the nearest whole one to where the level stood, and the base scores are unchanged.

| Was | Now | On 20 Dec | Base score |
|---|---|---|---|
| $83,000 | 121% | $83,100 | 2.0 |
| $75,000 | 109% | $74,900 | 3.5 |
| $72,000 | 105% | $72,100 | 5.5 |
| $68,500 | 100% | $68,700 | 7.5 |
| $57,000 | 83% | $57,000 | 8.2 |
| $55,000 | 80% | $55,000 | 8.5 |
| $54,000 | 79% | $54,300 | 8.6 |
| $50,000 | 73% | $50,100 | 8.8 |
| $45,000 | 66% | $45,300 | 9.2 |
| $42,000 | 61% | $41,900 | 9.3 |
| $40,000 | 58% | $39,800 | 9.5 |
| $38,000 | 55% | $37,800 | 9.7 |
| $31,750 | 46% | $31,600 | 9.8 |

- **Why all of them.** The 12 Dec note's catch was that averages cross each other, and that a moving level would run into the fixed ones. With one average behind every level, neither can happen.
- **Why the band is remembered by its level's id.** Once a level has crept up, its old dollar figure falls in the band below, so a price inside the 2.5% buffer would have dropped a band for no reason.
- **Where the average goes next,** if the price holds: at $40K, $69.5K in 3 months and $70.3K in 6. At $50K, $70.2K and $71.6K. At $75K, $71.8K and $74.8K.

## The flag reset (`0030`)

All ten go through `btc_flag_suggestions`, so the log says why.

- **Off:**
  - `qe_debasement_catalyst_2027` (+0.2), `treasury_yields_25yr_high_headwind` (−0.1) and `eighteen_year_cycle_late_recession_risk` (−0.2) were guests' views.
  - `ipo_liquidity_drain_anthropic` (−0.1): Cowen's own video had dropped it, and an interview switched it back on.
  - `summer_2027_high_aug_sep_low` (0) had no size.
- **Back on:** `stablecoin_mcap_below_lows` (−0.2), and `silver_analog_lower_lows`, `whale_activity_low`, `early_month_low_weakness_persists` and `jun_oct_2026_timeline` (−0.1 each). Each had been pushed out to make room for a guest's flag, or for the one with no size, and comes back with the note from the last video of his to mention it.
- A couple are near the end of their window. Cowen's next video can retire them.

**What it does to the score:** the total goes from −1.7 to −2.1, which counts as −2.0. At $49,224 that's 7.2, Buy, instead of 7.5, Strong buy. Only switching off the four guests' flags, and putting nothing back, would give −1.5 and 7.7.

## How it was tested

- **What the brief would have said.** Every flag change since 3 Nov was replayed, and the replay matched all 20 logged readings since 12 Dec. With both changes the signal reads Buy, 7.2 to 7.4, on all 20. As it ran, it changed five times between Buy and Strong buy.
- **The levels alone.** All 20 readings since 12 Dec score the same. Since April, with the flags held at −2: 6 signal changes against 8 for today's fixed levels, and a different word on 68 of 234 readings, all from June to August. On most of those the fixed levels said Buy and the moving ones Light buy, because the average was lower then.
- **The timing.** 66 videos since 3 Nov took 41 hours on average from being published to reaching the brief. With a 5:30 run it would have been 22.
- **The database.** All three migrations were run on copies of the tables, in one statement that undoes itself.
  - With the levels standing still, 2,954 old and new answers were compared and none differed.
  - It refused a missing average, a week still to come, a day that isn't a Sunday, an older week, and a move of 2.5% in a week. Nothing changed afterwards.
  - The undo steps below brought back all 13 levels, and the old answers with them.
- **The site.** 382 tests, and the pages were looked at in Chrome's engine at phone and computer width, and in Safari on an iPhone simulator, against a stand-in database.

## To undo it

1. **Levels and names,** in the database. The first line stops the daily job moving them again.
   ```sql
   DROP FUNCTION public.set_btc_200w_average(date, numeric);
   UPDATE public.btc_key_levels k
      SET level_usd = b.level_usd, label = b.label, notes = b.notes, tracks = b.tracks, updated_at = now()
     FROM public.btc_key_levels_backup_20261227 b
    WHERE b.id = k.id;
   ```
   Then run the `preview_btc_signal` and `get_btc_signal` parts of `0019` again. The new columns and table can stay: nothing old reads them.
2. **Flags:** through the log, `0030` the other way round. Switch the five off first, so nothing gets pushed out.
3. **Site:** revert the pull request.
4. **n8n:** import the workflow file as it was before this pull request.

## Still open

- **The selling side** still waits for a bull market. The two top levels now move with the average, but what they mean hasn't been designed.
- **Strong buy is a long way down while the flags are at their limit.** At −2.0 the price has to fall below about $40,900, into the band from 58% to 61% of the average. MAX BUY stays out of reach while the flags total below −0.8.
