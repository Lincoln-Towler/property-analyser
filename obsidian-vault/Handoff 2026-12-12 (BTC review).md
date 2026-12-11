# Handoff 2026-12-12 (BTC review)

The BTC signal was reviewed and backtested on 11 Dec 2026, and Lincoln approved three changes. Two are live in the database. The third is waiting on him.

## Live since 12 Dec

**The 2.5% band buffer (migration `0019`)**
- A band now changes only once the price is 2.5% past a level.
- Before this, the signal flipped back and forth on small moves: 12 changes in the 37 mornings after 3 Nov, 9 of them around $60K, on moves as small as 0.6%.
- Replayed over the 201 mornings logged since April, it gives 11 changes instead of 25, and no change was undone within a week (there were 11 before).
- The same replay was run in Python and in SQL, and the band sequences matched exactly.

**Trial runs kept out of the log (`0019`)**
- The 43 trial rows (made-up round prices, 19 and 24 Apr, 14 and 16 Jul) are marked `is_test`. Nothing was deleted.
- `preview_btc_signal(price)` gives the same answer as `get_btc_signal(price)` without logging it. Use it to try prices.

**Backups (`0018`)**
- `btc_signal_log_backup_20261212` and `btc_key_levels_backup_20261212`.

## On `/btc` once the PR merges

**New on the page**
- The live 200-week average and realized price, both Coin Metrics community data:
  - drawn on the chart
  - slotted into the key levels
- A "Band holds" row: the price range where today's band can't change.
- A warning on any level named after the 200-week average that sits more than 5% from it. Today that's the $60K level: the average is $68,455, 14% higher.

**Realized price**
- Providers work it out differently. Coin Metrics read $51.3K on 10 Dec, while Cowen quoted about $54K on 8 Dec.
- So the page names the source, and the $54K level isn't checked for drift.

## Decided: the selling side waits for a bull market

Lincoln buys and holds for now, and will care about selling once a bull market starts. So the sell side of the ladder isn't designed yet; that means the $75K and $83K levels and the "trim" and "take profit" wording.

The page will prompt the revisit. When the price is back above the 200-week average, `/btc` says it's time to design the selling side.

## Waiting on Lincoln: redraw the middle of the ladder

The levels between $55K and $75K were drawn in April around a 200-week average of about $60K. It's now $68,455 and rising about $1K a month.

Proposed changes:

| Now | Proposed | Base | Why |
|---|---|---|---|
| $69,000 "Begin DCA — above 200W MA" | $72,000 "Begin DCA — about 5% above the 200W MA" | 5.5 | $69K now sits right on the average. |
| $65,000 "Approach 200W MA — watch zone" | removed | (6.5) | $65K is now below the average, so "approaching from above" no longer fits. |
| $60,000 "200W MA — core accumulate zone" | $68,500, same name | 7.5 | Follows the average. |
| $42,000 "65% drop from $126K ATH …" | "~67% drop from the $126K high / below the ETF launch price" | 9.3 | The label's maths was off: 65% would be about $44K. |

**Unchanged on purpose**
- **$54K (realized price):** Cowen still quotes about $54K.
- **$55K and $57K:** both labels are still true.
- **$75K and $83K:** these are the selling side.

**Effect**
- Scores still rise as the price falls: 2.0, 3.5, 5.5, 7.5, 8.2, 8.5, 8.6 and so on.
- Today's signal doesn't change, because $46.7K sits in the $45K band either way.
- The average keeps rising, so this needs redoing in a few months. The page's drift warning will say when.

SQL to apply as migration `0020` once he agrees (the `0018` backup covers it):

```sql
UPDATE public.btc_key_levels
   SET level_usd = 68500, label = '200W MA — core accumulate zone',
       notes = '200-week average $68,455 on 10 Dec 2026 (Coin Metrics), up from ~$60K when this level was set in April. Moved with it.',
       updated_at = now()
 WHERE level_usd = 60000;
UPDATE public.btc_key_levels
   SET level_usd = 72000, label = 'Begin DCA — about 5% above the 200W MA',
       notes = 'Small, staged positions. Moved from $69K, which sat ~15% above a $60K average in April and is now right on it.',
       updated_at = now()
 WHERE level_usd = 69000;
DELETE FROM public.btc_key_levels WHERE level_usd = 65000;  -- "Approach 200W MA": $65K is now below the average
UPDATE public.btc_key_levels
   SET label = '~67% drop from the $126K high / below the ETF launch price', updated_at = now()
 WHERE level_usd = 42000;
```

## Worth knowing

- **Flags:** the Cowen run at 8:31am on 12 Dec moved them from −1.8 to −1.6. At today's price, the next reading would be Strong buy (7.6) instead of Buy (7.4). That comes from the flags, not the buffer.
- **MAX BUY is out of reach** while the flags total below −0.8. Today the best possible score is 8.2.
- **The backtest scripts aren't in the repo** (they lived in a session scratchpad). The method is in the changelog entry for 11–12 Dec.
