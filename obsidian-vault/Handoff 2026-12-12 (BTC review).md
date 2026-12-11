# Handoff 2026-12-12 (BTC review)

The BTC signal was reviewed and backtested on 11 Dec 2026, and Lincoln approved three changes. All three are done: the database side is live, and the `/btc` page changes are in PR #32.

## Live since 12 Dec

**The 2.5% band buffer (migration `0019`)**
- A band now changes only once the price is 2.5% past a level.
- Before this, the signal flipped back and forth on small moves: 12 changes in the 37 mornings after 3 Nov, 9 of them around $60K, on moves as small as 0.6%.
- Replayed over the 201 mornings logged since April, it gives 11 changes instead of 25, and no change was undone within a week (there were 11 before).
- The same replay was run in Python and in SQL, and the band sequences matched exactly.

**Trial runs kept out of the log (`0019`)**
- The 43 trial rows (made-up round prices, 19 and 24 Apr, 14 and 16 Jul) are marked `is_test`. Nothing was deleted.
- `preview_btc_signal(price)` gives the same answer as `get_btc_signal(price)` without logging it. Use it to try prices.

**The middle of the ladder redrawn (`0020`, Lincoln's OK on 12 Dec)**

The levels between $55K and $75K were drawn in April around a 200-week average of about $60K. On 10 Dec it was $68,455.

| Before | After | Base | Why |
|---|---|---|---|
| $69,000 "Begin DCA — above 200W MA" | $72,000 "Begin DCA — about 5% above the 200W MA" | 5.5 | $69K sat right on the average. |
| $65,000 "Approach 200W MA — watch zone" | removed | (6.5) | $65K is now below the average, so "approaching from above" no longer fits. |
| $60,000 "200W MA — core accumulate zone" | $68,500, same name | 7.5 | Follows the average. |
| $42,000 "65% drop from $126K ATH …" | "~67% drop from the $126K high / below the ETF launch price" | 9.3 | The label's maths was off: 65% would be about $44K. |

- **Unchanged on purpose:**
  - $54K: Cowen still quotes the realized price at about $54K.
  - $55K and $57K: their labels are still true.
  - $75K and $83K: these are the selling side.
- **Checked after applying:**
  - 13 levels remain, and scores still rise as the price falls (2.0, 3.5, 5.5, 7.5, 8.2 …).
  - Today's signal is unchanged: Strong buy 7.6 at $46.7K, in the $45K band.
  - Trial prices land where expected: $66K in the $57K band, $71K in the $68.5K band, $74K in the $72K band.

**Backups (`0018`)**
- `btc_signal_log_backup_20261212` and `btc_key_levels_backup_20261212`. The key-levels copy is the ladder as it was before the redraw.

## On `/btc` once PR #32 merges

**New on the page**
- The live 200-week average and realized price, both Coin Metrics community data:
  - drawn on the chart
  - slotted into the key levels
- A "Band holds" row: the price range where today's band can't change.
- A warning on any level named after the 200-week average that sits more than 5% from it. After the redraw, none does.

**Realized price**
- Providers work it out differently. Coin Metrics read $51.3K on 10 Dec, while Cowen quoted about $54K on 8 Dec.
- So the page names the source, and the $54K level isn't checked for drift.

## When the levels need moving again

The 200-week average keeps climbing, because each week it drops a close from early 2023 ($22K–$31K) and adds a current one. The $68.5K and $72K levels are fixed prices, so they fall behind. `/btc` shows the warning on the $68.5K level once the average passes $71,925 (5% above it).

It rose about $1K a month from April to December. At today's price it slows to about $450 a month, because the new closes are lower.

Projected on 12 Dec, assuming the price holds flat:

| Price holds at | Average in 3 months | In 6 months | Warning shows |
|---|---|---|---|
| $40K | $69.3K | $70.1K | not within 3 years: the average levels off |
| $47K (today) | $69.8K | $71.0K | mid-August 2027 |
| $60K | $70.6K | $72.7K | early May 2027 |
| $75K | $71.6K | $74.6K | late March 2027 |

When it shows, repeat `0020`:
1. Back up `btc_key_levels`.
2. Move the "200W MA" level to the average, and "Begin DCA" about 5% above it.
3. Get Lincoln's OK, apply it, and record the next migration.

The levels never follow the average automatically. They stay deliberate edits.

The $54K realized-price level isn't checked automatically. Move it if Cowen starts quoting a different realized price.

## Decided: the selling side waits for a bull market

Lincoln buys and holds for now, and will care about selling once a bull market starts. So the sell side of the ladder isn't designed yet; that means the $75K and $83K levels and the "trim" and "take profit" wording.

The page will prompt the revisit. When the price is back above the 200-week average, `/btc` says it's time to design the selling side.

## Worth knowing

- **Flags:** the Cowen run at 8:31am on 12 Dec moved them from −1.8 to −1.6. At today's price, the next reading would be Strong buy (7.6) instead of Buy (7.4). That comes from the flags, not the buffer.
- **MAX BUY is out of reach** while the flags total below −0.8. Today the best possible score is 8.2.
- **The backtest scripts aren't in the repo** (they lived in a session scratchpad). The method is in the changelog entry for 11–12 Dec.
