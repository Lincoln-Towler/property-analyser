import { getBtcData } from '@/lib/btc';
import { BTC_INDICATOR_LABEL, fetchBtcIndicators, indicatorsOnDates, type BtcIndicatorKey } from '@/lib/btc-indicators';
import {
  BTC_BAND_BUFFER,
  BTC_DRIFT_WARN_PCT,
  BTC_MAX_ACTIVE_FLAGS,
  BTC_MODIFIER_CAP,
  bandMoves,
  btcSignalForScore,
  buildLadder,
  capModifiers,
  CATEGORY_LABEL,
  CHANGE_LABEL,
  changeName,
  effectiveScore,
  groupFlags,
  levelDrift,
  levelSignalClass,
  levelZones,
  modifierTone,
  scoreCeiling,
  signalAtEveryPrice,
  signalTextClass,
  signed,
  stanceClass,
  type FlagGroup,
  type LadderMarker,
} from '@/lib/btc-view';
import { fmtAdelaideTime, fmtDate, fmtDayMonth, fmtUsd, sentenceCase } from '@/lib/format';
import { COLORS } from '@/lib/theme';
import { BTC_USEFUL_LINKS, linkHost } from '@/lib/useful-links';
import { BtcHistoryChart } from '@/components/BtcChart';
import { BandPosition, ScoreBuild } from '@/components/BtcWhy';
import { AVG_200W_DASH, LineSwatch, REALIZED_DASH } from '@/components/LineSwatch';
import { SetupNotice } from '@/components/SetupNotice';
import { InfoTip } from '@/components/InfoTip';
import { Card, DataStamp, SectionTitle } from '@/components/ui';

export const revalidate = 3600;

const distance = (pct: number | null) => (pct === null ? '' : `${pct > 0 ? '+' : ''}${pct}%`);
const bufferPct = Math.round(BTC_BAND_BUFFER * 1000) / 10;
// The same line styles and colours as the chart
const INDICATOR_DASH: Record<BtcIndicatorKey, string> = { '200w_avg': AVG_200W_DASH, realized_price: REALIZED_DASH };
const INDICATOR_COLOR: Record<BtcIndicatorKey, string> = { '200w_avg': COLORS.avg, realized_price: COLORS.realized };

function CategorySummary({ group, maxAbs }: { group: FlagGroup; maxAbs: number }) {
  const width = (v: number) => `${(Math.abs(v) / maxAbs) * 50}%`;
  return (
    <div className="rounded-lg bg-tile p-3">
      <div className="flex items-baseline justify-between">
        <p className="text-sm">{CATEGORY_LABEL[group.category] ?? group.category}</p>
        <p className={`text-[22px] font-light leading-none ${modifierTone(group.net)}`}>{signed(group.net)}</p>
      </div>
      {/* Diverging bar: bearish weight grows left of centre, bullish right. */}
      <div className="relative mt-2.5 h-1.5 rounded-full bg-surface" aria-hidden>
        <div className="absolute inset-y-0 right-1/2 rounded-l-full bg-danger" style={{ width: width(group.bearishSum) }} />
        <div className="absolute inset-y-0 left-1/2 rounded-r-full bg-go" style={{ width: width(group.bullishSum) }} />
      </div>
      <p className="mt-2 text-xs text-tertiary">
        {group.bearishCount} bearish ({signed(group.bearishSum)}), {group.bullishCount} bullish ({signed(group.bullishSum)})
      </p>
    </div>
  );
}

export default async function BtcPage() {
  const data = await getBtcData();
  if (!data) return <SetupNotice />;

  const { levels, flags, latest, daily, videos, changes } = data;
  const analysed = videos.filter((v) => v.status === 'analysed').slice(0, 3);
  const groups = groupFlags(flags);
  const inactive = flags.filter((f) => !f.is_active);
  const modifierSum = Math.round(groups.reduce((s, g) => s + g.net, 0) * 10) / 10;
  const cappedSum = capModifiers(modifierSum);
  const activeCount = groups.reduce((s, g) => s + g.flags.length, 0);
  // The last log row may predate today's flag changes (or the cap itself):
  // say what the next run at the same price would score.
  const flagsChanged = latest?.modifier_total != null && latest.modifier_total !== cappedSum;
  const projected = latest?.base_score != null ? effectiveScore(latest.base_score, modifierSum) : null;
  const ceiling = scoreCeiling(levels, modifierSum);
  const maxAbs = Math.max(0.1, ...groups.flatMap((g) => [Math.abs(g.bearishSum), Math.abs(g.bullishSum)]));
  // The price stops mattering only when every band gives the same signal
  const everyPrice = signalAtEveryPrice(levels, modifierSum);
  const readingTime = latest ? fmtAdelaideTime(latest.logged_at) : null;
  // The band that set the score, and the prices that would move it (2.5% buffer)
  const moves = latest ? bandMoves(levels, latest.band_level) : null;

  // Live 200-week average and realized price (Coin Metrics, display only)
  const indicators = daily.length ? await fetchBtcIndicators(daily[0].date) : null;
  const live: Record<BtcIndicatorKey, number | null> | null = indicators
    ? { '200w_avg': indicators.avg200w, realized_price: indicators.realized }
    : null;
  const markers: LadderMarker[] = live
    ? (Object.keys(BTC_INDICATOR_LABEL) as BtcIndicatorKey[]).flatMap((key) => {
        const value = live[key];
        return value == null ? [] : [{ key, label: BTC_INDICATOR_LABEL[key], value }];
      })
    : [];
  const chartAverages = indicators ? indicatorsOnDates(indicators.series, daily.map((d) => d.date)) : null;
  // The cue to design the selling side: the price back above the 200-week average
  const aboveAverage = latest !== null && indicators?.avg200w != null && latest.price_usd > indicators.avg200w;
  const ladder = buildLadder(levels, latest?.price_usd ?? null, latest?.current_band ?? null, markers);

  return (
    <div className="space-y-2.5">
      <h1 className="sr-only">BTC signal</h1>

      {latest && (
        <section className={`rounded-xl p-4 sm:p-5 ${levelSignalClass(latest.signal)}`}>
          <p className="text-[26px] font-semibold leading-tight tracking-tight">{sentenceCase(latest.signal)}</p>
          <p className="mt-1.5 text-[15px] font-medium">
            {latest.score.toFixed(1)} out of 10 at {fmtUsd(latest.price_usd)}
          </p>
          {latest.intensity && <p className="mt-1 text-sm">{latest.intensity}</p>}
          <p className="mt-1 text-xs">Reading from {readingTime}</p>
        </section>
      )}

      {latest && (
        <Card>
          <SectionTitle right={latest.current_band ?? undefined}>Why</SectionTitle>
          <div className="grid gap-x-10 gap-y-7 md:grid-cols-2">
            {moves && (
              <BandPosition
                moves={moves}
                price={latest.price_usd}
                signal={latest.signal}
                support={latest.support_level}
                resistance={latest.resistance_level}
              />
            )}
            <ScoreBuild
              base={latest.base_score}
              modifier={latest.modifier_total}
              modifierNote={modifierSum !== cappedSum && !flagsChanged ? `(net ${signed(modifierSum)}, capped at ±${BTC_MODIFIER_CAP})` : undefined}
              score={latest.score}
              signal={latest.signal}
            />
          </div>
          {((flagsChanged && projected !== null) || everyPrice || aboveAverage) && (
            <div className="mt-4 space-y-2 text-xs text-caution">
              {flagsChanged && projected !== null && (
                <p>
                  Flags have changed since this reading. They now net {signed(modifierSum)}
                  {modifierSum !== cappedSum ? `, capped to ${signed(cappedSum)}` : ''}, so the next run at this price scores{' '}
                  {projected.toFixed(1)} ({sentenceCase(btcSignalForScore(projected))}).
                </p>
              )}
              {everyPrice && ceiling && (
                <p>
                  The best possible score right now is {ceiling.score.toFixed(1)}. With flags counting as {signed(cappedSum)}, the signal
                  reads {sentenceCase(everyPrice)} at every price.
                </p>
              )}
              {aboveAverage && indicators?.avg200w != null && (
                <p>
                  Bitcoin is back above its 200-week average ({fmtUsd(indicators.avg200w)}). These levels were set for buying in a
                  downturn and have no plan for selling yet, so it&apos;s time to design one.
                </p>
              )}
            </div>
          )}
        </Card>
      )}

      <Card>
        <SectionTitle right="Shaded by each band’s score now">Price and key levels</SectionTitle>
        {daily.length > 1 ? (
          <BtcHistoryChart
            points={daily.map((d, i) => ({ date: d.date, price: d.price, ...chartAverages?.[i] }))}
            zones={levelZones(levels, modifierSum)}
            band={moves ? { floor: moves.floor, ceiling: moves.ceiling } : null}
            current={indicators ? { avg200w: indicators.avg200w, realized: indicators.realized } : undefined}
          />
        ) : (
          <p className="text-sm text-tertiary">Not enough readings to chart yet.</p>
        )}
      </Card>

      <Card>
        <SectionTitle right={`Scores include flags at ${signed(cappedSum)}`}>Key levels</SectionTitle>
        <ol className="-mx-2">
          {ladder.map((row) => {
            if (row.kind === 'price') {
              return (
                <li key="price" className="my-0.5 flex items-baseline justify-between gap-3 rounded-lg bg-tile px-2 py-2">
                  <span className="text-sm font-semibold">{fmtUsd(row.price)}</span>
                  <span className="text-xs text-secondary">Price at {readingTime}</span>
                </li>
              );
            }
            if (row.kind === 'marker') {
              // A live indicator, not a band: no score of its own
              return (
                <li
                  key={row.marker.key}
                  className="grid grid-cols-[1fr_auto] items-baseline gap-x-3 gap-y-0.5 px-2 py-1.5 sm:grid-cols-[5rem_minmax(0,1fr)_auto]"
                >
                  <span className="text-sm text-secondary">{fmtUsd(row.marker.value)}</span>
                  <span className="col-span-2 row-start-2 flex min-w-0 items-center gap-1.5 text-[13px] text-secondary sm:col-span-1 sm:col-start-2 sm:row-start-1">
                    <LineSwatch color={INDICATOR_COLOR[row.marker.key]} dash={INDICATOR_DASH[row.marker.key]} />
                    {/* Named, because Coin Metrics' realized price can differ from Cowen's figure */}
                    {row.marker.label}
                    {row.marker.key === 'realized_price' ? ' (Coin Metrics)' : ''} on {fmtDayMonth(indicators?.asOf)}
                  </span>
                  <span className="text-right text-xs text-tertiary sm:col-start-3 sm:row-start-1">{distance(row.distancePct)}</span>
                </li>
              );
            }
            const now = effectiveScore(row.level.base_score, modifierSum);
            const signal = btcSignalForScore(now);
            const drift = levelDrift(row.level, live);
            return (
              <li
                key={`${row.level.level_usd}-${row.level.label}`}
                className="grid grid-cols-[1fr_auto] items-baseline gap-x-3 gap-y-0.5 px-2 py-1.5 sm:grid-cols-[5rem_minmax(0,1fr)_auto]"
              >
                <span className="text-sm font-medium">{fmtUsd(row.level.level_usd)}</span>
                <div className="col-span-2 row-start-2 min-w-0 sm:col-span-1 sm:col-start-2 sm:row-start-1">
                  <p className={`text-[13px] ${row.isCurrentBand ? 'text-primary' : 'text-secondary'}`}>{row.level.label}</p>
                  {drift && Math.abs(drift.pct) > BTC_DRIFT_WARN_PCT && (
                    <p className="text-xs text-caution">
                      The {BTC_INDICATOR_LABEL[drift.key].toLowerCase()} is now {fmtUsd(drift.live)}, {Math.abs(drift.pct)}%{' '}
                      {drift.pct > 0 ? 'above' : 'below'} this level.
                    </p>
                  )}
                  {row.level.notes && (
                    <details className="text-xs text-tertiary">
                      <summary className="hover:text-secondary">
                        <span className="chevron inline-block">›</span> Notes
                      </summary>
                      <p className="mt-1 max-w-xl whitespace-pre-wrap">{row.level.notes}</p>
                    </details>
                  )}
                </div>
                <span className="flex items-baseline justify-end gap-2 sm:col-start-3 sm:row-start-1">
                  <span className="text-xs text-tertiary">{distance(row.distancePct)}</span>
                  <InfoTip
                    label={`${sentenceCase(signal.split(' / ')[0])} ${now.toFixed(1)}`}
                    className={`whitespace-nowrap text-[13px] font-medium ${signalTextClass(signal)}`}
                  >
                    Band score {row.level.base_score.toFixed(1)}, {signed(cappedSum)} from flags, makes {now.toFixed(1)}.
                  </InfoTip>
                </span>
              </li>
            );
          })}
        </ol>
      </Card>

      <Card>
        <SectionTitle
          right={
            <>
              {activeCount} of {BTC_MAX_ACTIVE_FLAGS} active, net {signed(modifierSum)}
              {modifierSum !== cappedSum && <>, counts as {signed(cappedSum)}</>}
            </>
          }
        >
          What&apos;s moving the score
        </SectionTitle>
        <div className="grid gap-2.5 sm:grid-cols-3">
          {groups.map((g) => (
            <CategorySummary key={g.category} group={g} maxAbs={maxAbs} />
          ))}
        </div>

        <div className="-mx-2 mt-3">
          {groups.map((g) => (
            <details key={g.category} className="group rounded-lg">
              <summary className="flex items-center justify-between gap-3 rounded-lg px-2 py-2 transition-colors hover:bg-tile group-open:bg-tile">
                <span className="flex items-baseline gap-2 text-sm">
                  <span className="chevron inline-block text-tertiary">›</span>
                  {CATEGORY_LABEL[g.category] ?? g.category}
                  <span className="text-xs text-tertiary">{g.flags.length} flags</span>
                </span>
                <span className={`text-sm font-medium ${modifierTone(g.net)}`}>{signed(g.net)}</span>
              </summary>
              <ul className="space-y-2 px-2 pb-2 pt-2">
                {g.flags.map((f) => (
                  <li key={f.flag_key} className="grid grid-cols-[2.5rem_1fr] gap-x-2 sm:grid-cols-[2.5rem_1fr_auto]">
                    <span className={`text-sm font-medium ${modifierTone(f.score_modifier)}`}>{signed(f.score_modifier)}</span>
                    <div className="min-w-0">
                      <p className="text-sm">{f.flag_label}</p>
                      {f.current_value && <p className="mt-0.5 text-xs text-tertiary">{f.current_value}</p>}
                    </div>
                    <span className="col-start-2 whitespace-nowrap text-xs text-tertiary sm:col-start-auto">{fmtDate(f.updated_at)}</span>
                  </li>
                ))}
              </ul>
            </details>
          ))}
          {inactive.length > 0 && (
            <details className="rounded-lg text-sm text-secondary">
              <summary className="flex items-baseline gap-2 rounded-lg px-2 py-2 transition-colors hover:bg-tile">
                <span className="chevron inline-block text-tertiary">›</span>
                {inactive.length} retired flag{inactive.length > 1 ? 's' : ''}
              </summary>
              <ul className="space-y-1 px-2 pb-2 pt-1 text-xs">
                {inactive.map((f) => (
                  <li key={f.flag_key}>
                    {f.flag_label}{' '}
                    <span className="text-tertiary">
                      ({signed(f.score_modifier)}, off since {fmtDate(f.updated_at)})
                    </span>
                  </li>
                ))}
              </ul>
            </details>
          )}
        </div>
      </Card>

      {analysed.length > 0 && (
        <Card>
          <SectionTitle right="AI-written summaries, not his words">Latest from Benjamin Cowen</SectionTitle>
          <div className="space-y-5">
            {analysed.map((v) => (
              <article key={v.video_id}>
                <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
                  <h3 className="text-sm font-medium">
                    {v.url ? (
                      <a href={v.url} target="_blank" rel="noopener noreferrer" className="hover:text-accent">
                        {v.title}
                      </a>
                    ) : (
                      v.title
                    )}
                  </h3>
                  <span className="flex items-baseline gap-2 text-xs text-tertiary">
                    {v.stance && <span className={`font-medium ${stanceClass(v.stance)}`}>{sentenceCase(v.stance)}</span>}
                    {fmtDate(v.published_at)}
                  </span>
                </div>
                {v.summary && <p className="mt-1.5 text-[13px] leading-relaxed text-secondary">{v.summary}</p>}
                {v.key_levels && <p className="mt-1.5 text-xs text-tertiary">Levels: {v.key_levels}</p>}
              </article>
            ))}
          </div>
        </Card>
      )}

      {changes.length > 0 && (
        <Card>
          <SectionTitle right="Applied automatically, newest first">Recent flag changes</SectionTitle>
          <ul className="space-y-3">
            {changes.map((c, i) => (
              <li key={`${c.created_at}-${c.flag_key}-${i}`} className="grid grid-cols-[1fr_auto] gap-x-3">
                <div className="min-w-0">
                  <p className="text-sm">
                    <span className="text-tertiary">{CHANGE_LABEL[c.action] ?? c.action}:</span> {changeName(c, flags)}
                    {c.action !== 'retire' && c.score_modifier != null && (
                      <span className={`ml-2 font-medium ${modifierTone(c.score_modifier)}`}>{signed(c.score_modifier)}</span>
                    )}
                  </p>
                  {c.reason && <p className="mt-0.5 text-xs text-tertiary">{c.reason}</p>}
                  {c.status === 'failed' && <p className="mt-0.5 text-xs text-danger">Not applied: {c.apply_note}</p>}
                  {c.status === 'applied' && c.apply_note && <p className="mt-0.5 text-xs text-caution">{c.apply_note}</p>}
                </div>
                <span className="whitespace-nowrap text-xs text-tertiary">{fmtDate(c.created_at)}</span>
              </li>
            ))}
          </ul>
        </Card>
      )}

      {BTC_USEFUL_LINKS.length > 0 && (
        <Card>
          <SectionTitle right="Other sites, in a new tab">Useful links</SectionTitle>
          <ul className="grid gap-2.5 sm:grid-cols-2 md:grid-cols-3">
            {BTC_USEFUL_LINKS.map((link) => (
              <li key={link.href}>
                {/* A tile that reads as a button: its name, where it goes, and an arrow out */}
                <a
                  href={link.href}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="flex items-center justify-between gap-3 rounded-lg bg-tile px-3.5 py-3 transition-colors hover:bg-raised"
                >
                  <span className="min-w-0">
                    <span className="block text-sm font-medium">{link.name}</span>
                    <span className="block truncate text-xs text-secondary">{linkHost(link.href)}</span>
                  </span>
                  <span aria-hidden className="text-lg leading-none text-accent">
                    ↗
                  </span>
                  <span className="sr-only">(opens in a new tab)</span>
                </a>
              </li>
            ))}
          </ul>
        </Card>
      )}

      <p className="px-1 text-xs text-tertiary">
        The price band sets the score, and the flags nudge it by at most ±{BTC_MODIFIER_CAP} in total. A band changes only once the price is{' '}
        {bufferPct}% past a level. Flags update automatically each morning from new Benjamin Cowen videos.
      </p>
      {daily.length > 0 && (
        <p className="px-1 text-xs text-tertiary">
          {indicators
            ? `The 200-week average and realized price are Coin Metrics community data, to ${fmtDayMonth(indicators.asOf)}. `
            : 'The 200-week average and realized price are missing because Coin Metrics didn’t answer; they’ll be back on the next refresh. '}
          When the price climbs back above the 200-week average, this page will say it&apos;s time to plan the selling side.
        </p>
      )}
      <DataStamp fetchedAt={data.fetchedAt} />
    </div>
  );
}
