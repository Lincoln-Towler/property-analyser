// The "Late-cycle signs" section on /cycle: the leading indicators Anderson and
// Patel watch near a land-cycle peak, each from its publisher's own figures
// (lib/cycle-signs.ts; the research is in obsidian-vault/"Research 2026-12-23
// (Cycle leading indicators).md"). Display only: none of it reaches the score.
// Facts, not forecasts: each sign says what its data shows, with a date and a
// source, and a missing source says so instead of drawing anything.
// Server component; the charts inside are client components.

import type { ReactNode } from 'react';
import { InfoTip } from './InfoTip';
import { LastCycleTops, ThisCycleTops, TopsKey } from './OrderOfTops';
import { SignChart, type ChartMark } from './SignChart';
import { Card } from './ui';
import { COLORS } from '@/lib/theme';
import {
  LAST_CYCLE_TOPS,
  PAST_PEAKS,
  SERIES_IDS,
  SOURCE_PAGES,
  highSince,
  logScale,
  monthlyWithExtremes,
  thisCycleTops,
  type CycleSigns,
} from '@/lib/cycle-signs';
import type { DatedValue } from '@/lib/location-facts';

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const monthName = (iso: string) => MONTHS[Number(iso.slice(5, 7)) - 1];
const month = (iso: string) => `${monthName(iso)} ${iso.slice(0, 4)}`;
const quarter = (iso: string) => `${monthName(iso)} qtr ${iso.slice(0, 4)}`;
const day = (iso: string) => `${Number(iso.slice(8, 10))} ${month(iso)}`;
const whole = (v: number) => Math.round(v).toLocaleString('en-AU');
const usd = (v: number) => (v >= 100 ? `$${whole(v)}` : `$${v.toFixed(2)}`);
const cents = (v: number) => `$${v.toFixed(2)}`;

/** "25.4% below the Nov 2017 record", or "at its Nov 2017 record" within 2%. */
function below(high: DatedValue, latest: DatedValue, when: (iso: string) => string, word: 'record' | 'high'): string {
  const pct = (1 - latest.value / high.value) * 100;
  return pct < 2 ? `at its ${when(high.date)} ${word}` : `${pct.toFixed(1)}% below the ${when(high.date)} ${word}`;
}

/** The highest point between two dates, for marking a past peak. */
function peakBetween(points: DatedValue[], from: string, to: string): DatedValue | null {
  let best: DatedValue | null = null;
  for (const p of points) if (p.date >= from && p.date <= to && (!best || p.value > best.value)) best = p;
  return best;
}

function Source({ href, children, detail }: { href: string; children: ReactNode; detail?: ReactNode }) {
  return (
    <p className="text-xs leading-relaxed text-tertiary">
      Source:{' '}
      <a href={href} target="_blank" rel="noreferrer" className="text-secondary hover:text-accent">
        {children} <span className="text-accent">↗</span>
        <span className="sr-only">(opens in a new tab)</span>
      </a>
      {detail}
    </p>
  );
}

function Stat({ value, when, note, small = false }: { value: string; when: string; note?: string; small?: boolean }) {
  return (
    <p className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5">
      <span className={`${small ? 'text-xl' : 'text-[28px]'} font-semibold leading-tight tracking-tight tabular-nums`}>{value}</span>
      <span className="text-[13px] text-secondary">{when}</span>
      {note && <span className="text-[13px] text-tertiary">{note}</span>}
    </p>
  );
}

function LastTime({ children }: { children: ReactNode }) {
  return (
    <InfoTip label="What happened last time" className="text-xs text-secondary">
      {children}
    </InfoTip>
  );
}

function LineKey({ items }: { items: Array<[string, string]> }) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-secondary">
      {items.map(([colour, name]) => (
        <li key={name} className="flex items-center gap-1.5">
          <span className="inline-block h-0.5 w-4 rounded-full" style={{ background: colour }} aria-hidden />
          {name}
        </li>
      ))}
    </ul>
  );
}

/** One sign: its name, what it means, the latest reading, the long-run chart
 *  and the source. A source that couldn't be read gets a line saying so. */
function Sign({
  title,
  sub,
  meaning,
  lastTime,
  missing,
  source,
  children,
}: {
  title: string;
  sub: string;
  meaning: ReactNode;
  lastTime: ReactNode;
  /** Set when the source couldn't be read: shown instead of the reading and chart. */
  missing: string | null;
  source: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h4 className="text-sm font-semibold">
          {title} <span className="font-normal text-tertiary">· {sub}</span>
        </h4>
        <LastTime>{lastTime}</LastTime>
      </div>
      <p className="max-w-3xl text-[13px] leading-relaxed text-secondary">{meaning}</p>
      {missing ? <p className="text-sm text-tertiary">{missing}</p> : children}
      {source}
    </div>
  );
}

function Group({ title, right, children }: { title: string; right?: string; children: ReactNode }) {
  return (
    <Card>
      <div className="mb-4 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-0.5">
        <h3 className="text-[15px] font-semibold">{title}</h3>
        {right && <span className="text-xs text-tertiary">{right}</span>}
      </div>
      <div className="space-y-10">{children}</div>
    </Card>
  );
}

const unavailable = (publisher: string, what: string) => `${publisher} unavailable: ${what} couldn’t be read today, so nothing is drawn.`;

function OrderOfTopsCard({ signs }: { signs: CycleSigns }) {
  const rows = thisCycleTops(signs);
  const newest = rows.reduce((y, r) => Math.max(y, r.latest ? Number(r.latest.date.slice(0, 4)) : 0), 2026);
  return (
    <Card>
      <div className="mb-4 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-0.5">
        <h3 className="text-[15px] font-semibold">Order of tops</h3>
        <span className="text-xs text-tertiary">Context only: not part of the score</span>
      </div>
      <div className="grid gap-x-10 gap-y-8 md:grid-cols-2">
        <div className="min-w-0 space-y-3">
          <h4 className="text-[13px] font-semibold">Last time: 2005–08, United States</h4>
          <LastCycleTops tops={LAST_CYCLE_TOPS} />
          <p className="text-[13px] leading-relaxed text-secondary">
            Builders topped three years before oil. Commodities came last, five to nine months after shares.
          </p>
          <p className="text-xs leading-relaxed text-tertiary">
            Fixed history.{' '}
            <InfoTip label="Sources, sign by sign" className="text-xs text-tertiary">
              <ul className="space-y-1">
                {LAST_CYCLE_TOPS.map((t) => (
                  <li key={t.sign}>
                    <span className="text-primary">{t.sign}</span>, {month(t.date)}: {t.source}.
                  </li>
                ))}
              </ul>
            </InfoTip>
          </p>
        </div>
        <div className="min-w-0 space-y-3">
          <h4 className="text-[13px] font-semibold">This cycle so far</h4>
          <ThisCycleTops rows={rows} to={newest + 1} />
          <TopsKey />
          <p className="text-[13px] leading-relaxed text-secondary">
            A fall from a high is a fact, not a forecast. Each sign’s source is under its chart below.
          </p>
        </div>
      </div>
    </Card>
  );
}

function Approvals({ points }: { points: DatedValue[] }) {
  const h = highSince(points, '1900-01-01');
  return (
    <Sign
      title="Dwelling approvals"
      sub="Australia · monthly, seasonally adjusted"
      meaning="Building follows land prices up, and turns down before the bust."
      lastTime="Approvals peaked in Aug 1988, ahead of the 1990 bust, and in Oct 2002, four or five years before the 2008 top. Their other main peaks were May 1994, Nov 2017 (the record) and Mar 2021."
      missing={h && points.length > 1 ? null : unavailable('ABS', 'the approvals spreadsheet')}
      source={<Source href={SOURCE_PAGES.approvals} detail={`, Table 6 (${SERIES_IDS.approvals})`}>ABS, Building Approvals</Source>}
    >
      {h && (
        <>
          <Stat value={whole(h.latest.value)} when={month(h.latest.date)} note={below(h.high, h.latest, month, 'record')} />
          <SignChart
            lines={[{ name: 'Approvals', points, tone: 'accent' }]}
            format="count"
            zones={PAST_PEAKS}
            marks={[{ date: h.high.date, value: h.high.value, label: `Record ${whole(h.high.value)}`, side: 'above-left' }]}
            label={`Dwelling approvals each month since ${points[0].date.slice(0, 4)}, with past peaks shaded. Latest ${whole(h.latest.value)} in ${month(h.latest.date)}.`}
          />
        </>
      )}
    </Sign>
  );
}

function Commenced({ all, houses }: { all: DatedValue[]; houses: DatedValue[] }) {
  const h = highSince(all, '1900-01-01');
  const peaks = [
    ['1970-01-01', '1976-12-31'],
    ['1985-01-01', '1991-12-31'],
    ['2000-01-01', '2005-12-31'],
  ]
    .map(([from, to]) => peakBetween(houses, from, to))
    .filter((p): p is DatedValue => p !== null);
  const marks: ChartMark[] = peaks.map((p) => ({ date: p.date, value: p.value, label: quarter(p.date), side: 'above' }));
  if (h) marks.push({ date: h.high.date, value: h.high.value, label: `Record ${whole(h.high.value)}`, side: 'above-left' });
  return (
    <Sign
      title="Dwellings commenced"
      sub="Australia · quarterly"
      meaning="The same cycle, counted as work starts. New houses go back to 1955, so they show the 1970s and 1980s peaks too."
      lastTime="New houses started peaked in the Jun quarter of 1973 and the Dec quarter of 1988, ahead of the 1974 and 1990 busts, and in the Sep quarter of 2002, four or five years before 2008."
      missing={h && houses.length > 1 ? null : unavailable('ABS', 'the building activity spreadsheet')}
      source={
        <Source href={SOURCE_PAGES.activity} detail={`, Table 33 (${SERIES_IDS.commenced}, ${SERIES_IDS.houses})`}>
          ABS, Building Activity
        </Source>
      }
    >
      {h && (
        <>
          <Stat value={whole(h.latest.value)} when={quarter(h.latest.date)} note={`all dwellings, ${below(h.high, h.latest, quarter, 'record')}`} />
          <LineKey
            items={[
              [COLORS.accent, `All dwellings, seasonally adjusted, from ${all[0].date.slice(0, 4)}`],
              [COLORS.avg, `New houses, not seasonally adjusted, from ${houses[0].date.slice(0, 4)}`],
            ]}
          />
          <SignChart
            lines={[
              { name: 'All dwellings', points: all, tone: 'accent' },
              { name: 'New houses', points: houses, tone: 'avg' },
            ]}
            format="count"
            cadence="quarter"
            zones={PAST_PEAKS}
            marks={marks}
            label={`Dwellings commenced each quarter: new houses since ${houses[0].date.slice(0, 4)} and all dwellings since ${all[0].date.slice(0, 4)}, with past peaks shaded.`}
          />
        </>
      )}
    </Sign>
  );
}

function Builders({ points }: { points: DatedValue[] }) {
  const h = highSince(points, '2009-01-01');
  const low = points.reduce<DatedValue | null>((lo, p) => (!lo || p.value < lo.value ? p : lo), null);
  return (
    <Sign
      title="US builders’ shares"
      sub="XHB fund, net asset value a unit, US$"
      meaning="Builders’ shares turn early: last time they topped first. This is a US fund, as no free feed of Australian builders’ shares was found."
      lastTime="US home builders’ shares topped in Jul 2005, a year before US house prices. XHB itself began in Feb 2006 at $51.12, after that top, and was 84% lower by Mar 2009."
      missing={h && low ? null : unavailable('State Street', 'the XHB price history')}
      source={<Source href={SOURCE_PAGES.xhb} detail=" (a spreadsheet)">State Street Global Advisors, XHB daily NAV history</Source>}
    >
      {h && low && (
        <>
          <Stat value={cents(h.latest.value)} when={day(h.latest.date)} note={below(h.high, h.latest, day, 'high')} />
          <SignChart
            lines={[{ name: 'XHB', points: monthlyWithExtremes(points), tone: 'accent' }]}
            format="usd2"
            tickFormat="usd2"
            cadence="day"
            zones={PAST_PEAKS}
            marks={[
              { date: h.high.date, value: h.high.value, label: `High ${cents(h.high.value)}`, side: 'above-left' },
              { date: low.date, value: low.value, label: `Low ${cents(low.value)}, ${month(low.date)}`, side: 'above-right' },
            ]}
            label={`XHB's net asset value since ${month(points[0].date)}: month-end readings, plus its high and low days.`}
          />
        </>
      )}
    </Sign>
  );
}

const COMMODITIES = [
  { key: 'copper', name: 'Copper', unit: 'US$ a tonne' },
  { key: 'gold', name: 'Gold', unit: 'US$ a troy ounce' },
  { key: 'silver', name: 'Silver', unit: 'US$ a troy ounce' },
  { key: 'brent', name: 'Oil (Brent)', unit: 'US$ a barrel' },
] as const;

function Commodities({ signs }: { signs: CycleSigns }) {
  const any = COMMODITIES.some((c) => signs[c.key].length > 1);
  return (
    <Sign
      title="Copper, gold, silver and oil"
      sub="monthly averages since 1960 · log scale"
      meaning="Commodities topped last in 2008, months after shares. Big tops also came around the 1981 mid-cycle, so on their own they don’t mark the end."
      lastTime={
        <>
          1973–74: oil topped in Jan 1974, silver in Feb, copper in Apr and gold in Dec. Around the 1981 mid-cycle: oil in Nov 1979, gold and silver
          in Jan 1980, copper in Feb 1980. 1987–90: silver in May 1987, gold in Dec 1987, copper in Dec 1988 and oil in Oct 1990. 2008: gold and
          silver in Mar, copper in Apr and oil in Jul, all after US shares peaked in Oct 2007.
        </>
      }
      missing={any ? null : unavailable('World Bank', 'the Pink Sheet')}
      source={<Source href={SOURCE_PAGES.worldBank} detail=", monthly prices">World Bank, Commodity Price Data (the Pink Sheet)</Source>}
    >
      <div className="grid gap-x-10 gap-y-8 md:grid-cols-2">
        {COMMODITIES.map((c) => {
          const points = signs[c.key];
          const h = highSince(points, '1900-01-01');
          // Near the right edge the label fits above the ring; further left it sits
          // level with it, clear of the shaded peaks' names in the gutter
          const lastYear = points.length ? Number(points[points.length - 1].date.slice(0, 4)) : 0;
          const side = h && Number(h.high.date.slice(0, 4)) >= lastYear - 4 ? 'above-left' : 'left';
          return (
            <div key={c.key} className="min-w-0 space-y-1.5">
              <p className="flex flex-wrap items-baseline gap-x-2">
                <span className="text-sm font-semibold">{c.name}</span>
                <span className="text-xs text-tertiary">{c.unit}</span>
              </p>
              {h && points.length > 1 ? (
                <>
                  <Stat small value={usd(h.latest.value)} when={month(h.latest.date)} note={below(h.high, h.latest, month, 'record')} />
                  <SignChart
                    lines={[{ name: c.name, points, tone: 'accent' }]}
                    format={h.latest.value >= 100 ? 'usd' : 'usd2'}
                    tickFormat="count"
                    scale={logScale(points)}
                    log
                    size="sm"
                    zones={PAST_PEAKS}
                    marks={[{ date: h.high.date, value: h.high.value, label: 'Record', side }]}
                    label={`${c.name}, monthly average price since ${points[0].date.slice(0, 4)} on a log scale; record ${usd(h.high.value)} in ${month(h.high.date)}.`}
                  />
                </>
              ) : (
                <p className="text-sm text-tertiary">World Bank unavailable.</p>
              )}
            </div>
          );
        })}
      </div>
    </Sign>
  );
}

export function LateCycleSigns({ signs }: { signs: CycleSigns }) {
  return (
    <section aria-labelledby="late-cycle-signs" className="space-y-2.5">
      <header className="space-y-1 px-1 pb-1 pt-4">
        <h2 id="late-cycle-signs" className="text-lg font-semibold tracking-tight">
          Late-cycle signs
        </h2>
        <p className="max-w-3xl text-[13px] leading-relaxed text-secondary">
          Signs that Anderson and Patel say show a cycle’s end is near. Shown for context; they don’t change the market score.{' '}
          <InfoTip label="Bear in mind" className="text-[13px] text-secondary">
            The order has held in past cycles, but the lead times vary too much to time a peak: Australian building led by about a year in the
            1980s and by four or five in the 2000s. Commodity tops alone don’t mark the end. Each chart is its publisher’s own figures, fetched
            once a day. Anderson’s and Patel’s paid newsletters aren’t used; this draws on their public work.
          </InfoTip>
        </p>
      </header>
      <OrderOfTopsCard signs={signs} />
      <Group title="Building">
        <Approvals points={signs.approvals} />
        <Commenced all={signs.commenced} houses={signs.houses} />
        <Builders points={signs.xhb} />
      </Group>
      <Group title="Commodities">
        <Commodities signs={signs} />
      </Group>
    </section>
  );
}
