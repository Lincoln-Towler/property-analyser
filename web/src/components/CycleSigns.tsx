// The "Late-cycle signs" section on /cycle: the leading indicators Anderson and
// Patel watch near a land-cycle peak, each from its publisher's own figures
// (lib/cycle-signs.ts; the research is in obsidian-vault/"Research 2026-12-23
// (Cycle leading indicators).md"). Display only: none of it reaches the score.
// Facts, not forecasts: each sign says what its data shows, with a date and a
// source, and a missing source says so instead of drawing anything. An ABS
// sign drawn from the saved copy (withSavedCopy) says that too.
// Server component; the charts inside are client components.

import type { ReactNode } from 'react';
import { InfoTip } from './InfoTip';
import { LastCycleTops, ThisCycleTops, TopsKey } from './OrderOfTops';
import { SahmGauge } from './SahmGauge';
import { SignChart, type ChartMark } from './SignChart';
import { Card } from './ui';
import { COLORS } from '@/lib/theme';
import {
  ABS_SAVED_ON,
  LAST_CYCLE_TOPS,
  PAST_PEAKS,
  SERIES_IDS,
  SOURCE_PAGES,
  changeOnPrevious,
  highSince,
  logScale,
  monthlyWithExtremes,
  pastYear,
  sahmRule,
  thisCycleTops,
  type AbsSign,
  type CycleSigns,
} from '@/lib/cycle-signs';
import type { DatedValue } from '@/lib/location-facts';

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const monthName = (iso: string) => MONTHS[Number(iso.slice(5, 7)) - 1];
const month = (iso: string) => `${monthName(iso)} ${iso.slice(0, 4)}`;
const quarter = (iso: string) => `${monthName(iso)} qtr ${iso.slice(0, 4)}`;
const day = (iso: string) => `${Number(iso.slice(8, 10))} ${month(iso)}`;
const whole = (v: number) => Math.round(v).toLocaleString('en-AU');
const trillions = (v: number) => `$${(v / 1000).toFixed(1)} trillion`;
/** The national accounts' balance sheets are at 30 June, dated the 1st here. */
const atJune = (iso: string) => `at 30 Jun ${iso.slice(0, 4)}`;
const usd = (v: number) => (v >= 100 ? `$${whole(v)}` : `$${v.toFixed(2)}`);
const cents = (v: number) => `$${v.toFixed(2)}`;
const pct1 = (v: number) => `${v.toFixed(1)}%`;
const pct2 = (v: number) => `${v.toFixed(2)}%`;
const signedPts = (v: number) => `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v).toFixed(2)}`;

/** "down from 7.5% in Jul 2026": the latest reading against the year before it. */
function overYear(points: DatedValue[], fmt: (v: number) => string): string {
  const c = pastYear(points, 0.2);
  return c ? `${c.dir} from ${fmt(c.from.value)} in ${month(c.from.date)}` : 'little changed over the past year';
}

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

function Link({ href, children }: { href: string; children: ReactNode }) {
  return (
    <a href={href} target="_blank" rel="noreferrer" className="text-secondary hover:text-accent">
      {children} <span className="text-accent">↗</span>
      <span className="sr-only">(opens in a new tab)</span>
    </a>
  );
}

function Source({ children }: { children: ReactNode }) {
  return <p className="text-xs leading-relaxed text-tertiary">Source: {children}</p>;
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
 *  and the source. A source that couldn't be read gets a line saying so, and
 *  so does a sign drawn from the saved copy of the ABS's figures. */
function Sign({
  title,
  sub,
  meaning,
  lastTime,
  missing,
  source,
  saved = false,
  children,
}: {
  title: string;
  sub: string;
  meaning: ReactNode;
  lastTime: ReactNode;
  /** Set when the source couldn't be read: shown instead of the reading and chart. */
  missing: string | null;
  source: ReactNode;
  /** Drawn today from the saved copy of the ABS's figures, not its website. */
  saved?: boolean;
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
      {saved && !missing && (
        <p className="text-xs leading-relaxed text-tertiary">
          The ABS website couldn’t be read today, so these are the ABS’s figures as saved on {day(ABS_SAVED_ON)}.
        </p>
      )}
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

function Approvals({ points, saved }: { points: DatedValue[]; saved: boolean }) {
  const h = highSince(points, '1900-01-01');
  return (
    <Sign
      title="Dwelling approvals"
      sub="Australia · monthly, seasonally adjusted"
      meaning="Building follows land prices up, and turns down before the bust."
      lastTime="Approvals peaked in Aug 1988, ahead of the 1990 bust, and in Oct 2002, four or five years before the 2008 top. Their other main peaks were May 1994, Nov 2017 (the record) and Mar 2021."
      missing={h && points.length > 1 ? null : unavailable('ABS', 'the approvals spreadsheet')}
      saved={saved}
      source={
        <Source>
          <Link href={SOURCE_PAGES.approvals}>ABS, Building Approvals</Link>, Table 6 ({SERIES_IDS.approvals})
        </Source>
      }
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

function Commenced({ all, houses, saved }: { all: DatedValue[]; houses: DatedValue[]; saved: boolean }) {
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
      saved={saved}
      source={
        <Source>
          <Link href={SOURCE_PAGES.activity}>ABS, Building Activity</Link>, Table 33 ({SERIES_IDS.commenced}, {SERIES_IDS.houses})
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
      source={
        <Source>
          <Link href={SOURCE_PAGES.xhb}>State Street Global Advisors, XHB daily NAV history</Link> (a spreadsheet)
        </Source>
      }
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

/** The highest point in each window, ringed and labelled with its value
 *  (above it, unless the window names another side). */
function peakMarks(
  points: DatedValue[],
  windows: Array<[from: string, to: string, side?: ChartMark['side']]>,
  fmt: (v: number) => string,
): ChartMark[] {
  return windows.flatMap(([from, to, side = 'above']) => {
    const p = peakBetween(points, from, to);
    return p ? [{ date: p.date, value: p.value, label: fmt(p.value), side }] : [];
  });
}

function Credit({ housing, investor }: { housing: DatedValue[]; investor: DatedValue[] }) {
  const latest = housing[housing.length - 1];
  const key: Array<[string, string]> = [[COLORS.accent, `All housing credit, from ${housing[0]?.date.slice(0, 4)}`]];
  if (investor.length > 1) key.push([COLORS.avg, `Investor housing credit, from ${investor[0].date.slice(0, 4)}`]);
  return (
    <Sign
      title="Housing credit growth"
      sub="Australia · over 12 months, monthly"
      meaning="In Anderson’s account, credit and land prices feed each other: they grow together and shrink together."
      lastTime="Housing credit growth peaked at 23.2% in May 1989, ahead of the 1990 bust, and at 21.9% in Mar 2004, four years before the 2008 top, as building did. Investor credit growth peaked at 31.3% in Feb 2004."
      missing={latest && housing.length > 1 ? null : unavailable('RBA', 'table D1')}
      source={
        <Source>
          <Link href={SOURCE_PAGES.rbaCredit}>RBA, Growth in Selected Financial Aggregates</Link>, table D1 ({SERIES_IDS.housingCredit},{' '}
          {SERIES_IDS.investorCredit}), a CSV file
        </Source>
      }
    >
      {latest && (
        <>
          <Stat value={pct1(latest.value)} when={month(latest.date)} note={overYear(housing, pct1)} />
          <LineKey items={key} />
          <SignChart
            lines={[
              { name: 'All housing credit', points: housing, tone: 'accent' },
              { name: 'Investor housing credit', points: investor, tone: 'avg' },
            ]}
            format="pct"
            baseline={0}
            zones={PAST_PEAKS}
            marks={peakMarks(housing, [['1985-01-01', '1991-12-31', 'above-left'], ['2000-01-01', '2006-12-31']], pct1)}
            label={`Housing credit growth over 12 months, each month since ${housing[0].date.slice(0, 4)}, with investor credit since ${investor[0]?.date.slice(0, 4) ?? '1991'}. Latest ${pct1(latest.value)} in ${month(latest.date)}.`}
          />
        </>
      )}
    </Sign>
  );
}

function CurveName({ name, unit }: { name: string; unit: string }) {
  return (
    <p className="flex flex-wrap items-baseline gap-x-2">
      <span className="text-sm font-semibold">{name}</span>
      <span className="text-xs text-tertiary">{unit}</span>
    </p>
  );
}

function Curves({ au, us, usDaily }: { au: DatedValue[]; us: DatedValue[]; usDaily: DatedValue[] }) {
  const auLast = au[au.length - 1];
  const usLast = usDaily[usDaily.length - 1];
  const deepest = au.reduce<DatedValue | null>((lo, p) => (!lo || p.value < lo.value ? p : lo), null);
  return (
    <Sign
      title="The yield curve"
      sub="long-term less short-term interest rates, in points"
      meaning="It’s inverted, below zero, when long-term rates fall below short-term ones. Patel says that happens before the downturn, while other signs still look good."
      lastTime={
        <>
          Australia’s curve was inverted from Sep 1973 to Dec 1974, Jun 1988 to Aug 1990 and Sep 2004 to Oct 2008: at each of the last three
          peaks. But it also inverted with no peak, in 1970–71, 1977–78, 1980–83, 1985–87, 2000–01, 2011–12 and 2023–24, and for a month or two
          in other years, so here it raises many false alarms. In the US, the 10-year yield first fell below the 2-year on 27 Dec 2005 and was
          last below it on 5 Jun 2007, months before shares peaked in Oct 2007.
        </>
      }
      missing={au.length > 1 || us.length > 1 ? null : unavailable('The RBA and the US Treasury', 'their interest rate tables')}
      source={
        <Source>
          <Link href={SOURCE_PAGES.rbaBonds}>RBA, table F2.1</Link> for the 10-year yield ({SERIES_IDS.tenYear}; before Jun 2013, the RBA’s{' '}
          <Link href={SOURCE_PAGES.rbaBondsArchive}>archived F2 table</Link>), <Link href={SOURCE_PAGES.rbaMoneyMarket}>table F1.1</Link> for
          90-day bills ({SERIES_IDS.bills}), and the <Link href={SOURCE_PAGES.treasury}>US Treasury’s daily par yield curve</Link>
        </Source>
      }
    >
      <div className="grid gap-x-10 gap-y-8 md:grid-cols-2">
        <div className="min-w-0 space-y-1.5">
          <CurveName name="Australia" unit="10-year bond less 90-day bills, monthly" />
          {auLast && au.length > 1 ? (
            <>
              <Stat small value={signedPts(auLast.value)} when={month(auLast.date)} note={overYear(au, signedPts)} />
              <SignChart
                lines={[{ name: 'Australia', points: au, tone: 'accent' }]}
                format="pts"
                fillBelowZero
                baseline={0}
                zones={PAST_PEAKS}
                marks={deepest ? [{ date: deepest.date, value: deepest.value, label: `${signedPts(deepest.value)}, ${month(deepest.date)}`, side: 'right' }] : []}
                label={`Australia's yield curve each month since ${au[0].date.slice(0, 4)}: the 10-year bond yield less 90-day bills, with inverted spells filled below zero. Latest ${signedPts(auLast.value)} in ${month(auLast.date)}.`}
              />
            </>
          ) : (
            <p className="text-sm text-tertiary">RBA unavailable.</p>
          )}
        </div>
        <div className="min-w-0 space-y-1.5">
          <CurveName name="United States" unit="10-year less 2-year Treasury, monthly average" />
          {usLast && us.length > 1 ? (
            <>
              {/* The month's average so far, so the figure matches the chart's end */}
              <Stat small value={signedPts(us[us.length - 1].value)} when={`average to ${day(usLast.date)}`} note={overYear(us, signedPts)} />
              <SignChart
                lines={[{ name: 'United States', points: us, tone: 'accent' }]}
                format="pts"
                fillBelowZero
                baseline={0}
                zones={PAST_PEAKS}
                label={`The US yield curve each month since ${us[0].date.slice(0, 4)}: the 10-year Treasury yield less the 2-year, monthly averages, with inverted spells filled below zero. Latest ${signedPts(us[us.length - 1].value)}, the average to ${day(usLast.date)}.`}
              />
            </>
          ) : (
            <p className="text-sm text-tertiary">US Treasury unavailable.</p>
          )}
        </div>
      </div>
    </Sign>
  );
}

function Bills({ points, leftOut }: { points: DatedValue[]; leftOut: DatedValue[] }) {
  const latest = points[points.length - 1];
  return (
    <Sign
      title="Interest rates"
      sub="90-day bank bills · monthly average"
      meaning="Rates tend to rise into a peak: Cashmore finds that every Australian cycle since the war ended with rates rising hard."
      lastTime="90-day bills reached 21.75% in May 1974, 18.37% in Jun 1989 and 7.90% in Mar 2008, each close to a peak. The chart uses bank bills because the cash rate target, which the site shows elsewhere, only starts in 1990."
      missing={latest && points.length > 1 ? null : unavailable('RBA', 'table F1.1')}
      source={
        <Source>
          <Link href={SOURCE_PAGES.rbaMoneyMarket}>RBA, Interest Rates and Yields – Money Market</Link>, table F1.1 ({SERIES_IDS.bills}, which
          the RBA credits to the ASX), a CSV file.
          {leftOut.length > 0 &&
            ` Left out: ${leftOut.map((p) => month(p.date)).join(', ')}, which the table shows as 0.00 between two months above 1%, a placeholder rather than a rate.`}
        </Source>
      }
    >
      {latest && (
        <>
          <Stat value={pct2(latest.value)} when={month(latest.date)} note={overYear(points, pct2)} />
          <SignChart
            lines={[{ name: '90-day bills', points, tone: 'accent' }]}
            format="pct2"
            tickFormat="pct"
            zones={PAST_PEAKS}
            marks={peakMarks(points, [['1973-01-01', '1975-12-31', 'above-right'], ['1987-01-01', '1990-12-31'], ['2006-01-01', '2009-12-31']], pct2)}
            label={`The 90-day bank bill rate each month since ${points[0].date.slice(0, 4)}, with past peaks shaded. Latest ${pct2(latest.value)} in ${month(latest.date)}.`}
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
      source={
        <Source>
          <Link href={SOURCE_PAGES.worldBank}>World Bank, Commodity Price Data (the Pink Sheet)</Link>, monthly prices
        </Source>
      }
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

function LandValue({ points, saved }: { points: DatedValue[]; saved: boolean }) {
  const latest = points[points.length - 1];
  const changes = changeOnPrevious(points);
  const change = changes[changes.length - 1];
  const top = peakBetween(points, '2007-01-01', '2008-12-31');
  return (
    <Sign
      title="Value of all land"
      sub="Australia · at 30 June each year · current prices"
      meaning="This is the heart of Anderson’s theory: land prices peak first and drive everything else. But the figures are yearly and come out about five months later, so they confirm a peak a year or more late."
      lastTime="Land values fell 2.6% in the year to June 2009, to $3,284 billion, a year after the 2008 top. After the 1989 peak they fell in 1991 and 1992, by 0.9% and 1.2%. They also fell in 2011, 2012 and 2019, between peaks, so a fall on its own doesn’t mark the end."
      missing={latest && points.length > 1 ? null : unavailable('ABS', 'Table 10')}
      saved={saved}
      source={
        <Source>
          <Link href={SOURCE_PAGES.asna}>ABS, Australian System of National Accounts</Link>, Table 10, the national balance sheet ({SERIES_IDS.land}),
          a spreadsheet
        </Source>
      }
    >
      {latest && points.length > 1 && (
        <>
          <Stat
            value={trillions(latest.value)}
            when={atJune(latest.date)}
            note={change && `${change.value < 0 ? 'down' : 'up'} ${Math.abs(change.value).toFixed(1)}% on a year earlier`}
          />
          <SignChart
            lines={[{ name: 'Value of all land', points, tone: 'accent' }]}
            format="trillion"
            cadence="year"
            zones={PAST_PEAKS}
            marks={top ? [{ date: top.date, value: top.value, label: `$${(top.value / 1000).toFixed(1)}t`, side: 'above-left' }] : []}
            bars={{ name: 'Change on a year earlier', points: changes }}
            label={`The value of all land in Australia at 30 June each year since ${points[0].date.slice(0, 4)}, with each year's change underneath. Latest ${trillions(latest.value)} in ${latest.date.slice(0, 4)}${change ? `, ${change.value < 0 ? 'down' : 'up'} ${Math.abs(change.value).toFixed(1)}% on a year earlier` : ''}.`}
          />
        </>
      )}
    </Sign>
  );
}

function LandShare({ points, saved }: { points: DatedValue[]; saved: boolean }) {
  const latest = points[points.length - 1];
  const high = points.reduce<DatedValue | null>((hi, p) => (!hi || p.value > hi.value ? p : hi), null);
  const before = peakBetween(points, '2005-01-01', '2008-12-31');
  const marks: ChartMark[] = [];
  if (before) marks.push({ date: before.date, value: before.value, label: pct1(before.value), side: 'above-left' });
  if (high && latest && high.date !== latest.date && high.date !== before?.date) {
    marks.push({ date: high.date, value: high.value, label: pct1(high.value), side: 'above-left' });
  }
  return (
    <Sign
      title="Land’s share of home values"
      sub="Australian households · land as a share of land and dwellings · at 30 June"
      meaning="How much of what homes are worth is the land under them rather than the buildings. It climbs in a land boom, when land prices rise faster than the buildings’ value."
      lastTime="Land’s share rose from 55.1% in 1993 to 68.9% in 2007, then fell to 65.9% by 2009 as land values dropped. It reached 75.0% in 2022, then slipped to 72.8% in 2023."
      missing={latest && points.length > 1 ? null : unavailable('ABS', 'Table 41')}
      saved={saved}
      source={
        <Source>
          <Link href={SOURCE_PAGES.asna}>ABS, Australian System of National Accounts</Link>, Table 41, the household balance sheet (
          {SERIES_IDS.householdLand}, {SERIES_IDS.householdDwellings}), a spreadsheet
        </Source>
      }
    >
      {latest && points.length > 1 && (
        <>
          <Stat
            value={pct1(latest.value)}
            when={atJune(latest.date)}
            note={high && high.date !== latest.date ? `below its high of ${pct1(high.value)}, in ${high.date.slice(0, 4)}` : 'its highest yet'}
          />
          <SignChart
            lines={[{ name: 'Land’s share', points, tone: 'accent' }]}
            format="pct"
            cadence="year"
            zones={PAST_PEAKS}
            marks={marks}
            label={`Land's share of Australian households' land and dwellings at 30 June each year since ${points[0].date.slice(0, 4)}. Latest ${pct1(latest.value)} in ${latest.date.slice(0, 4)}.`}
          />
        </>
      )}
    </Sign>
  );
}

function Sahm({ rates, saved }: { rates: DatedValue[]; saved: boolean }) {
  const readings = sahmRule(rates);
  const latest = readings[readings.length - 1];
  const rate = rates[rates.length - 1];
  // Where the current spell at or above 0.5 began, if it's in one
  let since = readings.length;
  while (since > 0 && readings[since - 1].value >= 0.5) since--;
  const over = since < readings.length ? readings[since] : null;
  const year = pastYear(rates, 0.2);
  // Whole-point ticks, from just below the lowest reading: an automatic range
  // would run from −2 for a low of −0.34 and squash the 0.5 line
  const values = readings.map((p) => p.value);
  const top = Math.max(1, Math.ceil(Math.max(...values, 0)));
  const scale = {
    domain: [Math.min(0, Math.floor(Math.min(...values, 0) * 2) / 2), top] as [number, number],
    ticks: Array.from({ length: top + 1 }, (_, i) => i),
  };
  return (
    <Sign
      title="The Sahm rule"
      sub="Australia · from the unemployment rate, seasonally adjusted · monthly"
      meaning="Confirms a downturn once it has started; doesn’t predict one. It’s how far the 3-month average unemployment rate has risen above its lowest in the previous year. A rise of 0.5 points has marked US recessions, the data the rule was built on."
      lastTime="In Australia the reading passed 0.5 in 1982–83, 1990–93, 2001–02, 2009–10 and 2020–21: after the 1989 peak and the 2008 top, and in the recessions and slowdowns between. It also crossed briefly, for a month or three, in 1986, 1987, 2013 and 2014. These figures use today’s revised data; worked out from the figures as first published, they can differ."
      missing={latest && rate ? null : unavailable('ABS', 'Labour Force Table 1')}
      saved={saved}
      source={
        <Source>
          <Link href={SOURCE_PAGES.labourForce}>ABS, Labour Force, Australia</Link>, Table 1 ({SERIES_IDS.unemployment}, seasonally adjusted), a
          spreadsheet. The reading is worked out here from the monthly rate.
        </Source>
      }
    >
      {latest && rate && (
        <>
          <Stat
            value={latest.value.toFixed(2)}
            when={month(latest.date)}
            note={over ? `at or above the rule’s 0.5 line since ${month(over.date)}` : 'below the rule’s 0.5 line'}
          />
          <div className="grid items-center gap-x-10 gap-y-5 md:grid-cols-[16rem_minmax(0,1fr)]">
            <div className="space-y-1.5">
              <SahmGauge value={latest.value} when={month(latest.date)} />
              <p className="text-xs leading-relaxed text-tertiary">
                Unemployment: {pct1(rate.value)} in {month(rate.date)},{' '}
                {year ? `${year.dir} from ${pct1(year.from.value)} in ${month(year.from.date)}` : 'little changed over the past year'}.
              </p>
            </div>
            <SignChart
              lines={[{ name: 'Sahm-rule reading', points: readings, tone: 'accent' }]}
              format="plain"
              size="sm"
              baseline={0}
              threshold={{ value: 0.5, label: '0.5' }}
              zones={PAST_PEAKS}
              scale={scale}
              label={`The Sahm-rule reading each month since ${readings[0].date.slice(0, 4)}, with the rule's 0.5 line drawn across. Latest ${latest.value.toFixed(2)} in ${month(latest.date)}.`}
            />
          </div>
        </>
      )}
    </Sign>
  );
}

export function LateCycleSigns({ signs, saved = [] }: { signs: CycleSigns; saved?: AbsSign[] }) {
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
        <Approvals points={signs.approvals} saved={saved.includes('approvals')} />
        <Commenced all={signs.commenced} houses={signs.houses} saved={saved.includes('commenced') || saved.includes('houses')} />
        <Builders points={signs.xhb} />
      </Group>
      <Group title="Credit and rates">
        <Credit housing={signs.housingCredit} investor={signs.investorCredit} />
        <Curves au={signs.auCurve} us={signs.usCurve} usDaily={signs.usCurveDaily} />
        <Bills points={signs.bills} leftOut={signs.billsLeftOut} />
      </Group>
      <Group title="Commodities">
        <Commodities signs={signs} />
      </Group>
      <Group title="Land">
        <LandValue points={signs.landValue} saved={saved.includes('landValue')} />
        <LandShare points={signs.landShare} saved={saved.includes('landShare')} />
      </Group>
      <Group title="Unemployment">
        <Sahm rates={signs.unemployment} saved={saved.includes('unemployment')} />
      </Group>
    </section>
  );
}
