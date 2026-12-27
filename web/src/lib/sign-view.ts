// The signs of a cycle's end as the Cycle page shows them: a plain name, a light, a
// sentence, what the sign means and what it did last time. The figures come from
// cycle-signs.ts, when a sign counts as showing is in sign-rules.ts, and the research
// behind every claim is in obsidian-vault/"Research 2026-12-23 (Cycle leading
// indicators).md".
//
// Facts, not forecasts: a sign says what its data shows, with a date and a source.
// Display only, so nothing here reaches the market score.

import { dayOf, nearest, toPoints, type Point } from './chart';
import {
  PAST_PEAKS,
  SERIES_IDS,
  SOURCE_PAGES,
  changeOnPrevious,
  monthlyWithExtremes,
  pastYear,
  sahmRule,
  type AbsSign,
  type CycleSigns,
} from './cycle-signs';
import { yearSpan } from './cycle-view';
import { countWord, fmtMonth, fmtSigned, joinNames, sentenceCase } from './format';
import { showDate, showValue, type DateFormat, type ValueFormat } from './formats';
import type { DatedValue } from './location-facts';
import { LINES, judge, peaksCovered, share, timesAsHigh, type Judged, type Kind, type SignState, type Tally } from './sign-rules';
import type { Crossing, Tone } from './theme';

/** The four steps, in the order they came around the last peak, in 2008. `last` sums up
 *  the dates in each sign's `lastTime`, and a test checks that they agree. */
export const STEPS = [
  { n: 1, key: 'building', name: 'Building slows', short: 'Building', last: '2002 to 2005, years before the peak' },
  { n: 2, key: 'money', name: 'Money gets tighter', short: 'Money', last: '2004 to 2008, right up to the peak' },
  { n: 3, key: 'metals', name: 'Metals and oil fall', short: 'Metals', last: 'March to July 2008, at the peak' },
  { n: 4, key: 'land', name: 'Land and jobs fall', short: 'Land', last: '2009, after the peak' },
] as const;
export type Step = (typeof STEPS)[number];

/** A state's word, and its colour. A light that's off has none. */
export const STATES: Record<SignState, { word: string; tone: Tone }> = {
  showing: { word: 'Showing', tone: 'danger' },
  partly: { word: 'Partly showing', tone: 'caution' },
  not: { word: 'Not showing', tone: 'steel' },
};

/** Text with links in it: a plain string, or [words, address]. */
export type Linked = ReadonlyArray<string | readonly [text: string, href: string]>;

interface Look {
  key: string;
  name: string;
  step: Step['key'];
  /** Which rule judges it (sign-rules.ts). */
  kind: Kind;
  /** What the figure counts: "a month", "growth over a year". */
  unit: string;
  value: ValueFormat;
  tick: ValueFormat;
  date: DateFormat;
  about: string;
  /** What it did around past peaks. */
  last: string;
  /** What it did around the 2008 peak: the day it peaked, or the first and last days of
   *  a stretch past its line. Worked out from the sign's own file unless there's a source. */
  lastTime: { from: string; to?: string; note: string; source?: string };
  /** Who to name, and what of theirs, when it can't be read. */
  publisher: string;
  file: string;
  source: Linked;
  /** Decades of prices, drawn so that equal steps are equal percentages. */
  log?: boolean;
  /** The value that matters, if there is one: zero for a yield curve. */
  crossed?: Crossing;
  /** Which of the ABS's spreadsheets it's drawn from. */
  abs?: readonly AbsSign[];
}

/** The past land-cycle peaks, shaded on the long graphs. */
export const PEAK_YEARS = PAST_PEAKS.map((p) => ({ from: dayOf(p.from), to: dayOf(p.to), label: p.label, short: p.label.slice(0, 4) }));

/** At or above this, the Sahm rule says a downturn has started. */
export const SAHM_LINE = LINES.jobs.showing;

const MID_CYCLE_NOTE = 'Big tops also came around the 1981 mid-cycle, so on their own they don’t mark the end.';

const LOOKS: readonly Look[] = [
  {
    key: 'approvals',
    name: 'Homes approved',
    step: 'building',
    kind: 'price',
    unit: 'a month',
    value: 'count',
    tick: 'thousands',
    date: 'month',
    about: 'These are homes approved in Australia each month, seasonally adjusted. Building follows land prices up, and turns down before the bust.',
    last: 'Approvals peaked in Aug 1988, ahead of the 1990 bust, and in Oct 2002, four or five years before the 2008 top. Their other main peaks were May 1994, Nov 2017 (the record) and Mar 2021.',
    lastTime: { from: '2002-10-01', note: 'peaked at 18,243' },
    publisher: 'The ABS',
    file: 'approvals spreadsheet',
    source: [['ABS, Building Approvals', SOURCE_PAGES.approvals], `, Table 6 (${SERIES_IDS.approvals}).`],
    abs: ['approvals'],
  },
  {
    key: 'commenced',
    name: 'Homes started',
    step: 'building',
    kind: 'price',
    unit: 'a quarter',
    value: 'count',
    tick: 'thousands',
    date: 'quarter',
    about: 'The same cycle, counted as work starts on each home in Australia, seasonally adjusted. New houses go back to 1955, so they show the 1970s and 1980s peaks too.',
    last: 'New houses started peaked in the Jun quarter of 1973 and the Dec quarter of 1988, ahead of the 1974 and 1990 busts, and in the Sep quarter of 2002, four or five years before 2008.',
    lastTime: { from: '2002-09-01', note: 'new houses peaked' },
    publisher: 'The ABS',
    file: 'building activity spreadsheet',
    source: [['ABS, Building Activity', SOURCE_PAGES.activity], `, Table 33 (${SERIES_IDS.commenced}, ${SERIES_IDS.houses}). New houses aren’t seasonally adjusted.`],
    abs: ['commenced', 'houses'],
  },
  {
    key: 'xhb',
    name: 'US builders’ shares',
    step: 'building',
    kind: 'price',
    unit: 'a unit of the XHB fund, US$',
    value: 'usd2',
    tick: 'usd',
    date: 'day',
    about: 'Builders’ shares turn early: last time they topped first. This is a US fund, as no free feed of Australian builders’ shares was found.',
    last: 'US home builders’ shares topped in Jul 2005, a year before US house prices. XHB itself began in Feb 2006 at $51.12, after that top, and was 84% lower by Mar 2009.',
    lastTime: { from: '2005-07-20', note: 'record close', source: 'First Trust: the S&P Homebuilding index’s record close. XHB, which follows it, began in 2006.' },
    publisher: 'State Street',
    file: 'XHB price history',
    source: [['State Street Global Advisors, XHB daily NAV history', SOURCE_PAGES.xhb], ' (a spreadsheet). Drawn as month-end readings, plus its highest and lowest days.'],
  },
  {
    key: 'bills',
    name: 'Interest rates',
    step: 'money',
    kind: 'rates',
    unit: 'on 90-day bank bills, the month’s average',
    value: 'percent2',
    tick: 'percent',
    date: 'month',
    about: 'Rates tend to rise into a peak: Cashmore finds that every Australian cycle since the war ended with rates rising hard. Bank bills are a short-term rate that moves with the Reserve Bank’s cash rate.',
    last: 'Bills reached 21.75% in May 1974, 18.37% in Jun 1989 and 7.90% in Mar 2008, each close to a peak. This uses bank bills because the cash rate target, on Home, only starts in 1990.',
    lastTime: { from: '2008-03-01', note: 'peaked at 7.90%' },
    publisher: 'The RBA',
    file: 'money market table, F1.1',
    source: [['RBA, Interest Rates and Yields: Money Market', SOURCE_PAGES.rbaMoneyMarket], `, table F1.1 (${SERIES_IDS.bills}, which the RBA credits to the ASX).`],
  },
  {
    key: 'housingCredit',
    name: 'Home loans',
    step: 'money',
    kind: 'loans',
    unit: 'growth over a year',
    value: 'percent1',
    tick: 'percent',
    date: 'month',
    about: 'How much more is owed on home loans in Australia than a year earlier. In Anderson’s account, credit and land prices feed each other: they grow together and shrink together.',
    last: 'Growth in home loans peaked at 23.2% in May 1989, ahead of the 1990 bust, and at 21.9% in Mar 2004, four years before the 2008 top, as building did.',
    lastTime: { from: '2004-03-01', note: 'growth hit 21.9%' },
    publisher: 'The RBA',
    file: 'credit table, D1',
    source: [['RBA, Growth in Selected Financial Aggregates', SOURCE_PAGES.rbaCredit], `, table D1 (${SERIES_IDS.housingCredit}, ${SERIES_IDS.investorCredit}). The RBA calls it housing credit.`],
  },
  {
    key: 'investorCredit',
    name: 'Investor loans',
    step: 'money',
    kind: 'loans',
    unit: 'growth over a year',
    value: 'percent1',
    tick: 'percent',
    date: 'month',
    about: 'Loans to property investors are part of all home loans, and they’ve swung harder than the whole.',
    last: 'Growth in investor loans peaked at 31.3% in Feb 2004, a month before all home loans and four years before the 2008 top.',
    lastTime: { from: '2004-02-01', note: 'growth hit 31.3%' },
    publisher: 'The RBA',
    file: 'credit table, D1',
    source: [['RBA, Growth in Selected Financial Aggregates', SOURCE_PAGES.rbaCredit], `, table D1 (${SERIES_IDS.investorCredit}, ${SERIES_IDS.housingCredit}).`],
  },
  {
    key: 'auCurve',
    name: 'Australia’s yield curve',
    step: 'money',
    kind: 'curve',
    unit: '10-year bond less 90-day bills',
    value: 'gap2',
    tick: 'gap',
    date: 'month',
    about:
      'The yield curve is long-term less short-term interest rates. Long-term rates are usually the higher of the two. When they fall below short-term ones the curve is inverted, and Patel says that happens before the downturn, while other signs still look good.',
    last: 'Australia’s curve was inverted from Sep 1973 to Dec 1974, Jun 1988 to Aug 1990 and Sep 2004 to Oct 2008: at each of the last three peaks. But it also inverted with no peak, in 1970–71, 1977–78, 1980–83, 1985–87, 2000–01, 2011–12 and 2023–24, and for a month or two in other years, so here it raises many false alarms.',
    lastTime: { from: '2004-09-01', to: '2008-10-31', note: 'below zero' },
    publisher: 'The RBA',
    file: 'interest rate tables',
    source: [
      ['RBA, table F2.1', SOURCE_PAGES.rbaBonds],
      ` for the 10-year yield (${SERIES_IDS.tenYear}; before Jun 2013, the RBA’s `,
      ['archived F2 table', SOURCE_PAGES.rbaBondsArchive],
      '), and ',
      ['table F1.1', SOURCE_PAGES.rbaMoneyMarket],
      ` for 90-day bills (${SERIES_IDS.bills}).`,
    ],
    crossed: { at: LINES.curve.showing, side: 'below' },
  },
  {
    key: 'usCurve',
    name: 'US yield curve',
    step: 'money',
    kind: 'curve',
    unit: '10-year less 2-year Treasury',
    value: 'gap2',
    tick: 'gap',
    date: 'month',
    about: 'The same sign in the United States, and the version most people watch. It’s inverted, below zero, when the 10-year yield falls below the 2-year.',
    last: 'The 10-year yield first fell below the 2-year on 27 Dec 2005 and was last below it on 5 Jun 2007, months before shares peaked in Oct 2007.',
    lastTime: { from: '2005-12-27', to: '2007-06-05', note: 'below zero, on and off' },
    publisher: 'The US Treasury',
    file: 'yield tables',
    source: [['US Treasury, daily par yield curve', SOURCE_PAGES.treasury], '. Drawn as monthly averages.'],
    crossed: { at: LINES.curve.showing, side: 'below' },
  },
  {
    key: 'gold',
    name: 'Gold',
    step: 'metals',
    kind: 'price',
    unit: 'US$ a troy ounce',
    value: 'usd',
    tick: 'usd',
    date: 'month',
    about: `Commodities topped last in 2008, months after shares. ${MID_CYCLE_NOTE}`,
    last: 'Gold topped in Dec 1974, Dec 1987 and Mar 2008, each near a land peak, and in Jan 1980, around the mid-cycle. In 2008 that was five months after US shares.',
    lastTime: { from: '2008-03-01', note: 'peaked at $968' },
    publisher: 'The World Bank',
    file: 'price file, the Pink Sheet',
    source: [['World Bank, Commodity Price Data (the Pink Sheet)', SOURCE_PAGES.worldBank], ', monthly average prices.'],
    log: true,
  },
  {
    key: 'silver',
    name: 'Silver',
    step: 'metals',
    kind: 'price',
    unit: 'US$ a troy ounce',
    value: 'usd2',
    tick: 'usd',
    date: 'month',
    about: `Commodities topped last in 2008, months after shares. ${MID_CYCLE_NOTE}`,
    last: 'Silver topped in Feb 1974, May 1987 and Mar 2008, each near a land peak, and in Jan 1980, around the mid-cycle. In 2008 that was five months after US shares.',
    lastTime: { from: '2008-03-01', note: 'peaked at $19.30' },
    publisher: 'The World Bank',
    file: 'price file, the Pink Sheet',
    source: [['World Bank, Commodity Price Data (the Pink Sheet)', SOURCE_PAGES.worldBank], ', monthly average prices.'],
    log: true,
  },
  {
    key: 'copper',
    name: 'Copper',
    step: 'metals',
    kind: 'price',
    unit: 'US$ a tonne',
    value: 'usd',
    tick: 'usd',
    date: 'month',
    about: `Commodities topped last in 2008, months after shares. ${MID_CYCLE_NOTE}`,
    last: 'Copper topped in Apr 1974, Dec 1988 and Apr 2008, each near a land peak, and in Feb 1980, around the mid-cycle. In 2008 that was six months after US shares.',
    lastTime: { from: '2008-04-01', note: 'peaked at $8,685' },
    publisher: 'The World Bank',
    file: 'price file, the Pink Sheet',
    source: [['World Bank, Commodity Price Data (the Pink Sheet)', SOURCE_PAGES.worldBank], ', monthly average prices.'],
    log: true,
  },
  {
    key: 'brent',
    name: 'Oil',
    step: 'metals',
    kind: 'price',
    unit: 'US$ a barrel of Brent',
    value: 'usd2',
    tick: 'usd',
    date: 'month',
    about: `Commodities topped last in 2008, months after shares, and oil was the last of them. ${MID_CYCLE_NOTE}`,
    last: 'Oil topped in Jan 1974, Oct 1990 and Jul 2008, each near a land peak, and in Nov 1979, around the mid-cycle. The Jul 2008 price, $133.90 a barrel, is still the record. It came nine months after US shares.',
    lastTime: { from: '2008-07-01', note: 'peaked at $133.90' },
    publisher: 'The World Bank',
    file: 'price file, the Pink Sheet',
    source: [['World Bank, Commodity Price Data (the Pink Sheet)', SOURCE_PAGES.worldBank], ', monthly average prices.'],
    log: true,
  },
  {
    key: 'landValue',
    name: 'Land values',
    step: 'land',
    kind: 'land',
    unit: 'for all land in Australia',
    value: 'trillions',
    tick: 'trillions',
    date: 'june',
    about:
      'This is the heart of Anderson’s theory: land prices peak first and drive everything else. But the figures are yearly and come out about five months later, so they confirm a peak a year or more late.',
    last: 'Land values fell 2.6% in the year to June 2009, to $3,284 billion, a year after the 2008 top. After the 1989 peak they fell in 1991 and 1992, by 0.9% and 1.2%. They also fell in 2011, 2012 and 2019, between peaks, so a fall on its own doesn’t mark the end.',
    lastTime: { from: '2009-06-30', note: 'down 2.6% in a year' },
    publisher: 'The ABS',
    file: 'national balance sheet',
    source: [
      ['ABS, Australian System of National Accounts', SOURCE_PAGES.asna],
      `, at 30 June each year: Table 10 for all land (${SERIES_IDS.land}), in that year’s prices, and Table 41 for land’s share of homes (${SERIES_IDS.householdLand}, ${SERIES_IDS.householdDwellings}).`,
    ],
    abs: ['landValue', 'landShare'],
  },
  {
    key: 'unemployment',
    name: 'Unemployment',
    step: 'land',
    kind: 'jobs',
    unit: 'of the workforce, seasonally adjusted',
    value: 'percent1',
    tick: 'percent',
    date: 'month',
    about:
      'Unemployment confirms a downturn once it has started; it doesn’t predict one. The light goes by the Sahm rule, below.',
    last: 'In Australia the reading passed 0.5 in 1982–83, 1990–93, 2001–02, 2009–10 and 2020–21: after the 1989 peak and the 2008 top, and in the recessions and slowdowns between. It also crossed briefly, for a month or three, in 1986, 1987, 2013 and 2014. These figures use today’s revised data; worked out from the figures as first published, they can differ.',
    lastTime: { from: '2009-01-01', to: '2010-01-31', note: 'past the Sahm rule’s line' },
    publisher: 'The ABS',
    file: 'labour force spreadsheet',
    source: [['ABS, Labour Force, Australia', SOURCE_PAGES.labourForce], `, Table 1 (${SERIES_IDS.unemployment}, seasonally adjusted). The Sahm reading is worked out here from the monthly rate.`],
    abs: ['unemployment'],
  },
];

export interface SignView extends Look {
  /** Every reading, oldest first. Empty when its file couldn't be read. */
  points: Point[];
  reading: string;
  when: string;
  /** Whether it's showing. Null when it couldn't be read. */
  state: SignState | null;
  tone: Tone;
  /** What it's doing, in a few plain words: "Down 24% since Oct 2024". */
  says: string;
  /** The day the move in those words began, while it's showing or partly showing. */
  turned: number | null;
  /** What the rule judges, which for unemployment is the Sahm reading. */
  judged: DatedValue[];
  /** A second line for the panel, with both lines' names. */
  beside: { name: string; points: Point[]; own: string } | null;
  /** Small boxes for the panel: label, value, and a date or a comparison. */
  facts: Array<[label: string, value: string, note?: string]>;
  /** Yearly changes in percent, for the value of all land. */
  changes: Point[];
  /** Another series that belongs with this one, with its own graph in the panel. */
  also: { title: string; text: string; points: Point[]; value: ValueFormat; tick: ValueFormat } | null;
  /** Drawn today from the saved copy of the ABS's figures, not its website. */
  saved: boolean;
  /** Something about the data worth saying under the graph. */
  remark: string | null;
}

export const isCurve = (look: Look) => look.kind === 'curve';

/** Which series each sign is drawn from. */
function readingsOf(look: Look, s: CycleSigns): DatedValue[] {
  if (look.key === 'xhb') return monthlyWithExtremes(s.xhb);
  return s[look.key as keyof CycleSigns];
}

function besideOf(look: Look, s: CycleSigns): SignView['beside'] {
  if (look.key === 'commenced' && s.houses.length > 1) return { own: 'All homes', name: 'New houses', points: toPoints(s.houses) };
  if (look.key === 'housingCredit' && s.investorCredit.length > 1) return { own: 'All home loans', name: 'Investors', points: toPoints(s.investorCredit) };
  if (look.key === 'investorCredit' && s.housingCredit.length > 1) return { own: 'Investors', name: 'All home loans', points: toPoints(s.housingCredit) };
  return null;
}

function alsoOf(look: Look, judged: DatedValue[], s: CycleSigns): SignView['also'] {
  if (look.kind === 'jobs') {
    return {
      title: 'The Sahm rule',
      text: `How far the 3-month average rate has risen above its lowest in the previous year, in points. A rise of ${SAHM_LINE} has marked US recessions, the data the rule was built on.`,
      points: toPoints(judged),
      value: 'decimal2',
      tick: 'plain',
    };
  }
  if (look.kind === 'land' && s.landShare.length > 1) {
    return {
      title: 'Land’s share of what homes are worth',
      text: 'It climbs in a land boom, when land prices rise faster than the buildings’ value. It rose from 55.1% in 1993 to 68.9% in 2007, then fell to 65.9% by 2009 as land values dropped. It reached 75.0% in 2022, then slipped to 72.8% in 2023.',
      points: toPoints(s.landShare),
      value: 'percent1',
      tick: 'percent',
    };
  }
  return null;
}

/** The lowest reading in the year before the latest, and the later if it came twice. */
function lowOfYear(rows: readonly DatedValue[]): DatedValue {
  const latest = rows[rows.length - 1];
  const from = `${Number(latest.date.slice(0, 4)) - 1}${latest.date.slice(4)}`;
  return rows.filter((p) => p.date >= from).reduce((lo, p) => (p.value <= lo.value ? p : lo));
}

const DATE = /(?:\b(\d{1,2}) )?\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) (\d{4})\b/g;

/** Keeps each date in a sentence on one line: "Nov 2017", "5 Jun 2007", "2022–24". */
export const keepDates = (text: string) =>
  text.replace(DATE, (date) => date.replaceAll(' ', '\u00a0')).replace(/(\d{4})–(\d{2})/g, '$1–\u2060$2');

const month = (iso: string) => keepDates(fmtMonth(iso));

/** What a sign is doing. It says the same thing the rule measured, so the words, the
 *  light and the coloured part of the line can't tell three stories. */
function saysOf(look: Look, rows: DatedValue[], j: Judged): string {
  const show = (v: number) => showValue(look.value, v);
  const latest = rows[rows.length - 1];
  const now = latest.value;
  const off = j.state === 'not';
  switch (look.kind) {
    case 'price':
      if (j.from === latest) return 'At its highest in ten years';
      if (j.by < 1) return 'Within 1% of its highest in ten years';
      return j.low ? `${j.by}% below ${month(j.from.date)}, but recovering` : `Down ${j.by}% since ${month(j.from.date)}`;
    case 'loans':
      if (j.low) return `Growth picking up, from ${show(j.low.value)} to ${show(now)}`;
      if (!off) return `Growth down from ${show(j.from.value)} to ${show(now)} since ${month(j.from.date)}`;
      return j.by <= 0 ? `Growth at a two-year high, ${show(now)}` : `Growing ${show(now)} a year`;
    case 'rates':
      if (Math.abs(j.by) < LINES.rates.partly) return `Little changed in a year, at ${show(now)}`;
      return `${j.by > 0 ? 'Up' : 'Down'} from ${show(j.from.value)} to ${show(now)} in a year`;
    case 'curve':
      if (!j.by) return 'Long-term and short-term rates are level';
      return `Long-term rates ${j.state === 'partly' ? 'only ' : ''}${Math.abs(j.by).toFixed(2)} points ${j.by < 0 ? 'below' : 'above'} short-term`;
    case 'land':
      return `${!j.by ? 'No change' : `${j.by < 0 ? 'Down' : off ? 'Up' : 'Up only'} ${Math.abs(j.by).toFixed(1)}%`} in the year to ${showDate('june', latest.date)}`;
    case 'jobs': {
      if (!off) {
        const low = lowOfYear(rows);
        // The rule goes by averages, so one good month can be back at the low.
        if (show(low.value) === show(now)) return `Its 3-month average is ${j.by.toFixed(2)} points off its low`;
        return `Up from ${show(low.value)} to ${show(now)} since ${month(low.date)}`;
      }
      const year = pastYear(rows, 0.2);
      return year ? `${sentenceCase(year.dir)} from ${show(year.from.value)} to ${show(now)} since ${month(year.from.date)}` : `Steady at ${show(now)}`;
    }
  }
}

function factsOf(look: Look, rows: DatedValue[], j: Judged, s: CycleSigns): SignView['facts'] {
  const at = (p: DatedValue): [string, string] => [showValue(look.value, p.value), showDate(look.date, p.date)];
  const most = (up: boolean) => rows.reduce((a, p) => ((up ? p.value > a.value : p.value < a.value) ? p : a));
  const record: SignView['facts'][number] = ['Record', ...at(most(true))];
  // XHB is drawn as month-ends, but its file has every day.
  const every = look.key === 'xhb' ? s.xhb : rows;
  const yearAgo: SignView['facts'][number] = ['A year earlier', ...at(every[nearest(toPoints(every), dayOf(every[every.length - 1].date) - 365)])];

  switch (look.kind) {
    case 'price':
    case 'loans': {
      const recent: SignView['facts'][number] = [look.kind === 'price' ? 'Highest in ten years' : 'Highest in two years', ...at(j.from)];
      return [...(j.from.date === most(true).date ? [record] : [recent, record]), ...(j.low ? [['Lowest since', ...at(j.low)] as [string, string, string]] : []), yearAgo];
    }
    case 'rates':
      return [record, yearAgo];
    case 'curve':
      return [['Deepest', ...at(most(false))], yearAgo];
    case 'land':
      return [record, yearAgo, ['In a year', `${fmtSigned(j.by)}%`, `to ${showDate(look.date, rows[rows.length - 1].date)}`]];
    case 'jobs':
      return [
        ['Sahm reading', showValue('decimal2', j.by), `${SAHM_LINE} or more marks a downturn`],
        ['Lowest in a year', ...at(lowOfYear(rows))],
      ];
  }
}

/** Every sign, in the page's order. */
export function signViews(s: CycleSigns, saved: readonly AbsSign[] = []): SignView[] {
  return LOOKS.map((look) => {
    const rows = readingsOf(look, s);
    const judged = look.kind === 'jobs' ? sahmRule(rows) : rows;
    const j = rows.length > 1 ? judge(look.kind, judged) : null;
    if (!j) {
      return { ...look, points: [], reading: 'No reading', when: '', state: null, tone: 'steel', says: 'Not read today', turned: null, judged: [], beside: null, facts: [], changes: [], also: null, saved: false, remark: null };
    }
    const latest = rows[rows.length - 1];
    let when = showDate(look.date, latest.date);
    let remark: string | null = null;
    if (look.key === 'usCurve') {
      const day = s.usCurveDaily[s.usCurveDaily.length - 1];
      if (day) when = `average to ${showDate('day', day.date)}`;
    }
    if (look.key === 'bills' && s.billsLeftOut.length) {
      remark = `Left out: ${s.billsLeftOut.map((p) => fmtMonth(p.date)).join(', ')}, which the table shows as 0.00 between two months above 1%. That’s a placeholder, not a rate.`;
    }
    return {
      ...look,
      points: toPoints(rows),
      reading: showValue(look.value, latest.value),
      when,
      state: j.state,
      tone: STATES[j.state].tone,
      says: saysOf(look, rows, j),
      turned: j.state === 'not' ? null : dayOf((look.kind === 'jobs' ? lowOfYear(rows) : j.from).date),
      judged,
      beside: besideOf(look, s),
      facts: factsOf(look, rows, j, s),
      changes: look.kind === 'land' ? toPoints(changeOnPrevious(rows)) : [],
      also: alsoOf(look, judged, s),
      saved: look.abs?.some((k) => saved.includes(k)) ?? false,
      remark,
    };
  });
}

/** When a sign turned around the 2008 peak: its first and last day, and the same in words. */
export function lastTimeOf({ lastTime: { from, to } }: Pick<Look, 'lastTime'>): { from: number; to: number; says: string } {
  const says = to ? `${month(from)} to\u00a0${month(to)}` : month(from);
  return { from: dayOf(from), to: dayOf(to ?? from), says };
}

/** When a step began and ended last time, from its signs' own dates. */
export function stepSpan(views: ReadonlyArray<Pick<Look, 'lastTime'>>): { from: number; to: number } {
  const days = views.map(lastTimeOf);
  return { from: Math.min(...days.map((d) => d.from)), to: Math.max(...days.map((d) => d.to)) };
}

/** The middle of the last peak, 2007–08. */
const LAST_PEAK = (PEAK_YEARS[PEAK_YEARS.length - 1].from + PEAK_YEARS[PEAK_YEARS.length - 1].to) / 2;

/** How many years after the last peak a step's middle came; before it is negative. */
export function stepFromPeak(views: ReadonlyArray<Pick<Look, 'lastTime'>>): number {
  const { from, to } = stepSpan(views);
  return ((from + to) / 2 - LAST_PEAK) / 365.25;
}

// ---------- the page's own sentences ----------

/** How many signs are in each state, and how many could be read. */
export function countStates(views: readonly SignView[]): Record<SignState | 'read' | 'unread', number> {
  const count = (state: SignState | null) => views.filter((v) => v.state === state).length;
  const unread = count(null);
  return { showing: count('showing'), partly: count('partly'), not: count('not'), read: views.length - unread, unread };
}

/** The answer, first: "8 of 14 signs of a cycle's end are showing". */
export function signsTitle(views: readonly SignView[]): string {
  const { showing, read } = countStates(views);
  if (!read) return 'None of the signs could be read today';
  if (!showing) return `None of the ${read} signs of a cycle’s end is showing`;
  if (showing === read) return `All ${read} signs of a cycle’s end are showing`;
  return `${showing} of ${read} signs of a cycle’s end ${showing === 1 ? 'is' : 'are'} showing`;
}

/** "A year ago, one was showing." */
export function yearAgoSays(all: readonly Tally[]): string | null {
  const [now, then] = [all[all.length - 1], all[all.length - 13]];
  if (!now || !then) return null;
  if (then.showing === now.showing) return 'It was the same a year ago.';
  return `A year ago, ${then.showing ? countWord(then.showing) : 'none'} ${then.showing === 1 ? 'was' : 'were'} showing.`;
}

/** The years a stretch covers: 2020, 2022–24, 1999–2001. */
export function stretchYears({ from, to }: { from: string; to: string }): string {
  const [a, b] = [Number(from.slice(0, 4)), Number(to.slice(0, 4))];
  if (a === b) return String(a);
  return keepDates(Math.floor(a / 100) === Math.floor(b / 100) ? yearSpan(a, b) : `${a}–${b}`);
}

/** Past this share of all months, there's no sense in listing them. */
const COMMON = 1 / 3;

/** "Has it been this high before?", answered from the figures. A high count comes with a
 *  cycle's end, but it has come at other times too, and the page has to say so. */
export function beforeSays(all: readonly Tally[]): string {
  const now = all[all.length - 1];
  if (!now) return 'There aren’t enough figures today to say.';
  const since = all[0].date.slice(0, 4);
  const past = all.slice(0, -1);
  const high = past.filter((t) => share(t) >= share(now) - 1e-9).length;
  if (!high) return `No. This is the most since ${since}, as far back as these figures go.`;
  if (high / past.length > COMMON) return `Often: in ${Math.round((high / past.length) * 100)}% of months since ${since}.`;

  const times = timesAsHigh(all);
  const names = (atEnd: boolean) => joinNames(times.filter((t) => (t.at === 'end') === atEnd).map(stretchYears));
  const [ends, others] = [names(true), names(false)];
  if (!ends && !others) return 'Not before this stretch.';
  if (!ends) return `Yes, but not at the end of a cycle: in ${others}.`;
  const peaks = peaksCovered(all).length;
  const found = times.filter((t) => t.at === 'end').length;
  const which = found >= peaks && peaks > 1 ? `around each of the last ${countWord(peaks)} cycle ends` : 'around the end of a cycle';
  return others ? `Yes, ${which}, in ${ends}. But also in ${others}, so a high count isn’t proof of an end.` : `Yes, ${which}, in ${ends}, and at no other time since ${since}.`;
}

/** 1 → "a point", 0.5 → "half a point", 0.25 → "a quarter of a point". */
function pointsWord(v: number): string {
  return { 1: 'a point', 0.5: 'half a point', 0.25: 'a quarter of a point' }[v] ?? `${v} points`;
}

/** Each rule in words, made from the same numbers the rules use. */
export const RULE_WORDS: Record<Kind, { what: string; showing: string; partly: string }> = {
  price: {
    what: 'Building, shares, metals and oil',
    showing: `it’s ${LINES.price.showing}% or more below its highest in ten years`,
    partly: `it’s ${LINES.price.partly}% to ${LINES.price.showing}% below, or further down but ${LINES.price.recovered}% up from its low`,
  },
  loans: {
    what: 'Loans',
    showing: `yearly growth is ${pointsWord(LINES.loans.showing)} or more below its highest in two years`,
    partly: `it’s ${pointsWord(LINES.loans.partly)} below, or further down but ${pointsWord(LINES.loans.recovered)} up from its low`,
  },
  rates: {
    what: 'Interest rates',
    showing: `they’re up ${pointsWord(LINES.rates.showing)} or more in a year`,
    partly: `they’re up ${pointsWord(LINES.rates.partly)}`,
  },
  curve: {
    what: 'Yield curves',
    showing: 'long-term rates are below short-term ones',
    partly: `they’re less than ${pointsWord(LINES.curve.partly)} above`,
  },
  land: {
    what: 'Land values',
    showing: 'all land is worth less than a year earlier',
    partly: `it’s up by less than ${LINES.land.partly}%`,
  },
  jobs: {
    what: 'Unemployment',
    showing: `its 3-month average is ${pointsWord(LINES.jobs.showing)} or more above its lowest in a year, the Sahm rule`,
    partly: `it’s ${pointsWord(LINES.jobs.partly)} above`,
  },
};
