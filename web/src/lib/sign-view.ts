// The late-cycle signs as the Cycle page shows them: each one's reading, where it
// stands, what it means and what it did last time. The figures come from
// cycle-signs.ts, and the research behind every claim is in obsidian-vault/
// "Research 2026-12-23 (Cycle leading indicators).md".
//
// Facts, not forecasts: a sign says what its data shows, with a date and a source.
// Display only, so nothing here reaches the market score.

import { dayOf, nearest, toPoints, type Point } from './chart';
import {
  CYCLE_FROM,
  SERIES_IDS,
  SOURCE_PAGES,
  changeOnPrevious,
  gapBelow,
  highSince,
  monthlyWithExtremes,
  pastYear,
  sahmRule,
  type AbsSign,
  type CycleSigns,
} from './cycle-signs';
import { countWord, fmtMonth, fmtSigned, sentenceCase } from './format';
import { showDate, showValue, type DateFormat, type ValueFormat } from './formats';
import type { DatedValue } from './location-facts';
import type { Crossing, Tone } from './theme';

export const SIGN_GROUPS = ['Building', 'Credit and rates', 'Commodities', 'Land and jobs'] as const;
type Group = (typeof SIGN_GROUPS)[number];

/** Text with links in it: a plain string, or [words, address]. */
export type Linked = ReadonlyArray<string | readonly [text: string, href: string]>;

interface Look {
  key: string;
  name: string;
  /** For a tile half a phone wide. */
  short?: string;
  group: Group;
  /** What the figure counts: "a month", "growth over a year". */
  unit: string;
  value: ValueFormat;
  tick: ValueFormat;
  date: DateFormat;
  about: string;
  last: string;
  /** Who to name, and what of theirs, when it can't be read. */
  publisher: string;
  file: string;
  source: Linked;
  /** Decades of prices, drawn so that equal steps are equal percentages. */
  log?: boolean;
  /** Counts towards the order of tops. */
  tops?: boolean;
  /** How its fall from a high is measured: percent for levels, points for rates. */
  gap?: 'pct' | 'pts';
  /** The value that matters, if there is one: zero for a yield curve. */
  crossed?: Crossing;
  /** Which of the ABS's spreadsheets it's drawn from. */
  abs?: readonly AbsSign[];
}

/** At or above this, the Sahm rule says a downturn has started. */
export const SAHM_LINE = 0.5;

const MID_CYCLE_NOTE = 'Big tops also came around the 1981 mid-cycle, so on their own they don’t mark the end.';

const LOOKS: readonly Look[] = [
  {
    key: 'approvals',
    name: 'Dwelling approvals',
    short: 'Approvals',
    group: 'Building',
    unit: 'a month',
    value: 'count',
    tick: 'thousands',
    date: 'month',
    about: 'Building follows land prices up, and turns down before the bust. These are homes approved in Australia each month, seasonally adjusted.',
    last: 'Approvals peaked in Aug 1988, ahead of the 1990 bust, and in Oct 2002, four or five years before the 2008 top. Their other main peaks were May 1994, Nov 2017 (the record) and Mar 2021.',
    publisher: 'The ABS',
    file: 'approvals spreadsheet',
    source: [['ABS, Building Approvals', SOURCE_PAGES.approvals], `, Table 6 (${SERIES_IDS.approvals}).`],
    tops: true,
    gap: 'pct',
    abs: ['approvals'],
  },
  {
    key: 'commenced',
    name: 'Dwellings commenced',
    short: 'Commenced',
    group: 'Building',
    unit: 'a quarter',
    value: 'count',
    tick: 'thousands',
    date: 'quarter',
    about: 'The same cycle, counted as work starts. New houses go back to 1955, so they show the 1970s and 1980s peaks too.',
    last: 'New houses started peaked in the Jun quarter of 1973 and the Dec quarter of 1988, ahead of the 1974 and 1990 busts, and in the Sep quarter of 2002, four or five years before 2008.',
    publisher: 'The ABS',
    file: 'building activity spreadsheet',
    source: [['ABS, Building Activity', SOURCE_PAGES.activity], `, Table 33 (${SERIES_IDS.commenced}, ${SERIES_IDS.houses}). New houses aren’t seasonally adjusted.`],
    tops: true,
    gap: 'pct',
    abs: ['commenced', 'houses'],
  },
  {
    key: 'xhb',
    name: 'US builders’ shares',
    short: 'US builders',
    group: 'Building',
    unit: 'a unit of the XHB fund, US$',
    value: 'usd2',
    tick: 'usd',
    date: 'day',
    about: 'Builders’ shares turn early: last time they topped first. This is a US fund, as no free feed of Australian builders’ shares was found.',
    last: 'US home builders’ shares topped in Jul 2005, a year before US house prices. XHB itself began in Feb 2006 at $51.12, after that top, and was 84% lower by Mar 2009.',
    publisher: 'State Street',
    file: 'XHB price history',
    source: [['State Street Global Advisors, XHB daily NAV history', SOURCE_PAGES.xhb], ' (a spreadsheet). Drawn as month-end readings, plus its highest and lowest days.'],
    tops: true,
    gap: 'pct',
  },
  {
    key: 'housingCredit',
    name: 'Housing credit',
    group: 'Credit and rates',
    unit: 'growth over a year',
    value: 'percent1',
    tick: 'percent',
    date: 'month',
    about: 'In Anderson’s account, credit and land prices feed each other: they grow together and shrink together.',
    last: 'Housing credit growth peaked at 23.2% in May 1989, ahead of the 1990 bust, and at 21.9% in Mar 2004, four years before the 2008 top, as building did.',
    publisher: 'The RBA',
    file: 'credit table, D1',
    source: [['RBA, Growth in Selected Financial Aggregates', SOURCE_PAGES.rbaCredit], `, table D1 (${SERIES_IDS.housingCredit}, ${SERIES_IDS.investorCredit}).`],
    tops: true,
    gap: 'pts',
  },
  {
    key: 'investorCredit',
    name: 'Investor credit',
    group: 'Credit and rates',
    unit: 'growth over a year',
    value: 'percent1',
    tick: 'percent',
    date: 'month',
    about: 'Lending to investors is part of housing credit, and it has swung harder than the whole.',
    last: 'Investor credit growth peaked at 31.3% in Feb 2004, a month before housing credit and four years before the 2008 top.',
    publisher: 'The RBA',
    file: 'credit table, D1',
    source: [['RBA, Growth in Selected Financial Aggregates', SOURCE_PAGES.rbaCredit], `, table D1 (${SERIES_IDS.investorCredit}, ${SERIES_IDS.housingCredit}).`],
    tops: true,
    gap: 'pts',
  },
  {
    key: 'auCurve',
    name: 'Australia’s yield curve',
    short: 'Australian curve',
    group: 'Credit and rates',
    unit: '10-year bond less 90-day bills',
    value: 'gap2',
    tick: 'gap',
    date: 'month',
    about:
      'The yield curve is long-term less short-term interest rates. It’s inverted, below zero, when long-term rates fall below short-term ones. Patel says that happens before the downturn, while other signs still look good.',
    last: 'Australia’s curve was inverted from Sep 1973 to Dec 1974, Jun 1988 to Aug 1990 and Sep 2004 to Oct 2008: at each of the last three peaks. But it also inverted with no peak, in 1970–71, 1977–78, 1980–83, 1985–87, 2000–01, 2011–12 and 2023–24, and for a month or two in other years, so here it raises many false alarms.',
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
    crossed: { at: 0, side: 'below' },
  },
  {
    key: 'usCurve',
    name: 'US yield curve',
    short: 'US curve',
    group: 'Credit and rates',
    unit: '10-year less 2-year Treasury',
    value: 'gap2',
    tick: 'gap',
    date: 'month',
    about: 'The same sign in the United States, and the version most people watch. It’s inverted, below zero, when the 10-year yield falls below the 2-year.',
    last: 'The 10-year yield first fell below the 2-year on 27 Dec 2005 and was last below it on 5 Jun 2007, months before shares peaked in Oct 2007.',
    publisher: 'The US Treasury',
    file: 'yield tables',
    source: [['US Treasury, daily par yield curve', SOURCE_PAGES.treasury], '. Drawn as monthly averages.'],
    crossed: { at: 0, side: 'below' },
  },
  {
    key: 'bills',
    name: '90-day bank bills',
    short: 'Bank bills',
    group: 'Credit and rates',
    unit: 'the month’s average',
    value: 'percent2',
    tick: 'percent',
    date: 'month',
    about: 'Rates tend to rise into a peak: Cashmore finds that every Australian cycle since the war ended with rates rising hard.',
    last: 'Bills reached 21.75% in May 1974, 18.37% in Jun 1989 and 7.90% in Mar 2008, each close to a peak. This uses bank bills because the cash rate target, on Home, only starts in 1990.',
    publisher: 'The RBA',
    file: 'money market table, F1.1',
    source: [['RBA, Interest Rates and Yields: Money Market', SOURCE_PAGES.rbaMoneyMarket], `, table F1.1 (${SERIES_IDS.bills}, which the RBA credits to the ASX).`],
  },
  {
    key: 'copper',
    name: 'Copper',
    group: 'Commodities',
    unit: 'US$ a tonne',
    value: 'usd',
    tick: 'usd',
    date: 'month',
    about: `Commodities topped last in 2008, months after shares. ${MID_CYCLE_NOTE}`,
    last: 'Copper topped in Apr 1974, Dec 1988 and Apr 2008, each near a land peak, and in Feb 1980, around the mid-cycle. In 2008 that was six months after US shares.',
    publisher: 'The World Bank',
    file: 'price file, the Pink Sheet',
    source: [['World Bank, Commodity Price Data (the Pink Sheet)', SOURCE_PAGES.worldBank], ', monthly average prices.'],
    log: true,
    tops: true,
    gap: 'pct',
  },
  {
    key: 'gold',
    name: 'Gold',
    group: 'Commodities',
    unit: 'US$ a troy ounce',
    value: 'usd',
    tick: 'usd',
    date: 'month',
    about: `Commodities topped last in 2008, months after shares. ${MID_CYCLE_NOTE}`,
    last: 'Gold topped in Dec 1974, Dec 1987 and Mar 2008, each near a land peak, and in Jan 1980, around the mid-cycle. In 2008 that was five months after US shares.',
    publisher: 'The World Bank',
    file: 'price file, the Pink Sheet',
    source: [['World Bank, Commodity Price Data (the Pink Sheet)', SOURCE_PAGES.worldBank], ', monthly average prices.'],
    log: true,
    tops: true,
    gap: 'pct',
  },
  {
    key: 'silver',
    name: 'Silver',
    group: 'Commodities',
    unit: 'US$ a troy ounce',
    value: 'usd2',
    tick: 'usd',
    date: 'month',
    about: `Commodities topped last in 2008, months after shares. ${MID_CYCLE_NOTE}`,
    last: 'Silver topped in Feb 1974, May 1987 and Mar 2008, each near a land peak, and in Jan 1980, around the mid-cycle. In 2008 that was five months after US shares.',
    publisher: 'The World Bank',
    file: 'price file, the Pink Sheet',
    source: [['World Bank, Commodity Price Data (the Pink Sheet)', SOURCE_PAGES.worldBank], ', monthly average prices.'],
    log: true,
    tops: true,
    gap: 'pct',
  },
  {
    key: 'brent',
    name: 'Oil',
    group: 'Commodities',
    unit: 'US$ a barrel of Brent',
    value: 'usd2',
    tick: 'usd',
    date: 'month',
    about: `Commodities topped last in 2008, months after shares, and oil was the last of them. ${MID_CYCLE_NOTE}`,
    last: 'Oil topped in Jan 1974, Oct 1990 and Jul 2008, each near a land peak, and in Nov 1979, around the mid-cycle. The Jul 2008 price, $133.90 a barrel, is still the record. It came nine months after US shares.',
    publisher: 'The World Bank',
    file: 'price file, the Pink Sheet',
    source: [['World Bank, Commodity Price Data (the Pink Sheet)', SOURCE_PAGES.worldBank], ', monthly average prices.'],
    log: true,
    tops: true,
    gap: 'pct',
  },
  {
    key: 'landValue',
    name: 'Value of all land',
    short: 'Land value',
    group: 'Land and jobs',
    unit: 'all land in Australia',
    value: 'trillions',
    tick: 'trillions',
    date: 'june',
    about:
      'This is the heart of Anderson’s theory: land prices peak first and drive everything else. But the figures are yearly and come out about five months later, so they confirm a peak a year or more late.',
    last: 'Land values fell 2.6% in the year to June 2009, to $3,284 billion, a year after the 2008 top. After the 1989 peak they fell in 1991 and 1992, by 0.9% and 1.2%. They also fell in 2011, 2012 and 2019, between peaks, so a fall on its own doesn’t mark the end.',
    publisher: 'The ABS',
    file: 'national balance sheet',
    source: [['ABS, Australian System of National Accounts', SOURCE_PAGES.asna], `, Table 10 (${SERIES_IDS.land}), at 30 June each year in that year’s prices.`],
    abs: ['landValue'],
  },
  {
    key: 'landShare',
    name: 'Land’s share of homes',
    short: 'Land’s share',
    group: 'Land and jobs',
    unit: 'of what households’ homes are worth',
    value: 'percent1',
    tick: 'percent',
    date: 'june',
    about:
      'How much of what homes are worth is the land under them rather than the buildings. It climbs in a land boom, when land prices rise faster than the buildings’ value.',
    last: 'Land’s share rose from 55.1% in 1993 to 68.9% in 2007, then fell to 65.9% by 2009 as land values dropped. It reached 75.0% in 2022, then slipped to 72.8% in 2023.',
    publisher: 'The ABS',
    file: 'household balance sheet',
    source: [
      ['ABS, Australian System of National Accounts', SOURCE_PAGES.asna],
      `, Table 41 (${SERIES_IDS.householdLand}, ${SERIES_IDS.householdDwellings}), at 30 June: land as a share of land and dwellings.`,
    ],
    gap: 'pts',
    abs: ['landShare'],
  },
  {
    key: 'sahm',
    name: 'Sahm rule',
    group: 'Land and jobs',
    unit: 'points, worked out from unemployment',
    value: 'decimal2',
    tick: 'plain',
    date: 'month',
    about:
      'Confirms a downturn once it has started; doesn’t predict one. It’s how far the 3-month average unemployment rate has risen above its lowest in the previous year. A rise of 0.5 points has marked US recessions, the data the rule was built on.',
    last: 'In Australia the reading passed 0.5 in 1982–83, 1990–93, 2001–02, 2009–10 and 2020–21: after the 1989 peak and the 2008 top, and in the recessions and slowdowns between. It also crossed briefly, for a month or three, in 1986, 1987, 2013 and 2014. These figures use today’s revised data; worked out from the figures as first published, they can differ.',
    crossed: { at: SAHM_LINE, side: 'above' },
    publisher: 'The ABS',
    file: 'labour force spreadsheet',
    source: [['ABS, Labour Force, Australia', SOURCE_PAGES.labourForce], `, Table 1 (${SERIES_IDS.unemployment}, seasonally adjusted). The reading is worked out here from the monthly rate.`],
    abs: ['unemployment'],
  },
];

export interface SignView extends Look {
  /** Every reading, oldest first. Empty when its file couldn't be read. */
  points: Point[];
  reading: string;
  when: string;
  /** Where it stands: the dot's colour, the words beside it, and the rest. */
  tone: Tone;
  stands: string;
  standsMore?: string;
  /** Its highest point since 2009, once it has come off it. */
  high: Point | null;
  /** A second line for the panel, with both lines' names. */
  beside: { name: string; points: Point[]; own: string } | null;
  /** Small boxes for the panel: label, value, and a date or a comparison. */
  facts: Array<[label: string, value: string, note?: string]>;
  /** Yearly changes in percent, for the value of all land. */
  changes: Point[];
  /** Drawn today from the saved copy of the ABS's figures, not its website. */
  saved: boolean;
  /** Something about the data worth saying under the graph. */
  remark: string | null;
}

export const isCurve = (look: Look) => look.crossed?.side === 'below';

/** Which series each sign is drawn from. */
function readingsOf(look: Look, s: CycleSigns): DatedValue[] {
  if (look.key === 'sahm') return sahmRule(s.unemployment);
  if (look.key === 'xhb') return monthlyWithExtremes(s.xhb);
  return s[look.key as keyof CycleSigns];
}

function besideOf(look: Look, s: CycleSigns): SignView['beside'] {
  if (look.key === 'commenced' && s.houses.length > 1) return { own: 'All dwellings', name: 'New houses', points: toPoints(s.houses) };
  if (look.key === 'housingCredit' && s.investorCredit.length > 1) return { own: 'All housing credit', name: 'Investors', points: toPoints(s.investorCredit) };
  if (look.key === 'investorCredit' && s.housingCredit.length > 1) return { own: 'Investors', name: 'All housing credit', points: toPoints(s.housingCredit) };
  return null;
}

function factsOf(look: Look, rows: DatedValue[], s: CycleSigns): SignView['facts'] {
  const show = (v: number) => showValue(look.value, v);
  const at = (p: DatedValue): [string, string] => [show(p.value), showDate(look.date, p.date)];
  const facts: SignView['facts'] = [];
  const highest = (from: string) => highSince(rows, from)?.high;
  const record = highest('1900-01-01')!;
  const recent = highest(CYCLE_FROM);

  if (look.key === 'sahm') {
    const rates = s.unemployment;
    const year = pastYear(rates, 0.2);
    const rate = rates[rates.length - 1];
    facts.push(['Unemployment', `${rate.value.toFixed(1)}%`, fmtMonth(rate.date)]);
    facts.push(year ? [`${sentenceCase(year.dir)} from`, `${year.from.value.toFixed(1)}%`, fmtMonth(year.from.date)] : ['Over the year', 'Little change']);
    facts.push(['Recession line', String(SAHM_LINE), 'or more']);
    return facts;
  }
  if (isCurve(look)) {
    const deepest = rows.reduce((lo, p) => (p.value < lo.value ? p : lo));
    facts.push(['Deepest', ...at(deepest)]);
  } else if (look.gap && recent && recent.date !== record.date) {
    facts.push(['High this cycle', ...at(recent)], ['Record', ...at(record)]);
  } else {
    facts.push(['Record', ...at(record)]);
  }
  if (look.key === 'landValue') {
    const change = changeOnPrevious(rows).pop();
    if (change) facts.push(['In a year', `${fmtSigned(change.value)}%`, `to ${showDate(look.date, change.date)}`]);
  } else {
    // XHB is drawn as month-ends, but its file has every day.
    const every = look.key === 'xhb' ? s.xhb : rows;
    const yearBefore = dayOf(every[every.length - 1].date) - 365;
    facts.push(['A year earlier', ...at(every[nearest(toPoints(every), yearBefore)])]);
  }
  return facts;
}

/** Where a sign stands today, in a few words and one colour. Orange means it has
 *  come off its high; red, that a line that matters has been crossed. */
function standing(look: Look, rows: DatedValue[]): Pick<SignView, 'tone' | 'stands' | 'standsMore' | 'high'> {
  const latest = rows[rows.length - 1];
  if (look.key === 'sahm') {
    const side = latest.value > SAHM_LINE ? 'Above' : latest.value === SAHM_LINE ? 'At' : 'Below';
    return { tone: side === 'Below' ? 'steel' : 'danger', stands: `${side} ${SAHM_LINE}`, high: null };
  }
  if (isCurve(look)) {
    const inverted = latest.value < 0;
    return { tone: inverted ? 'danger' : 'steel', stands: inverted ? 'Inverted' : 'Not inverted', high: null };
  }
  if (look.gap) {
    const h = highSince(rows, CYCLE_FROM);
    const gap = h && gapBelow(h.high.value, h.latest.value, look.gap);
    if (!h || !gap) return { tone: 'steel', stands: 'At its high', high: null };
    return { tone: 'reduce', stands: gap.replace(' pts', ' points'), standsMore: 'from its high', high: [dayOf(h.high.date), h.high.value] };
  }
  if (look.key === 'landValue') {
    const falling = (changeOnPrevious(rows).pop()?.value ?? 0) < 0;
    return { tone: falling ? 'reduce' : 'steel', stands: falling ? 'Falling' : 'Still rising', high: null };
  }
  const year = pastYear(rows, 0.2);
  return { tone: 'steel', stands: !year ? 'Steady' : year.dir === 'up' ? 'Rising' : 'Falling', high: null };
}

/** Every sign, in the page's order. */
export function signViews(s: CycleSigns, saved: readonly AbsSign[] = []): SignView[] {
  return LOOKS.map((look) => {
    const rows = readingsOf(look, s);
    if (rows.length < 2) {
      return { ...look, points: [], reading: 'No reading', when: '', tone: 'steel', stands: 'Not read today', high: null, beside: null, facts: [], changes: [], saved: false, remark: null };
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
      ...standing(look, rows),
      points: toPoints(rows),
      reading: showValue(look.value, latest.value),
      when,
      beside: besideOf(look, s),
      facts: factsOf(look, rows, s),
      changes: look.key === 'landValue' ? toPoints(changeOnPrevious(rows)) : [],
      saved: look.abs?.some((k) => saved.includes(k)) ?? false,
      remark,
    };
  });
}

/** The signs that make up the order of tops, earliest top first. Signs still at
 *  their highs come last, and unread ones after that. */
export function orderOfTops(views: SignView[]): SignView[] {
  const place = (v: SignView) => (v.high ? v.high[0] : v.points.length ? Number.MAX_SAFE_INTEGER - 1 : Number.MAX_SAFE_INTEGER);
  return views.filter((v) => v.tops).sort((a, b) => place(a) - place(b));
}

export function topsTitle(tops: SignView[]): string {
  const known = tops.filter((v) => v.points.length);
  const off = known.filter((v) => v.high).length;
  if (!known.length) return 'None of the signs could be read today';
  if (!off) return known.length === 1 ? 'The one sign we could read is at its high' : `All ${countWord(known.length)} are still at their highs`;
  if (off === known.length) return off === 1 ? 'The one sign we could read has come off its high' : `All ${countWord(off)} have come off their highs`;
  return `${sentenceCase(countWord(off))} of ${countWord(known.length)} ${off === 1 ? 'has' : 'have'} come off ${off === 1 ? 'its high' : 'their highs'}`;
}

/** Whether every building sign topped before any commodity did, as in 2005–08. */
export function buildingWentFirst(tops: SignView[]): boolean {
  const days = (group: Group) => tops.filter((v) => v.group === group).map((v) => v.high?.[0]);
  const [building, commodities] = [days('Building'), days('Commodities')];
  if (!building.length || !commodities.length || [...building, ...commodities].some((d) => d === undefined)) return false;
  return Math.max(...(building as number[])) < Math.min(...(commodities as number[]));
}
