// What Home shows for each indicator: its reading, its status, its target and what
// it does to the score. The numbers come from the config and the engine's own
// breakdown, so a changed threshold changes the page by itself. Only the wording
// and the choice of format live here. Display only: nothing feeds back into the
// score.

import type { SiteData } from './data';
import { toPoints, type Point, type Range } from './chart';
import { fmtDate } from './format';
import { showDate, showValue, type DateFormat, type ValueFormat } from './formats';
import { INDICATORS_CONFIG, type IndicatorConfig } from './scoring/config';
import {
  getIndicatorTrend,
  getWindowContext,
  windowContradictsTrend,
  type DataPoint,
  type IndicatorScore,
  type ScoreV3Result,
} from './scoring/engine';
import {
  indicatorLabel,
  indicatorTargetText,
  readingStatus,
  targetBand,
  warningLine,
  type ReadingStatus,
  type WarningLine,
} from './scoring/ui-helpers';
import { buildScore, makeUpOf } from './score-build';

export interface IndicatorLook {
  /** A shorter name, for a tile two to a row on a phone. */
  short?: string;
  /** What it measures and why it matters, for someone new to it. */
  about: string;
  source: string;
  value: ValueFormat;
  tick: ValueFormat;
  date: DateFormat;
  /** Holds each value until the next change. */
  step?: boolean;
}

const LOOKS: Record<string, IndicatorLook> = {
  interest_rate: {
    about: 'What the Reserve Bank charges banks overnight. When it rises, loans cost more and buyers can borrow less.',
    source: 'Reserve Bank of Australia',
    value: 'percent2',
    tick: 'percent',
    date: 'day',
    step: true,
  },
  household_debt_gdp: {
    about: 'What households owe, as a share of what the whole economy earns in a year. High debt leaves less room when rates rise.',
    source: 'Bank for International Settlements',
    value: 'percent1',
    tick: 'percent',
    date: 'quarter',
  },
  rental_vacancy_rate: {
    about: 'The share of rentals sitting empty. When few are, renters compete for homes, which holds rents up.',
    source: 'SQM Research',
    value: 'percent2',
    tick: 'percent',
    date: 'month',
  },
  building_approvals: {
    short: 'Approvals',
    about: 'New homes approved, as a yearly rate worked out from the last 12 months.',
    source: 'Australian Bureau of Statistics',
    value: 'count',
    tick: 'thousands',
    date: 'month',
  },
  mortgage_stress_rate: {
    about: 'The share of mortgage holders Roy Morgan counts as at risk.',
    source: 'Roy Morgan',
    value: 'percent1',
    tick: 'percent',
    date: 'month',
  },
  unemployment_rate: {
    about: 'The share of the workforce looking for a job. It tends to rise late, once a downturn has started.',
    source: 'Australian Bureau of Statistics',
    value: 'percent1',
    tick: 'percent',
    date: 'month',
  },
  auction_clearance_rate: {
    short: 'Auctions',
    about: 'The share of auctions that end in a sale. A low share means buyers are holding back.',
    source: 'Cotality until October 2026, then PropertyUpdate’s weekly report',
    value: 'percent0',
    tick: 'percent',
    date: 'week',
  },
  credit_growth: {
    about: 'How much housing lending grew over the month.',
    source: 'Reserve Bank of Australia',
    value: 'percent1',
    tick: 'percent',
    date: 'month',
  },
  wage_growth: {
    about: 'How fast pay is rising over a year. Rising pay helps buyers keep up with prices.',
    source: 'Australian Bureau of Statistics',
    value: 'percent1',
    tick: 'percent',
    date: 'quarter',
  },
  population_growth: {
    about: 'How many more people live here than a year earlier. More people need more homes.',
    source: 'Australian Bureau of Statistics',
    value: 'count',
    tick: 'thousands',
    date: 'quarter',
  },
  mortgage_arrears_rate: {
    about: 'The share of home loans behind on their repayments.',
    source: 'Reserve Bank of Australia, entered by hand',
    value: 'percent2',
    tick: 'percent',
    date: 'month',
  },
  dwelling_supply_deficit: {
    about: 'How many homes short the country is of what it needs.',
    source: 'Australian Bureau of Statistics, entered by hand',
    value: 'count',
    tick: 'thousands',
    date: 'month',
  },
};

const PLAIN: IndicatorLook = { about: '', source: '', value: 'plain', tick: 'plain', date: 'day' };

/** An indicator's reading as text: 1.62 → '1.62%' for vacancy. */
export const showReading = (key: string, value: number): string => showValue((LOOKS[key] ?? PLAIN).value, value);

export interface IndicatorView {
  key: string;
  name: string;
  look: IndicatorLook;
  points: Point[];
  latest: DataPoint | null;
  /** The reading as text, and when it's from: 'since 4 Nov 2026' for the cash rate. */
  reading: string;
  when: string;
  status: ReadingStatus | null;
  target: string | null;
  /** "240,000+" rather than "240,000 or more", for a tile. */
  shortTarget: string | null;
  zone: Range | null;
  warning: WarningLine | null;
  /** Its share of the whole score, in percent. Zero when it isn't scored. */
  share: number;
  weight: number;
  /** What it adds to, or takes from, a neutral 50, in score points: its step in buildScore. */
  effect: number;
  scored: IndicatorScore | null;
  /** Set when the scored trend and the recent readings disagree. */
  drift: string | null;
}

/** Where the scored two-point trend says one thing and the last few readings say
 *  another, say so rather than let the tile imply it's settled. */
function driftNote(points: DataPoint[] | undefined, now: Date): string | null {
  const [trend] = getIndicatorTrend(points, now, 3);
  const window = getWindowContext(points, now, 3);
  if (!window || !windowContradictsTrend(window, trend)) return null;
  const moved = `${window.changePct > 0 ? 'risen' : 'fallen'} ${Math.abs(window.changePct).toFixed(1)}%`;
  const every = window.monotoneSteps === window.totalSteps ? ', every one in the same direction' : '';
  return `The score reads its trend as ${trend}, because it compares only the last two readings. Over the last ${window.pointsInWindow}, in ${window.spanDays} days, it has ${moved}${every}.`;
}

function view(key: string, data: SiteData, result: ScoreV3Result, now: Date): IndicatorView {
  const cfg: IndicatorConfig | undefined = INDICATORS_CONFIG[key];
  const look = LOOKS[key] ?? PLAIN;
  const all = [...(data.series[key] ?? [])].sort((a, b) => a.date.localeCompare(b.date));
  const latest = all[all.length - 1] ?? null;
  // The feed saves the cash rate daily. Its changes, plus today, draw the same line.
  const changes = [...(data.scoring[key] ?? [])].sort((a, b) => a.date.localeCompare(b.date));
  const drawn = look.step && latest && changes.length ? [...changes.filter((p) => p.date < latest.date), latest] : all;

  const scores = makeUpOf(result)?.indicator_scores ?? {};
  const totalWeight = Object.values(INDICATORS_CONFIG).reduce((sum, c) => sum + c.weight, 0);
  const target = cfg ? indicatorTargetText(cfg) : null;
  const since = look.step && changes.length ? changes[changes.length - 1].date : null;

  return {
    key,
    name: indicatorLabel(key),
    look,
    points: toPoints(drawn),
    latest,
    reading: latest ? showValue(look.value, latest.value) : 'No data',
    when: since ? `since ${fmtDate(since)}` : latest ? showDate(look.date, latest.date) : '',
    status: cfg && latest ? readingStatus(latest.value, cfg) : null,
    target,
    shortTarget: target?.replace(' or more', '+') ?? null,
    zone: cfg ? targetBand(cfg) : null,
    warning: cfg ? warningLine(cfg) : null,
    share: cfg ? (cfg.weight / totalWeight) * 100 : 0,
    weight: cfg?.weight ?? 0,
    effect: buildScore(result)?.steps.find((s) => s.key === key)?.change ?? 0,
    scored: scores[key] ?? null,
    drift: cfg ? driftNote(data.scoring[key], now) : null,
  };
}

/** Every scored indicator in the config's order, heaviest first, then the ones
 *  that are only tracked. */
export function indicatorViews(data: SiteData, result: ScoreV3Result, now: Date): { scored: IndicatorView[]; tracked: IndicatorView[] } {
  return {
    scored: Object.keys(INDICATORS_CONFIG).map((key) => view(key, data, result, now)),
    tracked: Object.keys(data.series)
      .filter((key) => !(key in INDICATORS_CONFIG))
      .map((key) => view(key, data, result, now)),
  };
}

/** Values a tile's small graph must reach: the near edge of the target and a
 *  little way inside it, and the warning line when the reading is anywhere near. */
export function tileReach(v: IndicatorView): number[] {
  if (!v.zone || !v.latest) return [];
  const at = v.latest.value;
  const [lo, hi] = v.zone;
  const edges = lo !== null && hi !== null ? [lo, hi] : [(lo ?? hi)! + (lo === null ? -1 : 1) * Math.abs((lo ?? hi)! - at) * 0.28];
  const near = v.warning && Math.abs(v.warning.value - at) < Math.abs(at) * 0.5;
  return near ? [...edges, v.warning!.value] : edges;
}

/** The full graph reaches a little further: the warning line too, whenever today's
 *  reading is within two target-widths of it. */
export function graphReach(v: IndicatorView): number[] {
  const near = tileReach(v);
  if (!v.zone || !v.latest || !v.warning) return near;
  const [lo, hi] = v.zone;
  const width = lo !== null && hi !== null ? hi - lo : Math.abs((lo ?? hi)! * 0.2);
  return Math.abs(v.latest.value - v.warning.value) > width * 2 ? near : [...near, v.warning.value];
}

/** Is the warning line inside the graph, given what the graph reaches? */
export function warningInView(v: IndicatorView, reach: number[]): boolean {
  if (!v.warning) return false;
  const all = [...reach, ...v.points.map(([, value]) => value)];
  return v.warning.value >= Math.min(...all) && v.warning.value <= Math.max(...all);
}
