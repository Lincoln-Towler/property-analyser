// Hotspotting's nine EMPIRICAL tests, run on our own data. Lincoln asked for
// their names word for word and in their order (14 Dec 2026). The pass marks are
// Hotspotting's where their page states one, and ours where theirs is vague
// (Economy's 20%, Low risk's 20%). Only the names come from Hotspotting: never
// show their results, text or project list here.
//
// The checklist sits beside the location score and never changes it.

import type { PropertyPoint } from './scoring/engine';
import { latestMetrics } from './scoring/location';
import { areaLabel } from './location-page';
import {
  absAreaKind,
  askingPriceHistory,
  industryMix,
  populationSummary,
  unemploymentSummary,
  worstFall,
  PROJECT_UNDER_WAY,
  type LocationFact,
  type LocationProject,
} from './location-facts';
import { fmtMonthYear } from './format';

export type CheckStatus = 'pass' | 'fail' | 'waiting';

export interface Check {
  letter: string;
  name: string;
  /** The pass mark, in plain words. */
  rule: string;
  status: CheckStatus;
  /** What our data shows, or what's missing. */
  finding: string;
  source: string;
}

const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];

/** '2026-06-30' → 'June 2026' */
export function fmtMonthLong(iso: string): string {
  return `${MONTHS[Number(iso.slice(5, 7)) - 1]} ${iso.slice(0, 4)}`;
}

/** 'February to October 2019', or 'October 2017 to August 2018' across years. */
export function fmtMonthRange(fromIso: string, toIso: string): string {
  const [from, to] = [fmtMonthLong(fromIso), fmtMonthLong(toIso)];
  return fromIso.slice(0, 4) === toIso.slice(0, 4) ? `${from.split(' ')[0]} to ${to}` : `${from} to ${to}`;
}

const whole = (n: number) => Math.round(n).toLocaleString('en-AU');
const pct1 = (n: number) => `${Math.abs(n).toFixed(1)}%`;
const upDown = (n: number) => `${n >= 0 ? 'up' : 'down'} ${pct1(n)}`;

const NO_SALES = 'Needs sales records, which aren’t loaded yet';
const SALES_SOURCE = 'State sales records, planned';

export interface ChecklistInput {
  facts: LocationFact[];
  projects: LocationProject[];
  /** This location's property_data rows, for the latest vacancy and yield. */
  propertyRows: PropertyPoint[];
}

export function empiricalChecklist({ facts, projects, propertyRows }: ChecklistInput): Check[] {
  const location = propertyRows[0]?.location ?? '';
  return [economy(facts), marketSize(), population(facts, location), infrastructure(projects), rentalMarket(propertyRows), employment(facts), capitalGrowth(), acceleration(), lowRisk(facts)];
}

function economy(facts: LocationFact[]): Check {
  const base = { letter: 'E', name: 'Economy', rule: 'Biggest industry employs 20% of working residents or less' };
  const mix = industryMix(facts);
  if (!mix?.shares.length) return { ...base, status: 'waiting', finding: 'Needs the Census industry mix', source: 'ABS Census, not loaded yet' };
  const top = mix.shares[0];
  return {
    ...base,
    status: top.share <= 20 ? 'pass' : 'fail',
    finding: `${top.industry} employs ${top.share}% of working residents`,
    source: `ABS Census, ${mix.date.slice(0, 4)}`,
  };
}

function marketSize(): Check {
  return { letter: 'M', name: 'Market size', rule: '40 or more sales a year', status: 'waiting', finding: NO_SALES, source: SALES_SOURCE };
}

function population(facts: LocationFact[], location: string): Check {
  const base = { letter: 'P', name: 'Population', rule: 'Council area of 20,000 people or more' };
  const p = populationSummary(facts);
  if (!p) return { ...base, status: 'waiting', finding: 'Needs the council area’s population', source: 'ABS, not loaded yet' };
  const since = p.first.date === p.latest.date ? '' : `, ${upDown(p.sinceFirstPct)} since ${p.first.date.slice(0, 4)}`;
  // A capital city is read for the whole city, not a council area, so say which.
  const where = absAreaKind(facts) === 'city' && location ? ` in ${areaLabel(location, 'city')}` : '';
  return {
    ...base,
    status: p.latest.value >= 20_000 ? 'pass' : 'fail',
    finding: `${whole(p.latest.value)} people${where} in ${fmtMonthLong(p.latest.date)}${since}`,
    source: `ABS, ${fmtMonthLong(p.latest.date)}`,
  };
}

/** Within 35 km and committed or being built. */
export function projectsUnderWay(projects: LocationProject[]): LocationProject[] {
  return projects.filter((p) => PROJECT_UNDER_WAY.includes(p.status) && p.distance_km !== null && p.distance_km <= 35);
}

function infrastructure(projects: LocationProject[]): Check {
  const base = { letter: 'I', name: 'Infrastructure', rule: 'Committed projects within 35 km' };
  if (!projects.length) return { ...base, status: 'waiting', finding: 'No projects checked yet', source: 'Project owners, not checked yet' };
  const checked = projects.reduce((d, p) => (p.checked_on > d ? p.checked_on : d), '');
  const source = `Project owners, checked ${fmtMonthLong(checked)}`;
  const underWay = projectsUnderWay(projects);
  if (!underWay.length) return { ...base, status: 'fail', finding: 'None committed or being built within 35 km', source };
  const valued = underWay.filter((p) => p.value_m !== null);
  const total = valued.reduce((s, p) => s + Number(p.value_m), 0);
  const n = underWay.length;
  const worth = valued.length ? `, worth $${whole(total)}m${valued.length < n ? ' where a value is published' : ''}` : '';
  return { ...base, status: 'pass', finding: `${n} ${n === 1 ? 'project' : 'projects'} committed or being built${worth}`, source };
}

function rentalMarket(rows: PropertyPoint[]): Check {
  const base = { letter: 'R', name: 'Rental market', rule: 'Vacancy under 3% and yield over 3.5%' };
  const location = rows[0]?.location;
  const m = location ? latestMetrics(rows, location) : {};
  const vacancy = m.vacancy_rate;
  const yld = m.rental_yield;
  if (!vacancy || !yld) return { ...base, status: 'waiting', finding: 'Needs a vacancy rate and a yield', source: 'SQM' };
  // Name the publisher only when both readings come from SQM's feed.
  const sourceOf = (metric: string, date: string) => rows.find((r) => r.metric_name === metric && r.date === date)?.source ?? '';
  const bothSqm = /^SQM/.test(sourceOf('vacancy_rate', vacancy.date)) && /^SQM/.test(sourceOf('rental_yield', yld.date));
  return {
    ...base,
    status: vacancy.value < 3 && yld.value > 3.5 ? 'pass' : 'fail',
    finding: `Vacancy ${vacancy.value.toFixed(1)}%, yield ${yld.value.toFixed(1)}%`,
    source: `${bothSqm ? 'SQM' : 'Latest readings'}, ${fmtMonthYear(vacancy.date)} and ${fmtMonthYear(yld.date)}`,
  };
}

// DEWR publishes unemployment, not jobs, and says employment shouldn't be worked
// out from its figures. So this asks whether unemployment fell (Lincoln, 14 Dec 2026).
function employment(facts: LocationFact[]): Check {
  const base = { letter: 'I', name: 'Increasing employment', rule: 'Unemployment rate lower than a year earlier' };
  const u = unemploymentSummary(facts);
  if (!u && absAreaKind(facts) === 'city') return { ...base, status: 'waiting', finding: 'DEWR’s local unemployment figures cover council areas, not whole cities', source: 'DEWR' };
  if (!u?.yearAgo) return { ...base, status: 'waiting', finding: 'Needs a year of local unemployment figures', source: 'DEWR, not loaded yet' };
  // Compared as published, to one decimal place, so the verdict matches what's shown.
  const [now, then] = [u.latest.value, u.yearAgo.value].map((v) => Math.round(v * 10) / 10);
  const change = now === then ? 'the same as a year earlier' : `${now < then ? 'down' : 'up'} from ${then.toFixed(1)}% a year earlier`;
  return {
    ...base,
    status: now < then ? 'pass' : 'fail',
    finding: `Unemployment ${now.toFixed(1)}%, ${change}`,
    source: `DEWR, ${fmtMonthLong(u.latest.date)}`,
  };
}

function capitalGrowth(): Check {
  return {
    letter: 'C',
    name: 'Capital growth',
    rule: 'Sales over the last 12 months up on the 12 months before',
    status: 'waiting',
    finding: NO_SALES,
    source: SALES_SOURCE,
  };
}

function acceleration(): Check {
  return {
    letter: 'A',
    name: 'Acceleration',
    rule: 'Latest quarter’s sales up on the same quarter a year earlier',
    status: 'waiting',
    finding: NO_SALES,
    source: SALES_SOURCE,
  };
}

function lowRisk(facts: LocationFact[]): Check {
  const base = { letter: 'L', name: 'Low risk', rule: 'Worst fall in asking prices under 20%' };
  const prices = askingPriceHistory(facts);
  if (prices.length < 24) return { ...base, status: 'waiting', finding: 'Needs years of asking prices', source: 'SQM, not loaded yet' };
  const fall = worstFall(prices);
  const since = `SQM, since ${prices[0].date.slice(0, 4)}`;
  if (!fall) return { ...base, status: 'pass', finding: 'Asking prices haven’t fallen', source: since };
  const when = fmtMonthRange(fall.peak.date, fall.trough.date);
  return { ...base, status: fall.pct < 20 ? 'pass' : 'fail', finding: `Fell ${pct1(fall.pct)}, ${when}`, source: since };
}

/** "5 of the 5 with data pass; 4 are waiting for data." */
export function checklistSummary(checks: Check[]): string {
  const pass = checks.filter((c) => c.status === 'pass').length;
  const waiting = checks.filter((c) => c.status === 'waiting').length;
  const decided = checks.length - waiting;
  if (!decided) return 'All nine are waiting for data.';
  const wait = waiting ? `; ${waiting} ${waiting === 1 ? 'is' : 'are'} waiting for data` : '';
  const result = decided === 1 ? `The one test with data ${pass ? 'passes' : 'fails'}` : `${pass} of the ${decided} with data pass`;
  return `${result}${wait}.`;
}
