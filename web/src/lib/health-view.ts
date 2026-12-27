// What the health light and its panel say, put into words from three checks: the
// feeds (feed-health.ts), the engine's own audit of each indicator, and the odd
// readings in property_data (property-audit.ts). Pure, so it's tested without a
// database. Display only: nothing here touches the score.

import type { SiteData } from './data';
import type { FeedHealth, SourceHealth } from './feed-health';
import { adelaideDay, countWord, fmtDate, fmtDayMonth, fmtPriceCompact, isoToTs, joinNames, sentenceCase } from './format';
import { shortName } from './location-page';
import type { PropertyAudit } from './property-audit';
import type { IndicatorAudit } from './scoring/engine';
import { indicatorLabel } from './scoring/ui-helpers';
import { groupByPublisher } from './sources';

/** Red needs someone to act. Amber is worth knowing, and sorts itself out or can wait. */
export interface HealthIssue {
  tone: 'caution' | 'danger';
  text: string;
}

/** The light in the header: '1 source offline', or 'All good' when count is 0. */
export interface HealthLight {
  tone: 'go' | 'caution' | 'danger';
  count: number;
  /** What was counted. Left out on a phone. */
  noun: string;
  state: string;
}

export interface HealthRow {
  name: string;
  note: string;
  figure: string;
  /** Steel when it couldn't be checked. */
  tone: 'go' | 'caution' | 'danger' | 'steel';
}

export interface HealthView {
  light: HealthLight;
  lead: string;
  issues: HealthIssue[];
  automations: HealthRow[];
  /** The publishers' files, a row for each publisher. */
  sources: HealthRow[];
  /** Indicators that count in full but can't show a rise or a fall, and their share of the score. */
  trendless: { share: number; rows: Array<{ name: string; why: string; share: number }> };
  readings: Array<{ name: string; from: string; date: string; age: string }>;
  /** What the site changes in the data before using it. */
  adjustments: string[];
  places: PlacesView;
}

export interface PlacesView {
  odd: Array<{ name: string; note: string; value: string }>;
  /** How many readings were saved twice, and for which locations. */
  repeated: number;
  repeats: Array<{ name: string; dates: string; count: number }>;
  missing: string | null;
}

/** Which signs were drawn from the saved copy while their publisher was offline. */
export interface CopyInUse {
  publisher: string;
  savedOn: string;
  /** Every sign the publisher left empty was filled from it. */
  complete: boolean;
}

/** Only the first letter changes, so 'US home builders' keeps its capitals. */
const capital = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);
const plural = (n: number, one: string, many = `${one}s`) => (n === 1 ? one : many);

/** ['2026-02-15', '2026-02-27'] → '15 Feb and 27 Feb 2026'. */
export function joinDates(dates: string[]): string {
  const year = (iso: string) => iso.slice(0, 4);
  return joinNames(dates.map((d, i) => (dates[i + 1] && year(dates[i + 1]) === year(d) ? fmtDayMonth(d) : fmtDate(d))));
}

/** How long ago a day was, counting days in Adelaide. */
export function daysAgo(iso: string, now: Date): string {
  const days = Math.round((isoToTs(adelaideDay(now.toISOString())) - isoToTs(adelaideDay(iso))) / 86_400_000);
  if (days <= 0) return 'today';
  return days === 1 ? 'yesterday' : `${days} days ago`;
}

/** The files by publisher, those with something wrong first. */
function byPublisher(sources: SourceHealth[]) {
  const names = [...new Set(sources.map((s) => s.publisher))];
  return names
    .map((publisher) => {
      const files = sources.filter((s) => s.publisher === publisher);
      return { publisher, files, late: files.filter((f) => !f.ok) };
    })
    .sort((a, b) => Number(b.late.length > 0) - Number(a.late.length > 0));
}

type Publisher = ReturnType<typeof byPublisher>[number];

function publisherIssues({ publisher, files, late }: Publisher, copy: CopyInUse | null): HealthIssue[] {
  const unread = late.filter((f) => f.latest === null);
  const old = late.filter((f) => f.latest !== null);
  const issues: HealthIssue[] = [];
  if (unread.length) {
    const all = unread.length === files.length;
    const what = all ? `${publisher} can’t be reached` : `${publisher}’s ${joinNames(unread.map((f) => f.name))} can’t be read`;
    const then =
      copy?.publisher === publisher
        ? `${copy.complete ? 'Its' : 'Some of its'} figures on the Cycle page come from a copy saved on ${fmtDayMonth(copy.savedOn)}.`
        : 'Its figures are missing from the Cycle page until it’s back.';
    issues.push({ tone: 'caution', text: `${what} right now. ${then}` });
  }
  for (const f of old) {
    issues.push({ tone: 'caution', text: `${publisher} has nothing newer than ${fmtDate(f.latest)} for ${f.name}, which is older than expected.` });
  }
  return issues;
}

/** Everything wrong, worst first. */
export function healthIssues(h: FeedHealth, { factsError, copy = null }: { factsError?: string; copy?: CopyInUse | null } = {}): HealthIssue[] {
  const danger = (text: string): HealthIssue => ({ tone: 'danger', text });
  const issues: HealthIssue[] = [];

  // Several automations fill each of these, but if they can't be read that's one fault
  const unread = new Set(h.jobs.map((j) => j.unread));
  if (unread.has('locations')) {
    issues.push(danger(`The location pages’ figures couldn’t be read, so their two automations can’t be checked${factsError ? ` (${factsError})` : ''}.`));
  }
  if (unread.has('bitcoin')) issues.push(danger('Bitcoin’s tables couldn’t be read, so its three automations can’t be checked.'));
  for (const j of h.jobs) {
    if (j.ok || j.unread) continue;
    issues.push(danger(`${j.name}: ${j.latest ? `nothing new since ${fmtDate(j.latest)}` : 'nothing saved'}, so it may have stopped.`));
  }

  // When the whole workflow has stopped, every indicator goes late with it
  const running = h.jobs.find((j) => j.name === 'Economic indicators')?.ok ?? true;
  for (const l of h.late) {
    const label = indicatorLabel(l.indicator);
    if (l.manual) {
      const last = l.latest ? `and the last figure is from ${fmtDate(l.latest)}. A newer one should be out.` : 'and there isn’t a figure yet.';
      issues.push({ tone: 'caution', text: `${label} is entered by hand, ${last}` });
    } else if (running) {
      issues.push(danger(`${label}: ${l.latest ? `the newest reading is from ${fmtDate(l.latest)}` : 'no readings'}, so its feed may have stopped.`));
    }
  }

  for (const v of h.failedVideos) issues.push(danger(`The video “${v.title}” couldn’t be analysed (${v.attempts} of 3 tries).`));
  for (const c of h.failedChanges) issues.push(danger(`A change to the flag “${c.flag}” didn’t apply${c.note ? `: ${c.note}` : '.'}`));
  for (const p of byPublisher(h.sources)) issues.push(...publisherIssues(p, copy));
  return issues.sort((a, b) => Number(b.tone === 'danger') - Number(a.tone === 'danger'));
}

/** The light. When one kind of thing is wrong, it says which. */
export function healthLight(h: FeedHealth, issues: readonly HealthIssue[]): HealthLight {
  if (!issues.length) return { tone: 'go', count: 0, noun: '', state: 'All good' };
  if (issues.some((i) => i.tone === 'danger')) {
    return { tone: 'danger', count: issues.length, noun: plural(issues.length, 'thing'), state: 'to check' };
  }
  const late = byPublisher(h.sources).filter((p) => p.late.length);
  const manual = h.late.filter((l) => l.manual).length;
  if (!manual) {
    const offline = late.every((p) => p.late.every((f) => f.latest === null));
    return { tone: 'caution', count: late.length, noun: plural(late.length, 'source'), state: offline ? 'offline' : 'late' };
  }
  if (!late.length) return { tone: 'caution', count: manual, noun: plural(manual, 'figure'), state: 'due' };
  return { tone: 'caution', count: late.length + manual, noun: 'things', state: 'to check' };
}

const METRICS: Record<string, { name: string; show: (v: number) => string }> = {
  median_price: { name: 'price', show: fmtPriceCompact },
  annual_growth: { name: 'growth', show: (v) => `${v < 0 ? '−' : ''}${Math.abs(v)}%` },
  rental_yield: { name: 'rental yield', show: (v) => `${v}%` },
  vacancy_rate: { name: 'vacancy', show: (v) => `${v}%` },
  days_on_market: { name: 'days on market', show: (v) => `${v} days` },
  sales_volume: { name: 'sales', show: String },
};
const metric = (name: string) => METRICS[name] ?? { name: name.replace(/_/g, ' '), show: String };

/** The location readings worth a second look. Nothing is ever left out because of
 *  them: see the note at the top of property-audit.ts. */
export function placesView(audit: PropertyAudit): PlacesView {
  const odd = new Map<string, { name: string; note: string; value: string; dates: string[] }>();
  for (const f of audit.flags) {
    const { name, show } = metric(f.metric);
    const key = `${f.location}|${f.metric}|${f.value}`;
    const row = odd.get(key) ?? { name: `${shortName(f.location)}, ${name}`, note: f.note, value: show(f.value), dates: [] };
    row.dates.push(f.date);
    odd.set(key, row);
  }
  const repeats = new Map<string, { name: string; dates: string; count: number }>();
  for (const d of audit.duplicates) {
    const row = { name: shortName(d.location), dates: joinDates(d.dates), count: 0 };
    const key = `${row.name}|${row.dates}`;
    repeats.set(key, { ...row, count: (repeats.get(key)?.count ?? 0) + 1 });
  }
  const missing = audit.missingFromLatest.map((m) => metric(m).name);
  return {
    odd: [...odd.values()].map(({ dates, note, ...row }) => ({ ...row, note: `${joinDates([...dates].sort())}. ${note}` })),
    repeated: audit.duplicates.length,
    repeats: [...repeats.values()],
    missing: missing.length
      ? `Not in the newest set, from ${fmtDate(audit.latestDate)}: ${joinNames(missing)}. The pages carry those over from an older one.`
      : null,
  };
}

/** Publishers' names inside a sentence. */
const NAMED: Record<string, string> = { 'n8n feed': 'the daily feed', ABS: 'the ABS', RBA: 'the RBA', BIS: 'the BIS' };

function cameFrom(sources: Record<string, number>): string {
  const groups = groupByPublisher(sources).map(([p, n]) => ({ name: NAMED[p] ?? p, n }));
  return groups.length === 1 ? `from ${groups[0].name}` : joinNames(groups.map((g) => `${g.n} from ${g.name}`));
}

export function healthView({
  health,
  audit,
  places,
  adjustments,
  factsError,
  copy = null,
  now,
}: {
  health: FeedHealth;
  /** The engine's own audit, heaviest indicator first. */
  audit: IndicatorAudit[];
  places: PropertyAudit;
  adjustments: SiteData['adjustments'];
  factsError?: string;
  copy?: CopyInUse | null;
  now: Date;
}): HealthView {
  const issues = healthIssues(health, { factsError, copy });
  const checked = health.jobs.filter((j) => !j.unread);
  const late = checked.filter((j) => !j.ok).length;
  const lead = late
    ? `${sentenceCase(countWord(late))} of the ${countWord(health.jobs.length)} automations ${late === 1 ? 'is' : 'are'} late.`
    : `Every automation${checked.length < health.jobs.length ? ' that could be checked' : ''} has run on schedule${issues.length ? '' : ', and every source is up to date'}.`;

  const stuck = audit.filter((a) => a.weight > 0 && !a.can_trend);
  return {
    light: healthLight(health, issues),
    lead,
    issues,
    automations: health.jobs.map((j) => ({
      name: j.name,
      note: j.schedule,
      tone: j.unread ? 'steel' : j.ok ? 'go' : 'danger',
      figure: j.unread ? 'Not checked' : `${j.ok ? '' : 'Late, '}${j.latest ? fmtDayMonth(j.latest) : 'no data'}`,
    })),
    sources: byPublisher(health.sources).map(({ publisher, files, late: behind }) => {
      const newest = files.flatMap((f) => (f.latest ? [f.latest] : [])).sort().at(-1);
      return {
        name: publisher,
        note: capital(joinNames(files.map((f) => f.name))),
        tone: behind.length ? 'caution' : 'go',
        figure: !newest ? 'Offline' : `${behind.length ? 'Late, ' : ''}${fmtDayMonth(newest)}`,
      };
    }),
    trendless: {
      share: Math.round(stuck.reduce((sum, a) => sum + a.weight_pct, 0)),
      rows: stuck.map((a) => ({
        name: indicatorLabel(a.indicator),
        why: a.cadence_blocks_trend
          ? `${sentenceCase(a.expected_frequency ?? 'Slow')} figures come too far apart for the three months it looks at.`
          : 'Fewer than two readings in the last three months.',
        share: a.weight_pct,
      })),
    },
    readings: audit.map((a) => ({
      name: indicatorLabel(a.indicator),
      from: a.point_count ? `${a.point_count} ${plural(a.point_count, 'reading')}, ${cameFrom(a.sources)}` : 'No readings',
      date: fmtDate(a.latest_date),
      age: a.latest_date ? daysAgo(a.latest_date, now) : '',
    })),
    adjustments: [
      ...adjustments.annualized.map((k) => `${indicatorLabel(k)} arrive monthly. They’re shown and scored as a yearly rate, worked out from the last 12 months, to match their yearly target.`),
      ...adjustments.changesOnly.map((k) => `${indicatorLabel(k)} is saved on every run, so the score counts only the days it changed. Otherwise a repeat of the same rate would read as steady straight after a rise.`),
      ...adjustments.dropped.map((d) => `${indicatorLabel(d.indicator)}: ${d.value} on ${fmtDate(d.date)} was left out as impossible, which usually means a broken feed.`),
    ],
    places: placesView(places),
  };
}
