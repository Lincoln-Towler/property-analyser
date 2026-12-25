import type { Metadata } from 'next';
import type { ReactNode } from 'react';
import { notFound } from 'next/navigation';
import { getLocationDetail, getSiteData } from '@/lib/data';
import { formatMetric, locationScoreParts, scoreAllLocations, type ScoredLocation } from '@/lib/scoring/location';
import {
  LISTING_AGES,
  PROJECT_STATUS_LABELS,
  PROJECT_STATUS_ORDER,
  absAreaKind,
  approvalsByYear,
  askingPriceHistory,
  belowPeak,
  daysSinceChecked,
  factSeries,
  industryMix,
  listingMonths,
  listingsSummary,
  populationSummary,
  unemploymentSummary,
  worstFall,
  type DatedValue,
  type ListingMonth,
  type LocationFact,
  type LocationProject,
  type ProjectStatus,
} from '@/lib/location-facts';
import { empiricalChecklist, fmtMonthLong, fmtMonthRange } from '@/lib/location-checklist';
import { areaLabel, fullName, locationFromSlug, locationSlug, rankText, shortName, stateOf, verdictSentence } from '@/lib/location-page';
import { dayOf, toPoints } from '@/lib/chart';
import { countWord, fmtDate, fmtMonth, fmtPriceCompact, fmtSigned, sentenceCase } from '@/lib/format';
import { LOCATION_GOOD, paint, paintFill, scoreTone, vars, type Tone } from '@/lib/theme';
import { Columns } from '@/components/charts/Columns';
import { Plot, RangedPlot } from '@/components/charts/Plot';
import { Chevron } from '@/components/icons';
import { Letters } from '@/components/Letters';
import { METRIC_NAMES, ScoreBar, projectCost } from '@/components/LocationPanel';
import { Panel } from '@/components/Panels';
import { SetupNotice } from '@/components/SetupNotice';
import { Big, CardHead, Colophon, Dot, Facts, Notice, PageTitle, Pairs, PanelLink, SectionHead, Source, StaleDate, Status } from '@/components/ui';

export const revalidate = 3600;

/** What a place is, and which area each source covers: SQM reads the postcode,
 *  while the ABS and DEWR report the whole council area. */
const INTROS: Record<string, string> = {
  'Wodonga VIC':
    'Wodonga is a regional city on the Murray River, twin city to Albury across the NSW border. SQM’s figures cover postcode 3690. The ABS and DEWR cover the City of Wodonga council area.',
};

async function locations(): Promise<string[]> {
  const data = await getSiteData();
  return data ? [...new Set(data.propertyData.map((r) => r.location))] : [];
}

export async function generateStaticParams() {
  return (await locations()).map((l) => ({ slug: locationSlug(l) }));
}

export async function generateMetadata({ params }: { params: Promise<{ slug: string }> }): Promise<Metadata> {
  const { slug } = await params;
  const location = locationFromSlug(await locations(), slug);
  return location ? { title: fullName(location) } : {};
}

const whole = (n: number) => Math.round(n).toLocaleString('en-AU');
const signedWhole = (n: number) => `${n > 0 ? '+' : n < 0 ? '−' : ''}${whole(Math.abs(n))}`;
const pct = (n: number) => `${Math.abs(n).toFixed(1)}%`;

/** A card, so many of the page's 12 columns wide. */
/** `odd` marks the third of three, which has a row to itself where there's only room for two. */
function Tile({ span, odd = false, children }: { span: 4 | 5 | 6 | 7 | 12; odd?: boolean; children: ReactNode }) {
  return <section className={`card span${span}${odd ? ' odd' : ''}`}>{children}</section>;
}

/* ---------- the score ---------- */

function ScoreCard({ me, all, alone }: { me: ScoredLocation; all: ScoredLocation[]; alone: boolean }) {
  return (
    <Tile span={alone ? 12 : 5}>
      <CardHead>Score</CardHead>
      <Big unit="out of 100">{me.score}</Big>
      <p className="unit mt-1">{rankText(all, me.location)}</p>
      <div className="mt-5 mb-3">
        <ScoreBar scored={me} />
      </div>
      <Pairs
        items={locationScoreParts(me.metrics).map((p) => [
          <>
            {METRIC_NAMES[p.metric]}
            {p.nextStep && <small>{sentenceCase(p.nextStep)}</small>}
          </>,
          <>
            {formatMetric(p.metric, p.reading?.value)}
            <small>
              {p.points ? `${fmtSigned(p.points, 0)} points` : 'No points'}
              {p.reading && <StaleDate date={p.reading.date} latest={me.latestDate} before=", " />}
            </small>
          </>,
        ])}
      />
    </Tile>
  );
}

/* ---------- asking price ---------- */

function PriceCard({ prices, name, tone }: { prices: DatedValue[]; name: string; tone: Tone }) {
  const first = prices[0];
  const last = prices[prices.length - 1];
  const fall = worstFall(prices);
  const peak = belowPeak(prices);
  const since = first.date.slice(0, 4);
  const high = !peak || peak.pct < 0.05;
  return (
    <Tile span={7}>
      <CardHead>Asking price, 3-bed houses</CardHead>
      <Big unit={high ? 'its highest yet' : `${pct(peak.pct)} below its ${fmtMonth(peak.peak.date)} high`}>{fmtPriceCompact(last.value)}</Big>
      <div className="mt-4">
        <RangedPlot
          label={`Asking price for 3-bed houses in ${name} since ${since}, latest ${fmtPriceCompact(last.value)}`}
          lines={[{ points: toPoints(prices), tone, width: 2.75 }]}
          value="price"
          date="month"
          height={270}
          phoneHeight={220}
          views={[
            { name: '5 years', from: dayOf(last.date) - 1827 },
            {
              name: `Since ${since}`,
              shade: fall
                ? [{ from: dayOf(fall.peak.date), to: dayOf(fall.trough.date), label: `Worst fall, ${pct(fall.pct)}`, short: `Fell ${pct(fall.pct)}` }]
                : [],
            },
          ]}
          start={1}
        />
      </div>
      <p className="note mt-3">
        From {fmtPriceCompact(first.value)} in {fmtMonthLong(first.date)}. {fall && `The worst fall was ${fmtMonthRange(fall.peak.date, fall.trough.date)}.`}{' '}
        SQM’s 13-week average.
      </p>
    </Tile>
  );
}

/* ---------- homes for sale ---------- */

/** Freshest first: grey-blue up to 90 days, then amber for homes that have sat. */
const AGE_COLOURS = [
  'color-mix(in srgb, var(--color-steel) 74%, transparent)',
  'color-mix(in srgb, var(--color-steel) 50%, transparent)',
  'color-mix(in srgb, var(--color-steel) 30%, transparent)',
  'color-mix(in srgb, var(--color-caution) 58%, transparent)',
  paint('caution'),
];

function ListingsCard({ months, name }: { months: ListingMonth[]; name: string }) {
  const summary = listingsSummary(months)!;
  const { latest, changePct } = summary;
  const change = changePct === null ? null : Math.round(changePct);
  return (
    <Tile span={7}>
      <CardHead>Homes for sale</CardHead>
      <Big unit={change === null ? `in ${fmtMonthLong(latest.date)}` : change === 0 ? 'the same as a year ago' : `${change > 0 ? 'up' : 'down'} ${Math.abs(change)}% on a year ago`}>
        {whole(latest.total)}
      </Big>
      <div className="mt-4">
        <Columns
          label={`Homes for sale in ${name} each month, by how long they’ve been listed`}
          rows={months.slice(-36).map((m) => ({ day: dayOf(m.date), values: m.counts, under: m.date.slice(5, 7) === '06' ? m.date.slice(0, 4) : undefined }))}
          keys={LISTING_AGES.map((age, i) => ({ name: age, color: AGE_COLOURS[i] }))}
          height={270}
        />
      </div>
      <ul className="legend mt-3">
        {LISTING_AGES.map((age, i) => (
          <li key={age}>
            <i className="key-box" style={vars({ c: AGE_COLOURS[i] })} aria-hidden /> {sentenceCase(age)}{' '}
            <b className="font-semibold text-primary">{whole(latest.counts[i])}</b>
          </li>
        ))}
      </ul>
      <p className="note mt-3">
        In {fmtMonthLong(latest.date)}, {Math.round(summary.over90Pct)}% had been listed for more than 90 days.
      </p>
    </Tile>
  );
}

/* ---------- people and jobs ---------- */

function JobsCard({ rates, area, span }: { rates: DatedValue[]; area: string; span: 4 | 6 }) {
  const latest = rates[rates.length - 1];
  const before = rates.find((r) => r.date.slice(0, 7) === `${Number(latest.date.slice(0, 4)) - 1}${latest.date.slice(4, 7)}`);
  const [now, then] = [latest, before].map((r) => (r ? Math.round(r.value * 10) / 10 : null));
  const tone: Tone = then === null || now === then ? 'steel' : now! < then ? 'go' : 'reduce';
  const unit = then === null ? fmtMonth(latest.date) : now === then ? 'the same as a year ago' : `${now! < then ? 'down' : 'up'} from ${then.toFixed(1)}% a year ago`;
  return (
    <Tile span={span}>
      <CardHead>Unemployment</CardHead>
      <Big unit={unit}>{latest.value.toFixed(1)}%</Big>
      <div className="mt-4">
        <Plot
          label={`Unemployment rate since ${rates[0].date.slice(0, 4)}, latest ${latest.value.toFixed(1)}%`}
          lines={[{ points: toPoints(rates), tone }]}
          value="percent1"
          tick="percent"
          date="month"
          height={210}
          phoneHeight={200}
        />
      </div>
      <p className="note mt-3">
        {area}, {fmtMonthLong(latest.date)}. DEWR.
      </p>
    </Tile>
  );
}

function PeopleCard({ facts, area, span }: { facts: LocationFact[]; area: string; span: 4 | 6 }) {
  const people = populationSummary(facts)!;
  const series = factSeries(facts, 'population');
  const moves = [
    people.netInternal !== null && `${signedWhole(people.netInternal)} from the rest of Australia`,
    people.netOverseas !== null && `${signedWhole(people.netOverseas)} from overseas`,
  ].filter(Boolean);
  return (
    <Tile span={span}>
      <CardHead>People</CardHead>
      <Big unit={people.yearGrowthPct === null ? undefined : `${people.yearGrowthPct < 0 ? 'down' : 'up'} ${pct(people.yearGrowthPct)} in a year`}>
        {whole(people.latest.value)}
      </Big>
      {series.length > 2 && (
        <div className="mt-4">
          <Plot
            label={`People since ${series[0].date.slice(0, 4)}, latest ${whole(people.latest.value)}`}
            lines={[{ points: toPoints(series), tone: 'steel' }]}
            value="count"
            tick="thousands"
            date="june"
            height={210}
            phoneHeight={200}
          />
        </div>
      )}
      <p className="note mt-3">
        {moves.length > 0 && `Net arrivals over the year: ${moves.join(' and ')}. `}
        {area}, {fmtMonthLong(people.latest.date)}. ABS.
      </p>
    </Tile>
  );
}

function WorkCard({ mix, wide }: { mix: NonNullable<ReturnType<typeof industryMix>>; wide: boolean }) {
  const most = mix.shares[0].share;
  return (
    <Tile span={wide ? 12 : 5}>
      <CardHead>Where residents work</CardHead>
      <p className="note mt-1.5 mb-4">Share of working residents, Census {mix.date.slice(0, 4)}. A mix is safer than one big employer.</p>
      <dl className="steps work">
        {mix.shares.slice(0, 9).map((s) => (
          <div key={s.industry}>
            <dt>{s.industry}</dt>
            <span className="lane" aria-hidden>
              <i style={vars({ from: '0%', size: `${(s.share / most) * 100}%`, c: paintFill('steel') })} />
            </span>
            <dd>{s.share.toFixed(1)}%</dd>
          </div>
        ))}
      </dl>
    </Tile>
  );
}

/* ---------- what's being built ---------- */

const PROJECT_TONES: Record<ProjectStatus, Tone> = {
  under_construction: 'go',
  committed: 'buy',
  proposed: 'caution',
  complete: 'steel',
  cancelled: 'danger',
};

/** After this many days a check is old enough to say so. */
const STALE_CHECK_DAYS = 182;

function distance(p: LocationProject): string | null {
  if (p.distance_km === null) return null;
  return p.distance_km < 1 ? 'under 1 km away' : `${Math.round(p.distance_km)} km away`;
}

function years(p: LocationProject): string | null {
  if (p.start_year && p.finish_year) return `${p.start_year} to ${p.finish_year}`;
  if (p.finish_year) return `${p.status === 'complete' ? 'finished' : 'due'} ${p.finish_year}`;
  if (p.start_year) return `${p.status === 'cancelled' ? 'started' : 'from'} ${p.start_year}`;
  return null;
}

const inOrder = (projects: LocationProject[]) => PROJECT_STATUS_ORDER.flatMap((s) => projects.filter((p) => p.status === s));

function ProjectsCard({ projects }: { projects: LocationProject[] }) {
  const list = inOrder(projects);
  const half = list.length > 3 ? Math.ceil(list.length / 2) : list.length;
  const column = (part: LocationProject[]) => (
    <div className="rows">
      {part.map((p) => (
        <PanelLink key={p.name} to={locationSlug(p.name)} className="row project-row">
          <Dot tone={PROJECT_TONES[p.status]} />
          <span className="name">
            {p.name}
            <small>{[PROJECT_STATUS_LABELS[p.status], distance(p)].filter(Boolean).join(', ')}</small>
          </span>
          <span className="figure">
            {projectCost(p.value_m)}
            <small>{years(p) && sentenceCase(years(p)!)}</small>
          </span>
          <Chevron />
        </PanelLink>
      ))}
    </div>
  );
  return (
    <section className="card list">
      {half < list.length ? (
        <div className="pair">
          {column(list.slice(0, half))}
          {column(list.slice(half))}
        </div>
      ) : (
        column(list)
      )}
    </section>
  );
}

function ProjectPanel({ project: p, today }: { project: LocationProject; today: Date }) {
  const stale = daysSinceChecked(p, today) > STALE_CHECK_DAYS;
  const facts: Array<[string, string | null]> = [
    ['Cost', projectCost(p.value_m) ?? 'Not published'],
    ['When', years(p) && sentenceCase(years(p)!)],
    ['Where', distance(p) && sentenceCase(distance(p)!)],
    ['Type', sentenceCase(p.category)],
  ];
  return (
    <Panel id={locationSlug(p.name)} title={p.name}>
      <Status tone={PROJECT_TONES[p.status]}>{PROJECT_STATUS_LABELS[p.status]}</Status>
      <p>{p.summary}</p>
      <Facts items={facts.filter((f): f is [string, string] => f[1] !== null)} />
      <p className={`note ${stale ? 'text-caution!' : ''}`}>
        <Source href={p.source_url}>{p.source_name}</Source>, checked {fmtDate(p.checked_on)}
        {stale && ', over six months ago'}. Distances are in a straight line from the centre.
      </p>
    </Panel>
  );
}

function ApprovalsCard({ rows, area, span }: { rows: ReturnType<typeof approvalsByYear>; area: string; span: 4 | 6 | 12 }) {
  const latest = rows[rows.length - 1];
  const earlier = rows.slice(0, -1);
  const average = earlier.length ? earlier.reduce((s, r) => s + r.value, 0) / earlier.length : null;
  const ratio = average ? latest.value / average : null;
  return (
    <Tile span={span} odd={span === 4}>
      <CardHead>Non-residential building approved</CardHead>
      <Big unit={`in the year to June ${latest.date.slice(0, 4)}`}>{projectCost(latest.value)}</Big>
      <div className="mt-4">
        <Columns
          label="Non-residential building approved each financial year"
          rows={rows.map((r) => ({ day: dayOf(r.date), values: [r.value], cap: projectCost(r.value)!, under: r.year.slice(2) }))}
          keys={[{ name: 'approved', color: paintFill('steel') }]}
          value="millions"
          date="june"
          height={210}
          phoneHeight={200}
        />
      </div>
      {average !== null && ratio !== null && (
        <p className="note mt-3">
          {ratio > 1.1 ? 'Above' : ratio < 0.9 ? 'Below' : 'Close to'} the {projectCost(average)} average of the {countWord(earlier.length)} years before. {area}, ABS.
        </p>
      )}
    </Tile>
  );
}

/* ---------- the page ---------- */

/** Where a series comes from and how far it runs. */
function factSource(facts: LocationFact[], metric: string) {
  const rows = facts.filter((f) => f.metric_name === metric);
  if (!rows.length) return null;
  const last = rows.reduce((a, b) => (b.as_of > a.as_of ? b : a));
  return { url: last.source_url, last: last.as_of };
}

export default async function LocationPage({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;
  const data = await getSiteData();
  if (!data) return <SetupNotice />;

  const location = locationFromSlug([...new Set(data.propertyData.map((r) => r.location))], slug);
  if (!location) notFound();

  const detail = await getLocationDetail(location);
  const facts = detail?.facts ?? [];
  const projects = detail?.projects ?? [];
  const rows = data.propertyData.filter((r) => r.location === location);
  const all = scoreAllLocations(data.propertyData);
  const me = all.find((s) => s.location === location)!;
  const name = shortName(location);
  const today = new Date();

  const months = listingMonths(facts);
  const listings = listingsSummary(months);
  const prices = askingPriceHistory(facts);
  const people = populationSummary(facts);
  const jobs = unemploymentSummary(facts);
  const mix = industryMix(facts);
  const approvals = approvalsByYear(facts);
  const area = areaLabel(location, absAreaKind(facts));
  const checks = empiricalChecklist({ facts, projects, propertyRows: rows });
  const count = (status: string) => checks.filter((c) => c.status === status).length;

  const abs = factSource(facts, 'population');
  const dewr = factSource(facts, 'unemployment_rate');
  const sqm = rows.filter((r) => /^SQM/.test(r.source ?? '')).reduce<string | null>((d, r) => (d === null || r.date > d ? r.date : d), null);
  const checkedOn = projects.reduce((d, p) => (p.checked_on > d ? p.checked_on : d), '');
  const byHand = (metric: string) => {
    const reading = me.metrics[metric];
    const row = reading && rows.find((r) => r.metric_name === metric && r.date === reading.date);
    return row && `${fmtMonth(row.date)}, ${row.source ?? 'source not recorded'}. Entered by hand.`;
  };
  const days = byHand('days_on_market');
  const sales = byHand('sales_volume');
  const sources: Array<[ReactNode, ReactNode]> = [
    [
      <>
        Asking prices, rent, vacancy{months.length > 0 && ' and homes for sale'}
        <small>SQM Research, weekly</small>
      </>,
      sqm ? `to ${fmtDate(sqm)}` : 'No readings',
    ],
  ];
  if (abs)
    sources.push([
      <>
        {abs.url ? <Source href={abs.url}>People, building and industries</Source> : 'People, building and industries'}
        <small>Australian Bureau of Statistics, yearly</small>
      </>,
      `to ${fmtMonth(abs.last)}`,
    ]);
  if (dewr)
    sources.push([
      <>
        {dewr.url ? <Source href={dewr.url}>Unemployment</Source> : 'Unemployment'}
        <small>DEWR, Small Area Labour Markets, quarterly</small>
      </>,
      `to ${fmtMonth(dewr.last)}`,
    ]);
  if (days) sources.push([<>Days to sell<small>{days}</small></>, me.metrics.days_on_market!.value.toFixed(0)]);
  if (sales)
    sources.push([
      <>
        Homes sold<small>{sales} Areas and periods differ between locations, so this can’t be compared.</small>
      </>,
      whole(me.metrics.sales_volume!.value),
    ]);
  if (projects.length) sources.push([<>Projects<small>Each owner’s own page, checked by hand</small></>, fmtMonth(checkedOn)]);
  sources.push([<>Sales records<small>For Market size, Capital growth and Acceleration</small></>, 'Planned']);

  // Three small cards to a row, or two in a capital, which has no unemployment figures.
  const small = [people, jobs, approvals.length > 0].filter(Boolean).length === 3 ? 4 : 6;

  return (
    <>
      <PageTitle title={name} state={stateOf(location)} back={{ href: '/locations', label: 'All locations' }}>
        {verdictSentence(me.metrics, rows, listings?.changePct ?? null)}
      </PageTitle>

      {detail?.errors.facts && <Notice status="danger">The long-run figures couldn’t be read, so they’re missing: {detail.errors.facts}</Notice>}
      {detail?.errors.projects && <Notice status="danger">The projects couldn’t be read, so they’re missing: {detail.errors.projects}</Notice>}

      <div className="deck charts">
        <ScoreCard me={me} all={all} alone={prices.length < 2} />
        {prices.length > 1 && <PriceCard prices={prices} name={name} tone={scoreTone(me.score, LOCATION_GOOD)} />}

        <Tile span={12}>
          <div className="hd">
            <h2>The nine EMPIRICAL tests</h2>
            <span className="unit ml-auto">
              {count('pass')} passed{count('fail') > 0 && `, ${count('fail')} not`}
              {count('waiting') > 0 && `, ${count('waiting')} waiting`}
            </span>
          </div>
          <div className="mt-4">
            <Letters checks={checks} />
          </div>
          <p className="note mt-3">Hotspotting’s tests, answered with our own data. They sit beside the score and don’t change it.</p>
        </Tile>

        {listings && <ListingsCard months={months} name={name} />}
        {mix && <WorkCard mix={mix} wide={!listings} />}
        {people && <PeopleCard facts={facts} area={area} span={small} />}
        {jobs && <JobsCard rates={factSeries(facts, 'unemployment_rate')} area={area} span={small} />}
        {approvals.length > 0 && <ApprovalsCard rows={approvals} area={area} span={small} />}
      </div>

      {projects.length > 0 && (
        <>
          <SectionHead title="What’s being built">
            Projects within 35 km, each checked against its owner’s own page. Tap one for the details.
          </SectionHead>
          <ProjectsCard projects={projects} />
        </>
      )}

      {!facts.length && !projects.length && !detail?.errors.facts && (
        <Notice status="warning">
          {name}’s long-run figures (prices, homes for sale, people and jobs) and its projects aren’t loaded yet. They’ll show here once they are.
        </Notice>
      )}

      <Colophon fetchedAt={data.fetchedAt}>
        {INTROS[location]} Not financial advice.{' '}
        <PanelLink to="sources" className="inline-link">
          Where these figures come from
        </PanelLink>
        .
      </Colophon>

      {projects.map((p) => (
        <ProjectPanel key={p.name} project={p} today={today} />
      ))}
      <Panel id="sources" title="Where these figures come from">
        <Pairs items={sources} />
      </Panel>
    </>
  );
}
