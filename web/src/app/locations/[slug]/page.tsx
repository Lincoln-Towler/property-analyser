import type { Metadata } from 'next';
import Link from 'next/link';
import { notFound } from 'next/navigation';
import { getLocationDetail, getSiteData } from '@/lib/data';
import { scoreAllLocations, locationScoreParts } from '@/lib/scoring/location';
import {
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
  PROJECT_STATUS_LABELS,
  PROJECT_STATUS_ORDER,
  type LocationFact,
  type LocationProject,
} from '@/lib/location-facts';
import { empiricalChecklist, fmtMonthLong, fmtMonthRange } from '@/lib/location-checklist';
import { areaLabel, locationFromSlug, locationSlug, rankText, verdictSentence } from '@/lib/location-page';
import { LocationScoreBuild } from '@/components/LocationScoreBuild';
import { EmpiricalChecklist } from '@/components/EmpiricalChecklist';
import { ApprovalsChart, ListingsChart, PriceHistoryChart, UnemploymentChart } from '@/components/LocationHistory';
import { SetupNotice } from '@/components/SetupNotice';
import { Bar, Card, DataStamp, PageHeader, Row, SectionTitle } from '@/components/ui';
import { LOCATION_GOOD, scoreTone } from '@/lib/theme';
import { fmtDate, fmtMonthYear, fmtPriceCompact } from '@/lib/format';

export const revalidate = 3600;

/** What each place is, and which area each source covers: SQM reads the
 *  postcode, while ABS and DEWR report the whole council area. */
const INTROS: Record<string, string> = {
  'Wodonga VIC':
    'Regional city on the Murray River, twin city to Albury across the NSW border. SQM’s figures cover postcode 3690; ABS and DEWR cover the City of Wodonga council area.',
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
  return { title: location ? `${location} · Property Analyser` : 'Property Analyser' };
}

const whole = (n: number) => Math.round(n).toLocaleString('en-AU');
const signedWhole = (n: number) => `${n > 0 ? '+' : n < 0 ? '−' : ''}${whole(Math.abs(n))}`;
const signedPct = (n: number) => `${n > 0 ? '+' : n < 0 ? '−' : ''}${Math.abs(n).toFixed(1)}%`;

function ExternalLink({ href, children }: { href: string; children: React.ReactNode }) {
  return (
    <a href={href} target="_blank" rel="noreferrer" className="text-primary hover:text-accent">
      {children} <span className="text-accent">↗</span>
    </a>
  );
}

/** $m as published: 558 → '$558m', 15.75 → '$15.75m'. */
const millions = (v: number) => `$${v >= 100 ? whole(v) : Number(v.toFixed(2))}m`;

const NUMBER_WORDS = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'];
const count = (n: number) => NUMBER_WORDS[n] ?? String(n);

function projectMeta(p: LocationProject): string {
  const started = p.status === 'cancelled' ? `started ${p.start_year}` : `from ${p.start_year}`;
  const years =
    p.start_year && p.finish_year ? `${p.start_year}–${p.finish_year}` : p.finish_year ? `${p.finish_year}` : p.start_year ? started : null;
  const distance = p.distance_km === null ? null : p.distance_km < 1 ? 'under 1 km away' : `${Math.round(p.distance_km)} km away`;
  const value = p.value_m === null ? null : millions(p.value_m);
  return [p.category[0].toUpperCase() + p.category.slice(1), value, distance, years].filter(Boolean).join(' · ');
}

function Projects({ projects }: { projects: LocationProject[] }) {
  const today = new Date();
  return (
    <div className="space-y-4">
      {PROJECT_STATUS_ORDER.map((status) => {
        const list = projects.filter((p) => p.status === status);
        if (!list.length) return null;
        return (
          <div key={status}>
            <h3 className="mb-1.5 text-[13px] font-semibold text-secondary">{PROJECT_STATUS_LABELS[status]}</h3>
            <ul className="space-y-3">
              {list.map((p) => {
                const stale = daysSinceChecked(p, today) > 182;
                return (
                  <li key={p.name}>
                    <p className="text-sm font-medium">
                      <ExternalLink href={p.source_url}>{p.name}</ExternalLink>
                    </p>
                    <p className="text-xs text-tertiary">{projectMeta(p)}</p>
                    <p className="mt-0.5 text-[13px] text-secondary">{p.summary}</p>
                    <p className={`text-xs ${stale ? 'text-caution' : 'text-tertiary'}`}>
                      {p.source_name}, checked {fmtDate(p.checked_on)}
                      {stale && ', over six months ago'}
                    </p>
                  </li>
                );
              })}
            </ul>
          </div>
        );
      })}
    </div>
  );
}

/** The source of a fact series, for the Sources card. */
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

  const scored = scoreAllLocations(data.propertyData);
  const me = scored.find((s) => s.location === location)!;
  const rows = data.propertyData.filter((r) => r.location === location);
  const tone = scoreTone(me.score, LOCATION_GOOD);

  const months = listingMonths(facts);
  const listings = listingsSummary(months);
  const checks = empiricalChecklist({ facts, projects, propertyRows: rows });
  const prices = askingPriceHistory(facts);
  const fall = worstFall(prices);
  const peak = belowPeak(prices);
  const people = populationSummary(facts);
  const jobs = unemploymentSummary(facts);
  const mix = industryMix(facts);
  const unemployment = factSeries(facts, 'unemployment_rate');
  const approvals = approvalsByYear(facts);
  const latestApproval = approvals[approvals.length - 1];
  const earlierApprovals = approvals.slice(0, -1);
  const earlierAverage = earlierApprovals.length ? earlierApprovals.reduce((s, r) => s + r.value, 0) / earlierApprovals.length : null;

  const days = me.metrics.days_on_market;
  const daysSource = days ? rows.find((r) => r.metric_name === 'days_on_market' && r.date === days.date)?.source : null;
  const sqmLatest = rows
    .filter((r) => /^SQM/.test(r.source ?? ''))
    .reduce<string | null>((d, r) => (d === null || r.date > d ? r.date : d), null);
  const absSource = factSource(facts, 'population');
  const area = areaLabel(location, absAreaKind(facts));
  const dewrSource = factSource(facts, 'unemployment_rate');
  const checkedOn = projects.reduce((d, p) => (p.checked_on > d ? p.checked_on : d), '');

  return (
    <div className="space-y-2.5">
      <Link href="/locations" className="inline-block px-1 text-[13px] text-accent hover:text-primary">
        ← All locations
      </Link>
      <PageHeader title={location}>{INTROS[location] ?? 'Scored on the same rules as every location, from SQM’s weekly feed.'}</PageHeader>

      <div className="grid gap-2.5 md:grid-cols-2">
        <section className={`rounded-xl p-4 text-ink sm:p-5 ${tone.bar}`}>
          <h2 className="text-[13px] font-semibold">Market now</h2>
          <p className="mt-1 flex items-baseline gap-2">
            <span className="text-[56px] font-light leading-none tracking-tight">{me.score}</span>
            <span className="text-sm font-medium">of 100</span>
          </p>
          <p className="mt-2 text-sm font-medium">{rankText(scored, location)}</p>
          <p className="mt-2 text-sm">{verdictSentence(me.metrics, rows, listings?.changePct ?? null)}</p>
        </section>

        <Card>
          <SectionTitle right="Same rules as every location">How the score is made</SectionTitle>
          <LocationScoreBuild parts={locationScoreParts(me.metrics)} score={me.score} latestDate={me.latestDate} />
        </Card>
      </div>

      <Card>
        <SectionTitle right="Beside the score, not in it">Long-term checklist</SectionTitle>
        <EmpiricalChecklist checks={checks} />
      </Card>

      {detail?.errors.facts && (
        <Card as="div">
          <p className="text-sm text-danger">The location_facts query failed, so the long-run figures are missing: {detail.errors.facts}</p>
        </Card>
      )}

      {prices.length >= 2 && (
        <Card>
          <SectionTitle right="3-bed houses, SQM’s 13-week average">Asking price since {prices[0].date.slice(0, 4)}</SectionTitle>
          <PriceHistoryChart points={prices} fall={fall} />
          <p className="mt-2 text-[13px] text-secondary">
            From {fmtPriceCompact(prices[0].value)} in {fmtMonthLong(prices[0].date)} to {fmtPriceCompact(prices[prices.length - 1].value)}.
            {fall && (
              <>
                {' '}
                The worst fall was {fall.pct.toFixed(1)}%, from {fmtMonthRange(fall.peak.date, fall.trough.date)}.
              </>
            )}
            {peak && peak.pct >= 0.05 && (
              <>
                {' '}
                Today&apos;s price is {peak.pct.toFixed(1)}% below the {fmtMonthLong(peak.peak.date)} high of {fmtPriceCompact(peak.peak.value)}.
              </>
            )}
            {peak && peak.pct < 0.05 && <> It&apos;s at a record high.</>}
          </p>
        </Card>
      )}

      {listings && (
        <Card>
          <SectionTitle right="Monthly, by how long they’ve been listed">Homes for sale</SectionTitle>
          <p className="mb-3 text-sm text-secondary">
            <strong className="font-semibold text-primary">{whole(listings.latest.total)}</strong> in {fmtMonthLong(listings.latest.date)}
            {listings.changePct !== null && (
              <>
                , {listings.changePct >= 0 ? 'up' : 'down'} {Math.abs(Math.round(listings.changePct))}% on a year earlier
              </>
            )}
            . {Math.round(listings.over90Pct)}% had been listed for more than 90 days.
          </p>
          <ListingsChart months={months} />
        </Card>
      )}

      {(people || jobs || mix) && (
        <Card>
          <SectionTitle right={area}>People and jobs</SectionTitle>
          <div className="grid gap-x-8 gap-y-4 md:grid-cols-2">
            <div>
              {people && (
                <dl>
                  <Row label={`People, ${fmtMonthLong(people.latest.date)}`}>{whole(people.latest.value)}</Row>
                  {people.yearGrowthPct !== null && <Row label="Growth in the year">{signedPct(people.yearGrowthPct)}</Row>}
                  {people.netOverseas !== null && <Row label="Net arrivals from overseas">{signedWhole(people.netOverseas)}</Row>}
                  {people.netInternal !== null && <Row label="Net arrivals from the rest of Australia">{signedWhole(people.netInternal)}</Row>}
                  {jobs && <Row label={`Unemployment, ${fmtMonthLong(jobs.latest.date)}`}>{jobs.latest.value.toFixed(1)}%</Row>}
                </dl>
              )}
              {unemployment.length >= 2 && (
                <div className="mt-4">
                  <h3 className="mb-2 text-[13px] font-semibold text-secondary">Unemployment since {unemployment[0].date.slice(0, 4)}</h3>
                  <UnemploymentChart points={unemployment} />
                </div>
              )}
            </div>
            {mix && (
              <div>
                <h3 className="mb-2 text-[13px] font-semibold text-secondary">
                  Where working residents work, Census {mix.date.slice(0, 4)}
                </h3>
                <ul className="space-y-2">
                  {mix.shares.slice(0, 6).map((s) => (
                    <li key={s.industry}>
                      <div className="mb-1 flex items-baseline justify-between gap-3 text-[13px]">
                        <span className="text-secondary">{s.industry}</span>
                        <span className="tabular-nums text-primary">{s.share.toFixed(1)}%</span>
                      </div>
                      <Bar value={(s.share / mix.shares[0].share) * 100} fill="bg-accent" />
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        </Card>
      )}

      {(approvals.length > 0 || projects.length > 0) && (
        <Card>
          <SectionTitle>Infrastructure and investment</SectionTitle>
          {approvals.length > 0 && latestApproval && (
            <div className="mb-5">
              <h3 className="mb-2 text-[13px] font-semibold text-secondary">Non-residential building approved, by financial year</h3>
              <ApprovalsChart rows={approvals} />
              {earlierAverage !== null && (
                <p className="mt-2 text-[13px] text-secondary">
                  {millions(latestApproval.value)} in {latestApproval.year}, against an average of {millions(Math.round(earlierAverage))} a year
                  in the {count(earlierApprovals.length)} years before. {area}, ABS.
                </p>
              )}
            </div>
          )}
          {projects.length > 0 && (
            <>
              <p className="mb-3 text-[13px] text-secondary">
                Projects within 35 km, each checked against its owner&apos;s own page. Distances are in a straight line from the town centre.
              </p>
              <Projects projects={projects} />
            </>
          )}
        </Card>
      )}

      {!facts.length && !projects.length && (
        <Card>
          <SectionTitle>More detail to come</SectionTitle>
          <p className="text-sm text-secondary">
            This location&apos;s long-run figures (population, jobs, price history and homes for sale) and its projects aren&apos;t loaded yet.
            <Link href={`/locations/${locationSlug('Wodonga VIC')}`} className="text-accent hover:text-primary">
              Wodonga
            </Link>{' '}
            has them all, as the first location done.
          </p>
        </Card>
      )}

      <Card>
        <SectionTitle>Sources</SectionTitle>
        <dl>
          <Row label="SQM Research">
            Asking prices, rents, vacancy{months.length ? ' and listings' : ''}
            {sqmLatest && <span className="block text-xs text-tertiary">Weekly, to {fmtDate(sqmLatest)}</span>}
          </Row>
          {absSource?.url && (
            <Row label="ABS">
              <ExternalLink href={absSource.url}>Population, migration, approvals, industries</ExternalLink>
              <span className="block text-xs text-tertiary">Yearly, to {fmtMonthLong(absSource.last)}</span>
            </Row>
          )}
          {dewrSource?.url && (
            <Row label="DEWR">
              <ExternalLink href={dewrSource.url}>Small Area Labour Markets</ExternalLink>
              <span className="block text-xs text-tertiary">Quarterly, to {fmtMonthLong(dewrSource.last)}</span>
            </Row>
          )}
          {days && (
            <Row label="Days on market">
              Entered by hand
              <span className="block text-xs text-tertiary">
                {daysSource ?? 'Source not recorded'}, {fmtMonthYear(days.date)}
              </span>
            </Row>
          )}
          {projects.length > 0 && (
            <Row label="Projects">
              Each links to its owner
              <span className="block text-xs text-tertiary">Checked by hand, {fmtMonthLong(checkedOn)}</span>
            </Row>
          )}
          <Row label="Sales records">
            Planned
            <span className="block text-xs text-tertiary">For Market size, Capital growth and Acceleration</span>
          </Row>
        </dl>
      </Card>

      <DataStamp fetchedAt={data.fetchedAt} />
    </div>
  );
}
