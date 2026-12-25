// One location at a glance: its score and how it's made, its asking price since
// 2009, the EMPIRICAL tests and the projects nearby. Home and Locations share it.
// Everything else we hold is on the location's own page.

import Link from 'next/link';
import type { PropertyPoint } from '@/lib/scoring/engine';
import { LOCATION_SCORE_START, formatMetric, locationScoreParts, type ScoredLocation, type ScoredMetric } from '@/lib/scoring/location';
import { PROJECT_STATUS_LABELS, askingPriceHistory, belowPeak, worstFall, type LocationFact, type LocationProject } from '@/lib/location-facts';
import { empiricalChecklist, fmtMonthRange } from '@/lib/location-checklist';
import { fullName, locationSlug, rankText, shortName } from '@/lib/location-page';
import { toPoints } from '@/lib/chart';
import { fmtPriceCompact, fmtSigned } from '@/lib/format';
import { LOCATION_GOOD, scoreTone, paintFill, vars } from '@/lib/theme';
import { RangedPlot } from './charts/Plot';
import { Chevron } from './icons';
import { Letters } from './Letters';
import { Panel } from './Panels';
import { Big, Facts, StaleDate } from './ui';

export const METRIC_NAMES: Record<ScoredMetric, string> = {
  annual_growth: 'Growth',
  rental_yield: 'Yield',
  vacancy_rate: 'Vacancy',
  days_on_market: 'Days to sell',
};

/** A location's score as one bar out of 100: what it starts from, then what each
 *  reading adds. The bar is always as long as the score. */
export function ScoreBar({ scored }: { scored: ScoredLocation }) {
  const parts = locationScoreParts(scored.metrics);
  const lost = parts.filter((p) => p.points < 0).reduce((sum, p) => sum + p.points, 0);
  const gains = parts.filter((p) => p.points > 0);
  const spoken = parts.filter((p) => p.points).map((p) => `${METRIC_NAMES[p.metric].toLowerCase()} ${fmtSigned(p.points, 0)}`);
  return (
    <div className="build" role="img" aria-label={`Starts at ${LOCATION_SCORE_START}${spoken.length ? `, then ${spoken.join(', ')}` : ''}: ${scored.score}`}>
      <i className="start" style={vars({ p: LOCATION_SCORE_START + lost, c: 'color-mix(in srgb, var(--color-steel) 32%, transparent)' })}>
        {LOCATION_SCORE_START}
        {lost < 0 && ` ${fmtSigned(lost, 0)}`}
      </i>
      {gains.map((p) => (
        <i key={p.metric} className={p.points < 8 ? 'thin' : undefined} style={vars({ p: p.points, c: paintFill('go') })}>
          {fmtSigned(p.points, 0)}
        </i>
      ))}
    </div>
  );
}

/** Each reading, with the points it gives. */
export function scoreFacts(scored: ScoredLocation): Array<[string, React.ReactNode]> {
  return locationScoreParts(scored.metrics).map((p) => [
    `${METRIC_NAMES[p.metric]}, ${p.points ? `${fmtSigned(p.points, 0)} points` : 'no points'}`,
    <>
      {formatMetric(p.metric, p.reading?.value)}
      <span className="note block font-normal tracking-normal">
        <StaleDate date={p.reading?.date} latest={scored.latestDate} />
      </span>
    </>,
  ]);
}

interface LocationPanelProps {
  me: ScoredLocation;
  all: ScoredLocation[];
  rows: PropertyPoint[];
  facts: LocationFact[];
  projects: LocationProject[];
}

/** A project's cost, when its owner publishes one: '$450M', '$12.5B'. */
export function projectCost(value: number | null): string | null {
  if (value === null) return null;
  return value >= 1000 ? `$${(value / 1000).toFixed(1)}B` : `$${Math.round(value).toLocaleString('en-AU')}M`;
}

export function LocationPanel({ me, all, rows, facts, projects }: LocationPanelProps) {
  const name = shortName(me.location);
  const slug = locationSlug(me.location);
  const prices = askingPriceHistory(facts);
  const points = toPoints(prices);
  const peak = belowPeak(prices);
  const fall = worstFall(prices);
  const checks = facts.length ? empiricalChecklist({ facts, projects, propertyRows: rows }) : [];
  const count = (status: string) => checks.filter((c) => c.status === status).length;
  const nearby = projects.filter((p) => p.status !== 'complete' && p.status !== 'cancelled').slice(0, 4);
  return (
    <Panel id={slug} title={fullName(me.location)}>
      <Big unit="out of 100">{me.score}</Big>
      <p className="unit mt-1">{rankText(all, me.location)}</p>
      <div className="mt-5">
        <ScoreBar scored={me} />
      </div>
      <Facts items={scoreFacts(me)} />
      {points.length > 1 && (
        <>
          <h3>Asking price, 3-bed houses</h3>
          <p>
            {fmtPriceCompact(points[points.length - 1][1])}
            {peak && (peak.pct >= 0.05 ? `, ${peak.pct.toFixed(1)}% below its high` : ', its highest yet')}.
            {fall && ` Its worst fall since ${prices[0].date.slice(0, 4)} was ${fall.pct.toFixed(1)}%, from ${fmtMonthRange(fall.peak.date, fall.trough.date)}.`}
          </p>
          <RangedPlot
            label={`${name} asking price since ${prices[0].date.slice(0, 4)}, latest ${fmtPriceCompact(points[points.length - 1][1])}`}
            lines={[{ points, tone: scoreTone(me.score, LOCATION_GOOD), width: 2.75 }]}
            value="price"
            date="month"
            height={230}
            phoneHeight={210}
            views={[{ name: '5 years', from: points[points.length - 1][0] - 1827 }, { name: `Since ${prices[0].date.slice(0, 4)}` }]}
            start={1}
          />
        </>
      )}
      {checks.length > 0 && (
        <>
          <h3>
            EMPIRICAL: {count('pass')} of 9 passed{count('waiting') > 0 && `, ${count('waiting')} waiting for data`}
          </h3>
          <div className="mt-4">
            <Letters checks={checks} />
          </div>
        </>
      )}
      {nearby.length > 0 && (
        <>
          <h3>Projects nearby</h3>
          <dl className="pairs">
            {nearby.map((p) => (
              <div key={p.name}>
                <dt>
                  {p.name}
                  <small>{PROJECT_STATUS_LABELS[p.status]}</small>
                </dt>
                <dd>{projectCost(p.value_m) ?? <span className="font-normal text-tertiary">no figure</span>}</dd>
              </div>
            ))}
          </dl>
        </>
      )}
      <Link href={`/locations/${slug}`} className="push">
        Everything on {name} <Chevron />
      </Link>
      <p className="note">Prices and vacancy from SQM Research. The nine tests are Hotspotting’s, answered with our own data.</p>
    </Panel>
  );
}

