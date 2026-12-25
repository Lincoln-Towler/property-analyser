import type { Metadata } from 'next';
import { getLocationsOverview, getSiteData } from '@/lib/data';
import { scoreAllLocations, type ScoredLocation } from '@/lib/scoring/location';
import { askingPriceHistory, type LocationFact } from '@/lib/location-facts';
import { locationSlug, shortName, stateOf } from '@/lib/location-page';
import type { Place, PlaceReading } from '@/lib/location-rank';
import { toPoints } from '@/lib/chart';
import { fmtDate } from '@/lib/format';
import { LocationPanel } from '@/components/LocationPanel';
import { PlaceRanking } from '@/components/PlaceRanking';
import { SetupNotice } from '@/components/SetupNotice';
import { Colophon, Notice, PageTitle } from '@/components/ui';

export const revalidate = 3600;
export const metadata: Metadata = { title: 'Locations' };

function toPlace(scored: ScoredLocation, facts: LocationFact[]): Place {
  const reading = (metric: string): PlaceReading | undefined => {
    const r = scored.metrics[metric];
    return r && { value: r.value, date: r.date };
  };
  return {
    slug: locationSlug(scored.location),
    name: shortName(scored.location),
    state: stateOf(scored.location),
    score: scored.score,
    latest: scored.latestDate,
    points: toPoints(askingPriceHistory(facts)),
    readings: {
      price: reading('median_price'),
      growth: reading('annual_growth'),
      yield: reading('rental_yield'),
      vacancy: reading('vacancy_rate'),
      days: reading('days_on_market'),
    },
  };
}

export default async function LocationsPage() {
  const [data, overview] = await Promise.all([getSiteData(), getLocationsOverview()]);
  if (!data) return <SetupNotice />;

  const rows = data.propertyData;
  if (!rows.length) {
    const failed = data.errors.propertyData;
    return (
      <>
        <PageTitle title="Locations" />
        {failed ? (
          <Notice status="danger">
            The locations’ readings couldn’t be read, so there’s nothing to rank. The table itself isn’t empty. The database said: {failed}
          </Notice>
        ) : (
          <Notice status="warning">No location has had a reading in the last 12 months, so there’s nothing to rank yet.</Notice>
        )}
      </>
    );
  }

  const scored = scoreAllLocations(rows);
  const known = overview?.byLocation ?? {};
  const latest = scored.reduce<string | null>((d, s) => (s.latestDate && (!d || s.latestDate > d) ? s.latestDate : d), null);

  return (
    <>
      <PlaceRanking places={scored.map((s) => toPlace(s, known[s.location]?.facts ?? []))} />

      {overview?.errors.facts && (
        <Notice status="danger">The long-run prices couldn’t be read, so the graphs are missing: {overview.errors.facts}</Notice>
      )}

      <Colophon fetchedAt={data.fetchedAt}>
        Every score starts at 50 and moves with growth, yield, vacancy and days to sell. Prices are SQM Research’s 13-week average asking price for
        3-bed houses, not what homes sold for, and growth is measured on them. Days to sell is entered by hand, so it can be older: an older reading
        shows its month. {latest && `Newest reading ${fmtDate(latest)}.`} Not financial advice.
      </Colophon>

      {scored.map((s) => (
        <LocationPanel
          key={s.location}
          me={s}
          all={scored}
          rows={rows.filter((r) => r.location === s.location)}
          facts={known[s.location]?.facts ?? []}
          projects={known[s.location]?.projects ?? []}
        />
      ))}
    </>
  );
}
