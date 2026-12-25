// Runs the health check behind the light in the header. Every page has the light,
// so every page runs it when it refreshes, at most once an hour. It adds five
// short database reads, and the publishers' files come from Next's daily cache.

import 'server-only';
import { cache } from 'react';
import { getBtcData } from './btc';
import { ABS_SAVED_ON, ABS_SIGNS, cycleSignSources, fetchCycleSigns, withSavedCopy } from './cycle-signs';
import { getLocationFactsDates, getSiteData } from './data';
import { buildFeedHealth } from './feed-health';
import { healthView, type HealthView } from './health-view';
import { auditPropertyData } from './property-audit';
import { buildAudit } from './scoring/engine';

/** Null when the site has no database to read, as in a fresh checkout. */
export const getHealth = cache(async (): Promise<(HealthView & { checkedAt: string }) | null> => {
  const now = new Date();
  // Bitcoin's tables have their own key, so that read can fail on its own
  const bitcoin = getBtcData().catch((error: unknown) => {
    console.error('The data health check couldn’t read Bitcoin’s tables.', error);
    return null;
  });
  const [data, btc, locationFacts, signs] = await Promise.all([getSiteData(), bitcoin, getLocationFactsDates(), fetchCycleSigns()]);
  if (!data) return null;
  const { saved } = withSavedCopy(signs, now);
  const view = healthView({
    health: buildFeedHealth({
      series: data.series,
      propertyData: data.propertyData,
      scoreHistory: data.scoreHistory,
      btc,
      locationFacts,
      // The live files, not the saved copy, so an outage still shows
      siteSources: cycleSignSources(signs),
      now,
    }),
    audit: buildAudit(data.series, now),
    places: auditPropertyData(data.propertyData),
    adjustments: data.adjustments,
    factsError: locationFacts?.error,
    copy: saved.length
      ? { publisher: 'The ABS', savedOn: ABS_SAVED_ON, complete: ABS_SIGNS.every((key) => signs[key].length > 0 || saved.includes(key)) }
      : null,
    now,
  });
  return { ...view, checkedAt: now.toISOString() };
});
