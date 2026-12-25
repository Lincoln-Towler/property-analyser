// The scenarios behind the scoring parity test, scored by the site's own engine.

import { calculateMarketScoreV3, type PropertyPoint, type ScoreV3Result, type SeriesMap } from '../src/lib/scoring/engine';
import golden from './fixtures/golden.json';

export type ScenarioName = keyof typeof golden.scenarios;

const NOW = new Date(`${golden.generated_on}T12:00:00Z`);

/** Every scenario that has a reading to score. */
export const scenarioNames = (Object.keys(golden.scenarios) as ScenarioName[]).filter((name) => name !== 'empty');

export function scoreScenario(name: ScenarioName): ScoreV3Result {
  const { indicators, property_data } = golden.scenarios[name].inputs;
  const series: SeriesMap = {};
  for (const row of indicators) (series[row.name] ??= []).push({ date: row.date, value: row.value });
  const places: PropertyPoint[] = (property_data as Array<{ location: string; metric: string; date: string; value: number }>).map((p) => ({
    date: p.date,
    location: p.location,
    metric_name: p.metric,
    value: p.value,
  }));
  return calculateMarketScoreV3(series, places, NOW);
}
