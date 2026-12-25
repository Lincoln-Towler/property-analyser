// The panels behind Home's hero: how the market score is made, its history, and
// what each of the four pillars is made of.

import type { ReactNode } from 'react';
import type { IndicatorScore, ScoreV3Result } from '@/lib/scoring/engine';
import type { ScoreHistoryRow } from '@/lib/data';
import type { IndicatorView } from '@/lib/indicator-view';
import { NEUTRAL, buildScore } from '@/lib/score-build';
import { indicatorWords } from '@/lib/scoring/ui-helpers';
import { clamp, toPoints } from '@/lib/chart';
import { fmtDate, fmtSigned, monthName, sentenceCase } from '@/lib/format';
import { joinNames } from '@/lib/location-page';
import { SIGNAL_BANDS, bandDistances, paintFill, scoreTone, signalBand, vars } from '@/lib/theme';
import { Plot } from './charts/Plot';
import { DollarIcon, HeartIcon, HouseIcon, TrendIcon, Chevron } from './icons';
import { Panel } from './Panels';
import { Big, Meter, PanelLink, ScoreSteps, Status } from './ui';

type PillarKey = 'affordability' | 'supply_demand' | 'financial_stress' | 'momentum';

export interface Pillar {
  key: PillarKey;
  name: string;
  icon: ReactNode;
  about: string;
  /** The indicators in it, with their share. Mirrors calculateSubScores in the engine. */
  parts: Array<{ key: string; share: number; inverted?: boolean }>;
}

export const PILLARS: Pillar[] = [
  {
    key: 'affordability',
    name: 'Affordability',
    icon: <DollarIcon />,
    about: 'How hard it is to borrow and repay: the cash rate, household debt and mortgage stress.',
    parts: [
      { key: 'interest_rate', share: 40 },
      { key: 'household_debt_gdp', share: 30 },
      { key: 'mortgage_stress_rate', share: 30 },
    ],
  },
  {
    key: 'supply_demand',
    name: 'Supply and demand',
    icon: <HouseIcon />,
    about:
      'Whether homes are scarce: vacancy, building approvals and auctions. Weak auctions count in a buyer’s favour here, because there’s less competition.',
    parts: [
      { key: 'rental_vacancy_rate', share: 35 },
      { key: 'building_approvals', share: 35 },
      { key: 'auction_clearance_rate', share: 30, inverted: true },
    ],
  },
  {
    key: 'financial_stress',
    name: 'Financial health',
    icon: <HeartIcon />,
    about: 'How well households are coping: unemployment, mortgage stress and lending growth.',
    parts: [
      { key: 'unemployment_rate', share: 40 },
      { key: 'mortgage_stress_rate', share: 40 },
      { key: 'credit_growth', share: 20 },
    ],
  },
  {
    key: 'momentum',
    name: 'Momentum',
    icon: <TrendIcon />,
    about: 'Which way the readings moved over three months.',
    parts: [],
  },
];

export function ScorePanel({ result, tracked }: { result: ScoreV3Result; tracked: IndicatorView[] }) {
  const build = buildScore(result);
  const band = signalBand(result.score);
  const range = result.breakdown.confidence_interval;
  const names = new Map(build?.steps.map((s) => [s.key, s.label]));
  return (
    <Panel id="score" title={`How ${result.score.toFixed(1)} is made`}>
      <p>Every reading starts from a neutral 50. Each one pushes the score up or down by its size and its weight.</p>
      {build && (
        <ScoreSteps
          start={NEUTRAL}
          startLabel="Neutral start"
          steps={build.steps.map((s) => ({ ...s, label: names.get(s.key) }))}
          total={build.total}
          totalLabel="Market score"
          tone={band.tone}
        />
      )}
      {build && build.still.length > 0 && (
        <p>
          {sentenceCase(joinNames(build.still.map(indicatorWords)))} {build.still.length === 1 ? 'sits' : 'sit'} at 50 today, so{' '}
          {build.still.length === 1 ? 'it doesn’t' : 'they don’t'} move it.
        </p>
      )}
      <h3>What each band means</h3>
      <ul className="bands mt-3" style={vars({ n: SIGNAL_BANDS.length })}>
        {SIGNAL_BANDS.map((b) => (
          <li key={b.label} aria-current={b === band ? 'true' : undefined} style={vars({ c: paintFill(b.tone) })}>
            <i />
            <b>{sentenceCase(b.label)}</b>
            <span>
              {b.from}–{b.to}
            </span>
          </li>
        ))}
      </ul>
      {range?.level && (
        <p className="note">
          The engine puts the score between {range.lower.toFixed(1)} and {range.upper.toFixed(1)}, with {range.level.toLowerCase()} confidence. That only checks
          that every indicator has a reading, not how old each one is.
        </p>
      )}
      {tracked.length > 0 && (
        <>
          <h3>Also tracked, but not counted</h3>
          <div className="rows mt-2">
            {tracked.map((v) => (
              <PanelLink key={v.key} to={v.key} className="row grid-cols-[minmax(0,1fr)_auto_9px]">
                <span className="name">
                  {v.name}
                  <small>{v.when}</small>
                </span>
                <span className="figure">{v.reading}</span>
                <Chevron />
              </PanelLink>
            ))}
          </div>
        </>
      )}
    </Panel>
  );
}

/** The rule on the history graph: where the next band up starts. */
export function nextBandRule(score: number) {
  const { above } = bandDistances(score);
  return above && { at: above.at, label: `${sentenceCase(above.label)} starts at ${above.at}` };
}

/** Values the score's own graphs must reach, so the band edges are in view. */
export function bandReach(score: number): number[] {
  const { from, to } = signalBand(score);
  return [from + 1, clamp(to + 8, 0, 100)];
}

export function HistoryPanel({ history, score, previous }: { history: ScoreHistoryRow[]; score: number; previous: { score: number; date: string } | null }) {
  if (history.length < 2) return null;
  const rule = nextBandRule(score);
  const { below, above } = bandDistances(score);
  const near = [
    below && `${below.distance.toFixed(1)} above ${sentenceCase(below.label)}`,
    above && `${above.distance.toFixed(1)} below ${sentenceCase(above.label)}`,
  ].filter(Boolean);
  return (
    <Panel id="history" title={`Market score since ${monthName(history[0].score_date)}`}>
      {previous && (
        <>
          <div className="big">{fmtSigned(score - previous.score)}</div>
          <p className="unit mt-1">
            since {fmtDate(previous.date)}, from {previous.score.toFixed(1)} to {score.toFixed(1)}
          </p>
        </>
      )}
      <Plot
        label={`Market score each day since ${fmtDate(history[0].score_date)}, latest ${score.toFixed(1)}`}
        lines={[{ points: toPoints(history.map((r) => ({ date: r.score_date, value: r.final_score }))), tone: 'steel', bands: SIGNAL_BANDS, width: 3 }]}
        value="score"
        tick="plain"
        date="day"
        include={bandReach(score)}
        rules={rule ? [{ ...rule, tone: 'tertiary' }] : []}
      />
      <p>The line takes the colour of the band it’s in. Drag along it to read any day. Today it’s {near.join(' and ')}.</p>
    </Panel>
  );
}

export function PillarPanel({ pillar, value, scores, views }: { pillar: Pillar; value: number; scores: Record<string, IndicatorScore>; views: IndicatorView[] }) {
  const view = (key: string) => views.find((v) => v.key === key);
  const moves = views.filter((v) => v.scored && v.scored.trend !== 'n/a');
  const count = (trend: string) => moves.filter((v) => v.scored!.trend === trend).length;
  const against = moves.filter((v) => v.scored!.trend_bonus < 0).length;
  const moved = count('rising') + count('falling');
  return (
    <Panel id={pillar.key} title={pillar.name}>
      <Big unit="out of 100">{Math.round(value)}</Big>
      <p>
        {pillar.about}
        {pillar.key === 'momentum' &&
          ` ${count('rising')} rose, ${count('falling')} fell and ${count('stable')} held steady. ${
            moved ? `${against === moved ? 'Every move' : `${against} of the ${moved} moves`} went the wrong way.` : ''
          }`}
      </p>
      <h3>{pillar.parts.length ? 'What it’s made of' : 'Three months, reading by reading'}</h3>
      <div className="rows mt-2">
        {pillar.parts.map((part) => {
          const v = view(part.key);
          const raw = scores[part.key]?.score;
          if (!v || raw === undefined) return null;
          return (
            <PanelLink key={part.key} to={part.key} className="row pillar-row">
              <span className="name">
                {v.name}
                <small>counts for {part.share}%</small>
              </span>
              <span className="figure">{v.reading}</span>
              <Meter score={part.inverted ? 100 - raw : raw} />
              <Chevron />
            </PanelLink>
          );
        })}
        {!pillar.parts.length &&
          moves.map((v) => {
            const { trend, trend_bonus } = v.scored!;
            return (
              <PanelLink key={v.key} to={v.key} className="row grid-cols-[minmax(0,1fr)_auto_9px]">
                <span className="name">{v.name}</span>
                <Status tone={trend_bonus < 0 ? 'danger' : trend_bonus > 0 ? 'go' : 'steel'}>
                  {trend === 'rising' ? 'Rose' : trend === 'falling' ? 'Fell' : 'Steady'}
                </Status>
                <Chevron />
              </PanelLink>
            );
          })}
      </div>
    </Panel>
  );
}

/** A pillar's gauge on the hero: a tube that fills to its score. */
export function PillarTube({ pillar, value }: { pillar: Pillar; value: number }) {
  return (
    <PanelLink to={pillar.key} label={`${pillar.name}: ${Math.round(value)} out of 100`} style={vars({ c: paintFill(scoreTone(value)) })}>
      <b>{Math.round(value)}</b>
      {/* The symbol is drawn light on the empty tube and dark on the fill, so a low
          reading doesn't cut it in half. */}
      <span className="tube" style={vars({ p: clamp(value, 0, 100) / 100 })}>
        {pillar.icon}
        <i />
        <span>{pillar.icon}</span>
      </span>
      {pillar.name}
    </PanelLink>
  );
}
