// The panels behind Home's hero: how the market score is made, its history, and
// what each of the four pillars is made of.

import type { ReactNode } from 'react';
import type { IndicatorScore, ScoreV3Result } from '@/lib/scoring/engine';
import type { ScoreHistoryRow } from '@/lib/data';
import type { IndicatorView } from '@/lib/indicator-view';
import { NEUTRAL, NOTHING, buildScore } from '@/lib/score-build';
import { mainCause, movesOf, type Cause } from '@/lib/score-moves';
import { INDICATORS_CONFIG } from '@/lib/scoring/config';
import { indicatorWords } from '@/lib/scoring/ui-helpers';
import { clamp, dayOf, toPoints } from '@/lib/chart';
import { fmtDate, fmtSigned, monthName, sentenceCase } from '@/lib/format';
import { joinNames } from '@/lib/location-page';
import { SIGNAL_BANDS, bandDistances, paintFill, scoreTone, signalBand, vars } from '@/lib/theme';
import { ScoreMoves, type MoveStop } from './ScoreMoves';
import { DollarIcon, HeartIcon, HouseIcon, TrendIcon, Chevron } from './icons';
import { Panel } from './Panels';
import { Big, Dot, Figures, Meter, PanelLink, ScoreSteps, Status } from './ui';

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
  const { below, above } = bandDistances(result.score);
  const near = [
    below && `${below.distance.toFixed(1)} above ${sentenceCase(below.label)}`,
    above && `${above.distance.toFixed(1)} below ${sentenceCase(above.label)}`,
  ].filter(Boolean);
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
      <p>
        Today’s {result.score.toFixed(1)} is {near.join(' and ')}.
      </p>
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

/** The saved days as a line. */
export const scorePoints = (history: ScoreHistoryRow[]) => toPoints(history.map((r) => ({ date: r.score_date, value: r.final_score })));

/** Values the score's own graphs must reach, so the band edges are in view. */
export function bandReach(score: number): number[] {
  const { from, to } = signalBand(score);
  return [from + 1, clamp(to + 8, 0, 100)];
}

/** A change in the score: from when, from what to what, and why. */
export interface ScoreChange {
  /** 'since 24 Nov 2026', or 'on 13 Dec 2026'. */
  when: string;
  from: number;
  to: number;
  causes: Cause[];
}

/** What caused a change. Each reading opens its own panel. */
function Causes({ causes, moved }: { causes: Cause[]; moved: boolean }) {
  if (!causes.length) {
    return <p className="note">{moved ? 'The details behind this one weren’t saved, so the cause isn’t known.' : 'No reading has changed what it adds or takes away.'}</p>;
  }
  return (
    <div className="rows">
      {causes.map((c) => {
        const cells = (
          <>
            <Dot tone={c.change < 0 ? 'danger' : 'go'} />
            <span className="name">
              {c.name}
              <small>{c.how}</small>
            </span>
            <b>{fmtSigned(c.change)}</b>
          </>
        );
        const opens = c.key in INDICATORS_CONFIG || c.key === 'cycle';
        return opens ? (
          <PanelLink key={c.key} to={c.key} className="row project-row">
            {cells}
            <Chevron />
          </PanelLink>
        ) : (
          <div key={c.key} className="row project-row">
            {cells}
          </div>
        );
      })}
    </div>
  );
}

function moveStop(at: number, { when, from, to, causes }: ScoreChange): MoveStop {
  const change = fmtSigned(to - from);
  const moved = Math.abs(to - from) >= NOTHING;
  const span = `${when}, from ${from.toFixed(1)} to ${to.toFixed(1)}`;
  const why = mainCause(causes, to - from) ?? (moved ? 'Cause not saved' : 'No change overall');
  return {
    at,
    says: `${change} ${span}. ${why}.`,
    head: (
      <>
        <p className="big">{change}</p>
        <p className="unit">{span}</p>
        <p className="why">{why}</p>
      </>
    ),
    causes: <Causes causes={causes} moved={moved} />,
  };
}

/** The score's line with a stop at every change. It opens on today, which shows the
 *  same change as the card. */
export function HistoryPanel({ history, score, recent }: { history: ScoreHistoryRow[]; score: number; recent: ScoreChange }) {
  if (history.length < 2) return null;
  const rule = nextBandRule(score);
  const first = history[0].score_date;
  const moves = movesOf(history.map((r) => ({ date: r.score_date, score: r.final_score, made: r.made })));
  return (
    <Panel id="history" title={`Market score since ${monthName(first)}`}>
      <ScoreMoves
        stops={[...moves.map((m) => moveStop(dayOf(m.date), { ...m, when: `on ${fmtDate(m.date)}` })), moveStop(dayOf(history[history.length - 1].score_date), recent)]}
        hint={moves.length ? 'Each dot is a change. Tap one to see why.' : 'It hasn’t changed yet.'}
        label={`Market score each day since ${fmtDate(first)}. The arrow keys step through each change.`}
        lines={[{ points: scorePoints(history), tone: 'steel', bands: SIGNAL_BANDS, width: 3, step: true }]}
        value="score"
        tick="plain"
        include={bandReach(score)}
        rules={rule ? [{ ...rule, tone: 'tertiary' }] : []}
      />
      {moves.length > 0 && (
        <Figures
          title="Every change"
          head={['Day', 'Change']}
          rows={[...moves].reverse().map((m) => [
            <>
              {fmtDate(m.date)}
              <small>{mainCause(m.causes, m.to - m.from)}</small>
            </>,
            fmtSigned(m.to - m.from),
          ])}
        />
      )}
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
