// "How the score is made" on a location's page: the starting 50, what each
// reading added or took away, and the score. Plain HTML bars in percent, like
// BtcWhy's, with no JavaScript.
//
// The bar runs 0 to 100. Solid: what's left of the start, then each gain in
// green, ending at the score. Faded red after it: what a reading took off. The
// rows under it repeat the numbers, with a small square in each segment's
// colour as its key.

import type { ReactNode } from 'react';
import { LOCATION_SCORE_START, METRIC_LABELS, formatMetric, type ScorePart } from '@/lib/scoring/location';
import { StaleDate } from './ui';

const GAIN = 'bg-go';
const LOSS = 'bg-danger opacity-55';
// The start is neutral, not a status. Primary at a quarter strength reads as a
// mid grey on the track, where raised (one tone step up) barely showed.
const START = 'bg-primary opacity-25';

const signed = (n: number) => (n > 0 ? `+${n}` : n < 0 ? `−${-n}` : '0');
const pointsTone = (n: number) => (n > 0 ? 'text-go' : n < 0 ? 'text-danger' : 'text-tertiary');

function ScoreRow({
  swatch,
  label,
  hint,
  value,
  points,
  tone = 'text-primary',
}: {
  swatch?: string;
  label: string;
  hint?: string | null;
  value?: ReactNode;
  points: string;
  tone?: string;
}) {
  return (
    <div className="grid grid-cols-[1fr_auto_2.75rem] items-baseline gap-x-3 py-1">
      <dt className="min-w-0 text-[13px] text-secondary">
        <span className={`mr-2 inline-block size-2.5 rounded-[3px] ${swatch ?? ''}`} aria-hidden />
        {label}
        {hint && <span className="block pl-[18px] text-xs text-tertiary">{hint}</span>}
      </dt>
      <dd className="whitespace-nowrap text-right text-sm text-primary">{value}</dd>
      <dd className={`text-right text-sm font-medium tabular-nums ${tone}`}>{points}</dd>
    </div>
  );
}

export function LocationScoreBuild({ parts, score, latestDate }: { parts: ScorePart[]; score: number; latestDate: string | null }) {
  const gains = parts.filter((p) => p.points > 0);
  const losses = parts.filter((p) => p.points < 0);
  const lost = losses.reduce((s, p) => s - p.points, 0);

  // Segments in score points, left to right.
  const segments: Array<{ key: string; width: number; cls: string }> = [
    { key: 'start', width: LOCATION_SCORE_START - lost, cls: START },
    ...gains.map((p) => ({ key: p.metric, width: p.points, cls: GAIN })),
    ...losses.map((p) => ({ key: p.metric, width: -p.points, cls: LOSS })),
  ];
  let left = 0;
  const placed = segments.map((s) => {
    const at = left;
    left += s.width;
    return { ...s, left: at };
  });

  return (
    <div>
      <div className="relative h-3 rounded-full bg-tile" aria-hidden>
        {placed.map((s) => (
          <div
            key={s.key}
            className={`absolute top-0 h-3 rounded-[4px] ${s.cls}`}
            style={{ left: `calc(${s.left}% + 1px)`, width: `calc(${s.width}% - 2px)` }}
          />
        ))}
      </div>
      <div className="mt-1 flex justify-between text-[11px] text-tertiary" aria-hidden>
        <span>0</span>
        <span>50</span>
        <span>100</span>
      </div>

      <dl className="mt-2">
        <ScoreRow swatch={START} label="Start" points={String(LOCATION_SCORE_START)} tone="text-secondary" />
        {parts.map((p) => (
          <ScoreRow
            key={p.metric}
            swatch={p.points > 0 ? GAIN : p.points < 0 ? LOSS : undefined}
            label={METRIC_LABELS[p.metric]}
            hint={p.reading ? (p.nextStep ? `${p.nextStep[0].toUpperCase()}${p.nextStep.slice(1)}` : null) : 'No reading, so no points'}
            value={
              p.reading ? (
                <>
                  {formatMetric(p.metric, p.reading.value)}
                  <StaleDate date={p.reading.date} latest={latestDate} />
                </>
              ) : (
                <span className="text-tertiary">No data</span>
              )
            }
            points={signed(p.points)}
            tone={pointsTone(p.points)}
          />
        ))}
        <ScoreRow label="Score" points={String(score)} />
      </dl>
    </div>
  );
}
