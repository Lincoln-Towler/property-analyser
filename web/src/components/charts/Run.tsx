// The whole score in one picture: from a neutral 50, down or up a step for each
// reading, then the swings and the land cycle, to where it lands today. Drawn on
// the server, with no script. Where there isn't room to name every reading they
// share one name, because the tiles underneath name each of them.

import { NEUTRAL, type ScoreBuild } from '@/lib/score-build';
import { INDICATORS_CONFIG } from '@/lib/scoring/config';
import { fmtSigned } from '@/lib/format';
import { paint, paintFill, vars, type Tone } from '@/lib/theme';

/** Short names for the steps that aren't readings. */
const SHORT: Record<string, string> = { rule: 'Rule', volatility: 'Swings', cycle: 'Cycle', limit: 'Limit' };

/** The widest run that can name every step on a desktop, and on a small one. */
const WIDE = 12;
const MEDIUM = 9;

/** The same run in words, for the link round it. */
export function runSays({ steps, total }: ScoreBuild): string {
  const each = steps.map((s) => `${s.label} ${fmtSigned(s.change)}`);
  return `How it adds up: from a neutral ${NEUTRAL}, ${each.join(', ')}, to ${total.toFixed(1)}`;
}

export function Run({ build: { steps, total }, tone }: { build: ScoreBuild; tone: Tone }) {
  const readings = steps.filter((s) => s.key in INDICATORS_CONFIG);
  const others = steps.slice(readings.length);
  const levels = [NEUTRAL, total, ...steps.flatMap((s) => [s.from, s.to])];
  const [low, high] = [Math.min(...levels), Math.max(...levels)];
  const share = (points: number) => `${(points / (high - low || 1)) * 100}%`;

  const columns = steps.length + 2;
  const fits = columns <= MEDIUM ? 'medium' : columns <= WIDE ? 'wide' : 'never';
  // Each label has room, and so does the one the readings share.
  const named = 'minmax(44px, 1fr)';
  const shared = `minmax(${Math.ceil(56 / readings.length)}px, 0.6fr)`;
  const tight = [named, ...readings.map(() => shared), ...others.map(() => named), named].join(' ');

  const level = (value: number, c: string) => (
    <span>
      <i className="level" style={vars({ at: share(value - low), c })} />
    </span>
  );
  const name = (key: string, value: string, label: string, className?: string) => (
    <span key={key} className={className}>
      <b>{value}</b>
      {label}
    </span>
  );

  return (
    <span className="run" data-fits={fits} aria-hidden style={vars({ tight, roomy: `repeat(${columns}, minmax(0, 1fr))` })}>
      <span className="run-lanes" style={vars({ start: share(NEUTRAL - low) })}>
        {level(NEUTRAL, paint('steel'))}
        {steps.map(({ key, from, to }) => (
          <span key={key}>
            <i style={vars({ at: share(Math.min(from, to) - low), size: share(Math.abs(to - from)), c: paintFill(to < from ? 'danger' : 'go') })} />
          </span>
        ))}
        {level(total, paint(tone))}
      </span>
      <span className="run-names">
        {name('start', String(NEUTRAL), 'Neutral')}
        {readings.length > 0 && (
          <span className="tight" style={{ gridColumn: `span ${readings.length}` }}>
            <b>{fmtSigned(readings[readings.length - 1].to - NEUTRAL)}</b>
            Readings
          </span>
        )}
        {readings.map((s) => name(s.key, fmtSigned(s.change), s.label, 'roomy'))}
        {others.map((s) => (
          <span key={s.key}>
            <b>{fmtSigned(s.change)}</b>
            <span className="tight">{SHORT[s.key] ?? s.label}</span>
            <span className="roomy">{s.label}</span>
          </span>
        ))}
        {name('end', total.toFixed(1), 'Score')}
      </span>
    </span>
  );
}
