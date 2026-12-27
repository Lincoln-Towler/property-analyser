// The Bitcoin price levels, highest first, each with what the signal would say
// there at today's flags. The price sits among them where it belongs.

import type { ReactNode } from 'react';
import type { BtcKeyLevel } from '@/lib/btc';
import { btcSignalForScore, buildLadder, effectiveScore, signalName, signalTone, tidyLabel } from '@/lib/btc-view';
import { fmtSigned, fmtUsd } from '@/lib/format';
import { paint, vars } from '@/lib/theme';

interface LevelLadderProps {
  levels: BtcKeyLevel[];
  price: number;
  /** The signal's own score today, for the price's row. */
  score: number;
  /** The active flags' sum, before the cap. */
  modifier: number;
  /** Given, the realized price takes its place among the levels. */
  realized?: number | null;
  /** Add how far each level is from the price, and let its notes open. */
  detailed?: boolean;
}

export function LevelLadder({ levels, price, score, modifier, realized = null, detailed = false }: LevelLadderProps) {
  const far = (pct: number) => `${fmtSigned(pct, Math.abs(pct) < 10 ? 1 : 0)}%`;
  return (
    <ol className="ladder">
      {buildLadder(levels, price, realized).map((row) => {
        if (row.kind === 'price') {
          return (
            <li key="price" className="now">
              <i aria-hidden />
              <b>{fmtUsd(row.value)}</b>
              <span>Price at the last reading</span>
              <span className="far">{score.toFixed(1)}</span>
            </li>
          );
        }
        if (row.kind === 'realized') {
          return (
            <li key="realized" style={vars({ c: paint('realized') })}>
              <i className="marker" aria-hidden />
              <b>{fmtUsd(row.value)}</b>
              <span>Realized price today</span>
              <span className="far">
                <small>{far(row.distancePct)}</small>
              </span>
            </li>
          );
        }
        const { level } = row;
        const at = effectiveScore(level.base_score, modifier);
        const signal = btcSignalForScore(at);
        const line: ReactNode = (
          <>
            <i aria-hidden />
            <b>{fmtUsd(level.level_usd)}</b>
            <span>{tidyLabel(level.label)}</span>
            <span className="far">
              {at.toFixed(1)}
              {detailed && <small>{far(row.distancePct)}</small>}
            </span>
          </>
        );
        const colour = vars({ c: paint(signalTone(signal)) });
        if (!detailed) {
          return (
            <li key={level.id} style={colour}>
              {line}
            </li>
          );
        }
        return (
          <li key={level.id} className="opens" style={colour}>
            <details>
              <summary>{line}</summary>
              <p>
                {signalName(signal)}: the band scores {level.base_score.toFixed(1)} and today’s flags make it {at.toFixed(1)}. {level.notes}
              </p>
            </details>
          </li>
        );
      })}
    </ol>
  );
}
