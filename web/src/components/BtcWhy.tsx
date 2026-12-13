// The two graphics in the "Why" card on /btc. Server components: plain HTML
// bars positioned in percent, no JavaScript.
//
// - BandPosition: where the price sits in the band that set the score, inside
//   the wider range the band holds in (the 2.5% buffer either side).
// - ScoreBuild: the band score, what the flags took off or added, and the score.

import type { ReactNode } from 'react';
import {
  BTC_BAND_BUFFER,
  bandBarLayout,
  bandHoldText,
  edgeShift,
  modifierTone,
  scoreBarLayout,
  signalBarClass,
  signalName,
  signalTextClass,
  signed,
  type BandMoves,
} from '@/lib/btc-view';
import { fmtUsd } from '@/lib/format';
import { InfoTip } from './InfoTip';
import { Row } from './ui';

const bufferPct = Math.round(BTC_BAND_BUFFER * 1000) / 10;

/** How far a level is from the price, in percent with one decimal: −3.6, +7.1. */
const pctFrom = (price: number, level: number) => Math.round(((level - price) / price) * 1000) / 10;
const signedPct = (p: number) => `${signed(p)}%`;

/** A row label after a 10px square in a bar's colour, so the rows double as the
 *  bar's key. Without a colour the square is empty and only keeps labels lined up.
 *  Inline, so the row still lines up on the text's baseline. */
function SwatchLabel({ swatch, children }: { swatch?: string; children: ReactNode }) {
  return (
    <>
      <span className={`mr-2 inline-block size-2.5 rounded-[3px] ${swatch ?? ''}`} aria-hidden />
      {children}
    </>
  );
}

export function BandPosition({
  moves,
  price,
  signal,
  support,
  resistance,
}: {
  moves: BandMoves;
  price: number;
  /** The reading's signal, which colours the band. */
  signal: string;
  /** The nearest levels either side of the price, from the reading. */
  support: number | null;
  resistance: number | null;
}) {
  const bar = bandBarLayout(moves, price);
  const holdText = bandHoldText(moves);
  // A band end is called support or resistance only when it is one: with the
  // buffer, the price can sit just outside its band.
  const role = (level: number) => (level === support ? 'Support' : level === resistance ? 'Resistance' : null);
  const ends = [moves.floor, moves.ceiling];
  const offBar = [
    support !== null && !ends.includes(support) ? `support ${fmtUsd(support)}, ${signedPct(pctFrom(price, support))}` : null,
    resistance !== null && !ends.includes(resistance) ? `resistance ${fmtUsd(resistance)}, ${signedPct(pctFrom(price, resistance))}` : null,
  ].filter((s): s is string => s !== null);

  const end = (level: number, fallback: string, alignRight = false) => (
    <span className={alignRight ? 'text-right' : ''}>
      {fmtUsd(level)}
      <span className="block text-[11px] text-tertiary">
        {role(level) ?? fallback}, {signedPct(pctFrom(price, level))}
      </span>
    </span>
  );

  return (
    <div>
      <div className="flex items-baseline justify-between gap-3 text-[13px]">
        <span className="text-secondary">Price in its band</span>
        {holdText && (
          <InfoTip label={`Holds ${holdText}`} className="text-right">
            The band changes only once the price is {bufferPct}% past a level, so a small move across one can&apos;t flip the signal back
            and forth.
            {moves.downBelow !== null && <> Below {fmtUsd(moves.downBelow)} it drops a band.</>}
            {moves.upAt !== null && <> From {fmtUsd(moves.upAt)} it moves up one.</>} Support and resistance are the nearest levels either
            side of the price.
          </InfoTip>
        )}
      </div>

      {bar && moves.floor !== null ? (
        <>
          <p className="sr-only">
            The score comes from the band from {fmtUsd(moves.floor)}
            {moves.ceiling !== null ? ` to ${fmtUsd(moves.ceiling)}` : ' up'}, and the price is {fmtUsd(price)}.
          </p>
          <div className="relative mb-2.5 mt-10 h-3" aria-hidden>
            {/* The range the band holds in, then the band itself, then the price */}
            <div
              className="absolute top-[3px] h-1.5 rounded-full bg-raised"
              style={{ left: `${bar.hold[0]}%`, width: `${bar.hold[1] - bar.hold[0]}%` }}
            />
            <div
              className={`absolute top-0 h-3 rounded-full ${signalBarClass(signal)}`}
              style={{ left: `${bar.band[0]}%`, width: `${bar.band[1] - bar.band[0]}%` }}
            />
            <div className="absolute -top-[7px] h-[26px] w-1 -translate-x-1/2 rounded-sm bg-primary" style={{ left: `${bar.price}%` }}>
              <span
                className="absolute bottom-[31px] left-1/2 whitespace-nowrap text-[13px] font-semibold"
                style={{ transform: `translateX(${edgeShift(bar.price)}%)` }}
              >
                {fmtUsd(price)}
              </span>
            </div>
          </div>
          <div className="flex justify-between gap-3 text-[13px] leading-snug">
            {end(moves.floor, 'Band floor')}
            {moves.ceiling !== null && end(moves.ceiling, 'Band top', true)}
          </div>
          {offBar.length > 0 && <p className="mt-2 text-xs text-tertiary">Nearest {offBar.join('; ')}.</p>}
        </>
      ) : (
        <p className="mt-3 text-sm text-secondary">
          The price is below every level, so the lowest band&apos;s score applies.
          {moves.ceiling !== null && (
            <span className="text-tertiary">
              {' '}
              The lowest level is {fmtUsd(moves.ceiling)}, {signedPct(pctFrom(price, moves.ceiling))}.
            </span>
          )}
        </p>
      )}
    </div>
  );
}

export function ScoreBuild({
  base,
  modifier,
  modifierNote,
  score,
  signal,
}: {
  /** The band score and the flags as the reading used them (null on old readings). */
  base: number | null;
  modifier: number | null;
  /** Said after the flags, e.g. when the cap cut them. */
  modifierNote?: string;
  score: number;
  signal: string;
}) {
  const bar = base === null ? null : scoreBarLayout(base, score);
  const flagsDown = modifier !== null ? modifier < 0 : Boolean(bar?.flagsDown);
  const flagsClass = flagsDown ? 'bg-danger opacity-55' : 'bg-go opacity-55';
  const label = (pos: number, text: string, className: string) => (
    <span
      className={`absolute bottom-[17px] text-xs ${className}`}
      style={{ left: `${pos}%`, transform: `translateX(${edgeShift(pos)}%)` }}
    >
      {text}
    </span>
  );

  return (
    <div>
      <p className="text-[13px] text-secondary">How the score is made</p>
      {bar && base !== null && (
        <>
          <div className="relative mb-1 mt-7 h-3" aria-hidden>
            <div className="absolute inset-x-0 top-[3px] h-1.5 rounded-full bg-raised" />
            <div className={`absolute left-0 top-0 h-3 rounded-full ${signalBarClass(signal)}`} style={{ width: `${bar.flags?.[0] ?? bar.score}%` }} />
            {bar.flags && (
              // What the flags did: faded, from the lower of the two to the higher
              <div
                className={`absolute top-0 h-3 rounded-full ${flagsClass}`}
                style={{ left: `calc(${bar.flags[0]}% + 2px)`, width: `calc(${bar.flags[1] - bar.flags[0]}% - 2px)` }}
              />
            )}
            {label(bar.score, score.toFixed(1), 'font-semibold')}
            {/* The band score's own label, unless it would crowd the score's */}
            {Math.abs(base - score) >= 0.8 && label(bar.base, base.toFixed(1), 'font-medium text-tertiary')}
          </div>
          <div className="flex justify-between text-[11px] text-tertiary" aria-hidden>
            <span>1</span>
            <span>10</span>
          </div>
        </>
      )}
      <dl className="mt-1.5">
        {base !== null && (
          <Row label={<SwatchLabel>Band score</SwatchLabel>}>{base.toFixed(1)}</Row>
        )}
        {modifier !== null && (
          <Row label={<SwatchLabel swatch={modifier === 0 ? undefined : flagsClass}>Flags</SwatchLabel>}>
            <span className={modifierTone(modifier)}>{signed(modifier)}</span>
            {modifierNote && <span className="text-tertiary"> {modifierNote}</span>}
          </Row>
        )}
        <Row label={<SwatchLabel swatch={signalBarClass(signal)}>Score</SwatchLabel>}>
          {score.toFixed(1)}
          <span className={`ml-1.5 text-[13px] font-medium ${signalTextClass(signal)}`}>{signalName(signal)}</span>
        </Row>
      </dl>
    </div>
  );
}
