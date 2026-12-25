'use client';

// Any two locations side by side: their scores, each reading with the better one
// picked out, and their asking prices on one graph.

import { useState } from 'react';
import { MEASURES, betterOf, valueOf, type Measure, type Place } from '@/lib/location-rank';
import { joinNames } from '@/lib/format';
import { locationTone, paint, vars, type Tone } from '@/lib/theme';
import { RangedPlot } from './charts/Plot';
import { Chevron } from './icons';
import { Meter, StaleDate } from './ui';

const ROWS: Array<Exclude<Measure, 'score'>> = ['growth', 'yield', 'vacancy', 'days', 'price'];

/** One colour each for the pair. They name a line, so they aren't status colours. */
const PAIR: [Tone, Tone] = ['primary', 'avg'];

function verdict(a: Place, b: Place): string {
  if (a === b) return 'Pick two different places to compare them.';
  const wins = (side: 'a' | 'b') => ROWS.filter((m) => betterOf(m, valueOf(a, m), valueOf(b, m)) === side).map((m) => MEASURES[m].name.toLowerCase());
  if (a.score === b.score) {
    const parts = ([[a, wins('a')], [b, wins('b')]] as const).filter(([, w]) => w.length).map(([p, w]) => `${p.name} is better on ${joinNames([...w])}`);
    return `Both score ${a.score}. ${parts.length ? `${parts.join(', while ')}.` : ''}`;
  }
  const [up, down, side] = a.score > b.score ? ([a, b, 'a'] as const) : ([b, a, 'b'] as const);
  const on = wins(side);
  return `${up.name} looks stronger today, ${up.score} against ${down.score}${on.length ? `. It’s better on ${joinNames(on)}` : ''}.`;
}

export function HeadToHead({ places, first }: { places: Place[]; first?: string }) {
  const [left, setLeft] = useState(first ?? places[0].slug);
  const [right, setRight] = useState(() => places.find((p) => p.slug !== left)?.slug ?? left);
  const a = places.find((p) => p.slug === left)!;
  const b = places.find((p) => p.slug === right)!;
  const sides = [
    [a, left, setLeft, 'First place'],
    [b, right, setRight, 'Second place'],
  ] as const;
  const start = Math.min(...[a, b].filter((p) => p.points.length).map((p) => p.points[0][0]));
  const last = Math.max(...[a, b].filter((p) => p.points.length).map((p) => p.points[p.points.length - 1][0]));

  return (
    <>
      <div className="versus">
        {sides.map(([place, value, set, label], i) => (
          <div key={label}>
            <label className="picker">
              <span className="sr-only">{label}</span>
              <i className="key-line" style={vars({ c: paint(PAIR[i]) })} aria-hidden />
              <select value={value} onChange={(e) => set(e.target.value)}>
                {places.map((p) => (
                  <option key={p.slug} value={p.slug}>
                    {p.name}
                  </option>
                ))}
              </select>
              <Chevron />
            </label>
            <div className="big">{place.score}</div>
            <Meter score={place.score} tone={locationTone(place.score)}>
              <span className="sr-only">out of 100</span>
            </Meter>
          </div>
        ))}
      </div>

      <p aria-live="polite">{verdict(a, b)}</p>

      <table className="duel">
        <thead className="sr-only">
          <tr>
            <th scope="col">{a.name}</th>
            <th scope="col">Reading</th>
            <th scope="col">{b.name}</th>
          </tr>
        </thead>
        <tbody>
          {ROWS.map((m) => {
            const [va, vb] = [a.readings[m], b.readings[m]];
            const better = a === b ? null : betterOf(m, va?.value, vb?.value);
            const cell = (place: Place, side: 'a' | 'b') => {
              const reading = place.readings[m];
              return (
                <td data-better={better === side ? '' : undefined}>
                  {reading ? MEASURES[m].show(reading.value) : 'No data'}
                  {better === side && <span className="sr-only">, better</span>}
                  <small>
                    <StaleDate date={reading?.date} latest={place.latest} />
                  </small>
                </td>
              );
            };
            return (
              <tr key={m}>
                {cell(a, 'a')}
                <th scope="row">{MEASURES[m].name}</th>
                {cell(b, 'b')}
              </tr>
            );
          })}
        </tbody>
      </table>

      {Number.isFinite(last) && (
        <>
          <h3>Asking price, 3-bed houses</h3>
          <RangedPlot
            label={`Asking prices in ${a === b ? a.name : `${a.name} and ${b.name}`}`}
            lines={(a === b ? [a] : [a, b]).filter((p) => p.points.length > 1).map((p, i) => ({ points: p.points, tone: PAIR[i], name: p.name }))}
            value="price"
            date="month"
            fill="none"
            height={250}
            phoneHeight={210}
            views={[{ name: '5 years', from: last - 1827 }, { name: `Since ${new Date(start * 86_400_000).getUTCFullYear()}` }]}
            start={1}
          />
        </>
      )}
    </>
  );
}
