'use client';

// The score's history as something to scrub. The crosshair stops on the days it
// changed, and the words above and below the graph say by how much and why. They
// come from the server ready-made, so none of the scoring code has to load here.

import { useState, type ReactNode } from 'react';
import { Plot, type PlotProps } from './charts/Plot';
import { usePanelState } from './Panels';

export interface MoveStop {
  /** The day on the graph. */
  at: number;
  /** All of it in one sentence, for a screen reader. */
  says: string;
  head: ReactNode;
  causes: ReactNode;
}

/** Opens on the last stop. A tap, a drag or an arrow key picks another. A mouse
 *  passing over shows each one, then goes back to the one that was picked, and so
 *  does a thumb that lands on the graph to scroll. */
export function ScoreMoves({ stops, hint, ...plot }: Omit<PlotProps, 'stops' | 'stop' | 'onStop'> & { stops: readonly MoveStop[]; hint: ReactNode }) {
  const [picked, setPicked] = usePanelState('score-stop', stops.length - 1);
  const [looking, setLooking] = useState<number | null>(null);
  const on = looking ?? picked;
  return (
    <>
      <div className="move-head">{stops[on].head}</div>
      <Plot
        {...plot}
        stops={stops}
        stop={on}
        onStop={(i, how) => {
          setLooking(how === 'look' ? i : null);
          if (how === 'pick' && i !== null) setPicked(i);
        }}
      />
      <p className="note">{hint}</p>
      {/* Every stop's causes share one place, as tall as the longest, so the panel
          doesn't jump about under a finger. */}
      <div className="layers">
        {stops.map((s, i) => (
          <div key={i} data-on={i === on ? '' : undefined}>
            {s.causes}
          </div>
        ))}
      </div>
    </>
  );
}
