'use client';

// The nine EMPIRICAL tests as nine letters: green passed, red failed, dark still
// waiting for data. Tap one to read what our figures say.

import { useState } from 'react';
import type { Check, CheckStatus } from '@/lib/location-checklist';

const WORD: Record<CheckStatus, string> = { pass: 'Passes', fail: 'Doesn’t pass', waiting: 'Waiting for data' };

export function Letters({ checks }: { checks: Check[] }) {
  const [on, setOn] = useState(0);
  const check = checks[on];
  return (
    <div>
      <div className="letters" role="group" aria-label="The nine tests">
        {checks.map((c, i) => (
          <button
            key={c.name}
            type="button"
            data-status={c.status}
            aria-pressed={i === on}
            aria-label={`${c.name}: ${WORD[c.status].toLowerCase()}`}
            onClick={() => setOn(i)}
          >
            {c.letter}
          </button>
        ))}
      </div>
      <p className="mt-4 min-h-[68px] text-[15px] text-secondary" aria-live="polite">
        <b className="font-semibold text-primary">{check.name}.</b> {WORD[check.status]}. {check.finding}.
        <span className="note mt-1 block">
          The test: {check.rule}. Source: {check.source}.
        </span>
      </p>
    </div>
  );
}
