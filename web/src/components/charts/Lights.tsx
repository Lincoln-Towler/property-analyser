// The Cycle page's lights: one for each sign of a cycle's end. Full and red while the
// sign is showing, half and amber when it's partly showing, and off when it isn't, so
// the shape says as much as the colour. One that couldn't be read has a dash. Drawn on
// the server, with no script.

import { vars } from '@/lib/theme';
import { STATES, countStates, type SignView, type Step } from '@/lib/sign-view';
import type { SignState } from '@/lib/sign-rules';

export interface StepSigns {
  step: Step;
  views: readonly SignView[];
}

/** One sign's light, always beside its word or a sentence. */
export const Lamp = ({ state }: { state: SignState | null }) => <i className="lamp" data-state={state ?? 'unread'} aria-hidden />;

/** A step's number. The same mark on the wave, the lights, the cards and last time's
 *  timeline, so it's easy to follow one step from picture to picture. */
export const StepNumber = ({ n }: { n: number }) => (
  <i className="step-no" aria-hidden>
    {n}
  </i>
);

const ORDER = ['showing', 'partly', 'not'] as const;

/** What the lights mean, and how many of each there are. */
export function LightKey({ views }: { views: readonly SignView[] }) {
  const counts = countStates(views);
  return (
    <span className="light-key">
      {counts.read > 0 &&
        ORDER.map((state) => (
          <span key={state}>
            <Lamp state={state} />
            <span>
              {counts[state]} {state === 'not' ? 'not' : STATES[state].word.split(' ')[0].toLowerCase()}
              {state === 'not' && <span className="wide-only"> showing</span>}
            </span>
          </span>
        ))}
      {counts.unread > 0 && (
        <span>
          <Lamp state={null} />
          <span>{counts.unread} not read</span>
        </span>
      )}
    </span>
  );
}

/** The lights in words, for a screen reader: "Building slows: 1 of 3 showing, 2 partly." */
export function lightsSay(steps: readonly StepSigns[]): string {
  return steps
    .map(({ step, views }) => {
      const { showing, partly, read, unread } = countStates(views);
      if (!read) return `${step.name}: not read today.`;
      return `${step.name}: ${showing} of ${read} showing${partly ? `, ${partly} partly` : ''}${unread ? `, ${unread} not read` : ''}.`;
    })
    .join(' ');
}

/** Every light in one bar, a group for each step, in the same order as the rows below. */
export function Lights({ steps }: { steps: readonly StepSigns[] }) {
  const all = steps.flatMap((s) => s.views);
  return (
    <span className="lights" aria-hidden>
      {steps.map(({ step, views }) => (
        <span key={step.key} className="light-group" style={vars({ of: views.length })}>
          <span className="light-row">
            {views.map((v) => (
              <i key={v.key} data-state={v.state ?? 'unread'} style={vars({ n: all.indexOf(v) })} />
            ))}
          </span>
          <span className="light-name">
            <StepNumber n={step.n} />
            {step.short}
          </span>
        </span>
      ))}
    </span>
  );
}
