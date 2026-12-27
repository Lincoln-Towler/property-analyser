// The signs of a cycle's end as the Cycle page lists them: a card for each step, and
// in it a row for each sign, all in one form. A light, what the sign is doing in plain
// words, and its last ten years, coloured from the point where it turned.

import { isoOfDay, lineFrom, nearest } from '@/lib/chart';
import { STATES, countStates, type SignView } from '@/lib/sign-view';
import { vars } from '@/lib/theme';
import { Lamp, StepNumber, type StepSigns } from './charts/Lights';
import { Spark } from './charts/Spark';
import { Chevron } from './icons';
import { PanelLink } from './ui';

/** The timeline every row's line shares: its first and last day. */
export type Days = readonly [from: number, to: number];

function SignRow({ sign: v, days }: { sign: SignView; days: Days }) {
  const words = (
    <span className="name">
      {v.name}
      <small>{v.says}</small>
    </span>
  );
  if (!v.state) {
    return (
      <PanelLink to="health" className="row sign-row" label={`${v.name}: not read today. See which source is offline`}>
        <Lamp state={null} />
        {words}
        <span />
        <Chevron />
      </PanelLink>
    );
  }
  const line = lineFrom(v.points, days[0]);
  return (
    <PanelLink to={v.key} className="row sign-row" label={`${v.name}: ${STATES[v.state].word.toLowerCase()}. ${v.says}`}>
      <Lamp state={v.state} />
      {words}
      <Spark
        points={line}
        days={days}
        tone={v.tone}
        split={v.turned === null ? null : nearest(line, v.turned)}
        rule={v.crossed?.at}
        log={v.log}
        fill={v.state !== 'not'}
        height={42}
      />
      <Chevron />
    </PanelLink>
  );
}

export function StepCard({ step, views, days, n }: StepSigns & { days: Days; n: number }) {
  const { showing, read } = countStates(views);
  // The nearest new year to where the lines start
  const since = isoOfDay(days[0] + 183).slice(0, 4);
  return (
    <section className="card step" style={vars({ n, rows: views.length })}>
      <div className="step-hd">
        <StepNumber n={step.n} />
        <h3>
          {step.name}
          <small>Last time: {step.last}</small>
        </h3>
        {read > 0 && (
          <span className="figure">
            {showing} of {read}
            <span className="wide-only"> showing</span>
          </span>
        )}
      </div>
      <div className="rows">
        {views.map((v) => (
          <SignRow key={v.key} sign={v} days={days} />
        ))}
      </div>
      {read > 0 && (
        <div className="sign-row row-years" aria-hidden>
          <span>
            <span>{since}</span>
            <span>now</span>
          </span>
        </div>
      )}
    </section>
  );
}
