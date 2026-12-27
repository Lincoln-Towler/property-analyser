// What the signs of a cycle's end did before, for the Cycle page: how often this many
// have shown at once, and the order they came in around the 2008 peak. Each is a card
// with a small picture, and a panel with the whole story.

import { Fragment, type ReactNode } from 'react';
import { dayOf, type Point } from '@/lib/chart';
import { LAST_CYCLE_TOPS } from '@/lib/cycle-signs';
import { countWord, fmtMonth } from '@/lib/format';
import { share, timesAsHigh, type Stretch, type Tally } from '@/lib/sign-rules';
import { PEAK_YEARS, beforeSays, lastTimeOf, stepSpan, stretchYears, wholeSpan, type SignView } from '@/lib/sign-view';
import { crossingBands, vars, type Crossing } from '@/lib/theme';
import { StepNumber, type StepSigns } from './charts/Lights';
import { Plot } from './charts/Plot';
import { Spark } from './charts/Spark';
import { Staircase, Years, dayTrack, yearTrack } from './charts/Years';
import { Panel } from './Panels';
import { Links } from './SignPanel';
import { CardHead, Fold, Pairs, PanelLink } from './ui';

/* ---------- has it been this high before? ---------- */

/** The share showing each month, in percent, and what it is now: the line turns red
 *  wherever it was at least that high. */
function shares(all: readonly Tally[]): { points: Point[]; now: Crossing } {
  const points = all.map((t) => [dayOf(t.date), share(t) * 100] as const);
  return { points, now: { at: points[points.length - 1][1], side: 'above' } };
}

export function BeforeCard({ all, n }: { all: readonly Tally[]; n: number }) {
  if (all.length < 2) return null;
  const { points, now } = shares(all);
  const track = dayTrack(points[0][0], points[points.length - 1][0]);
  return (
    <PanelLink to="before" className="card before" style={vars({ n })}>
      <CardHead opens>Has it been this high before?</CardHead>
      <span className="say">{beforeSays(all)}</span>
      <span className="on-years">
        <Years track={track} every={10} />
        <Spark points={points} crossed={now} include={[0]} width={2} height={74} />
      </span>
    </PanelLink>
  );
}

const PLACES: Record<Stretch['at'], string> = {
  end: 'The end of a cycle',
  middle: 'The middle of a cycle',
  neither: 'Neither the middle nor the end',
};

export function BeforePanel({ all }: { all: readonly Tally[] }) {
  if (all.length < 2) return null;
  const { points, now } = shares(all);
  const latest = all[all.length - 1];
  const times = timesAsHigh(all);
  return (
    <Panel id="before" title="Has it been this high before?">
      <p>{beforeSays(all)}</p>
      <Plot
        label={`The share of the signs showing each month since ${all[0].date.slice(0, 4)}, in percent`}
        lines={[{ points, tone: 'steel', bands: crossingBands(now), width: 2.25 }]}
        crossed={now}
        value="percent0"
        date="month"
        include={[0, 100]}
        rules={[{ at: now.at, label: `Now, ${latest.showing} of ${latest.of}`, tone: 'primary' }]}
        shade={PEAK_YEARS}
        height={290}
      />
      <p className="note">
        The share of the signs showing each month, in red where it’s at least as high as now. The shaded years are past land-cycle peaks.
      </p>
      {times.length > 0 && (
        <Pairs
          items={times.map((t) => [
            <Fragment key={t.from}>
              {stretchYears(t)}
              <small>{PLACES[t.at]}</small>
            </Fragment>,
            <Fragment key={t.to}>
              {t.top.showing} of {t.top.of}
              <small>at most, in {fmtMonth(t.top.date)}</small>
            </Fragment>,
          ])}
        />
      )}
      <h3>How it’s counted</h3>
      <p>
        Every month is judged by today’s rules, on the figures up to that month. Fewer signs reach back to {all[0].date.slice(0, 4)}, so the graph
        shows a share: {countWord(all[0].of)} could be judged then, and {latest.of} can now. The figures are today’s versions, which have been revised since
        they first came out.
      </p>
      <p>Anderson dates the slowdowns in the middle of a cycle to 2001 and 2020.</p>
    </Panel>
  );
}

/* ---------- how it went last time ---------- */

/** The years round the last peak, which both pictures of it share. */
const AROUND = dayTrack(dayOf('2001-07-01'), dayOf('2010-12-31'));
const PEAK = { ...PEAK_YEARS[PEAK_YEARS.length - 1], label: 'Peak' };

export function LastTimeCard({ steps, n }: { steps: readonly StepSigns[]; n: number }) {
  return (
    <PanelLink to="last-time" className="card last-time" style={vars({ n })}>
      <CardHead opens>How it went last time</CardHead>
      <Staircase steps={steps.map(({ step, views }) => ({ step, ...stepSpan(views) }))} track={AROUND} every={2} shade={PEAK} />
    </PanelLink>
  );
}

function LastTimeRow({ sign: v, x }: { sign: SignView; x: (day: number) => number }) {
  const { from, to, says } = lastTimeOf(v);
  return (
    <div className="time-row">
      <span className="name">
        {v.name}
        <small>{v.lastTime.note}</small>
      </span>
      <span className="track">
        <b style={vars({ from: `${x(from)}%`, to: `${x(to)}%` })} />
      </span>
      <span className="figure">{says}</span>
    </div>
  );
}

export function LastTimePanel({ steps }: { steps: readonly StepSigns[] }) {
  const us = yearTrack(2005, 2009);
  return (
    <Panel id="last-time" title="How it went last time">
      <p>
        The same signs around the last peak, in {wholeSpan(PEAK_YEARS[PEAK_YEARS.length - 1].label)}. A dot is the month a sign turned, and a bar
        is how long one stayed past its line.
      </p>
      <div className="timeline">
        <div className="time-row years-row" aria-hidden>
          <span />
          <Years track={AROUND} every={2} shade={PEAK} />
        </div>
        {steps.map(({ step, views }) => (
          <Fragment key={step.key}>
            <h3 className="step-line">
              <StepNumber n={step.n} />
              {step.name}
            </h3>
            {views.map((v) => (
              <LastTimeRow key={v.key} sign={v} x={AROUND.x} />
            ))}
          </Fragment>
        ))}
      </div>
      <h3>Bear in mind</h3>
      <p>
        The order has held in past cycles, but the lead times vary too much to time a peak. Australian building led by about a year in the
        1980s and by four or five in the 2000s. Commodity tops alone don’t mark the end.
      </p>
      <p>Anderson’s and Patel’s paid newsletters aren’t used. This draws on their public work.</p>
      <Fold title="The tops of 2005–08 in the United States">
        <p>Builders’ shares topped three years before oil. Commodities came last, five to nine months after shares.</p>
        <div className="timeline">
          <div className="time-row years-row" aria-hidden>
            <span />
            <Years track={us} every={1} />
          </div>
          {LAST_CYCLE_TOPS.map((t) => (
            <div key={t.sign} className="time-row">
              <span className="name">
                {t.sign}
                <small>{t.source}</small>
              </span>
              <span className="track">
                <b style={vars({ from: `${us.x(dayOf(t.date))}%`, to: `${us.x(dayOf(t.date))}%` })} />
              </span>
              <span className="figure">{fmtMonth(t.date)}</span>
            </div>
          ))}
        </div>
      </Fold>
      <Fold title="Where each date comes from">
        <Pairs items={steps.flatMap(({ views }) => views.map((v): [string, ReactNode] => [v.name, v.lastTime.source ?? <Links text={v.source.slice(0, 1)} />]))} />
      </Fold>
    </Panel>
  );
}
