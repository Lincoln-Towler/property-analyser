// One late-cycle sign in full: its long history with the past land-cycle peaks
// shaded, what it means, what it did last time, and where it comes from. Opened
// from its tile or its row on the Cycle page.

import { Fragment } from 'react';
import { dayOf, isoOfDay } from '@/lib/chart';
import { ABS_SAVED_ON, CYCLE_FROM, PAST_PEAKS } from '@/lib/cycle-signs';
import { fmtDate } from '@/lib/format';
import { showDate, showValue } from '@/lib/formats';
import { SAHM_LINE, isCurve, type Linked, type SignView } from '@/lib/sign-view';
import { crossingBands, paint, paintFill, vars } from '@/lib/theme';
import { Columns } from './charts/Columns';
import { SahmDial } from './charts/Dial';
import { Plot, RangedPlot, type PlotProps } from './charts/Plot';
import { Panel } from './Panels';
import { Facts, Figures, Source, Status } from './ui';

const SINCE = dayOf(CYCLE_FROM);
const SHADED = PAST_PEAKS.map((p) => ({ from: dayOf(p.from), to: dayOf(p.to), label: p.label, short: p.label.slice(0, 4) }));

function Links({ text }: { text: Linked }) {
  return text.map((part, i) => <Fragment key={i}>{typeof part === 'string' ? part : <Source href={part[1]}>{part[0]}</Source>}</Fragment>);
}

function History({ sign: s }: { sign: SignView }) {
  const lines = [{ points: s.points, tone: s.tone, name: s.beside?.own, since: s.high?.[0], bands: s.crossed && crossingBands(s.crossed), width: 2.75 }];
  const year = (points: SignView['points']) => isoOfDay(points[0][0]).slice(0, 4);
  const first = s.beside && s.beside.points[0][0] < s.points[0][0] ? year(s.beside.points) : year(s.points);
  const plot: PlotProps = {
    label: `${s.name} since ${first}, latest ${s.reading}, ${s.when}`,
    lines: s.beside ? [...lines, { points: s.beside.points, tone: 'avg', name: s.beside.name, width: 2 }] : lines,
    value: s.value,
    tick: s.tick,
    date: s.date,
    log: s.log,
    base: s.crossed ? 0 : undefined,
    crossed: s.crossed,
    rules: s.key === 'sahm' ? [{ at: SAHM_LINE, label: String(SAHM_LINE), onAxis: true }] : [],
    height: 290,
  };
  const marks = s.high ? [{ at: s.high[0], label: showValue(s.value, s.high[1]) }] : [];
  // XHB only began in 2006, so its whole history and this cycle are one view.
  return Number(first) > 2003 ? (
    <Plot {...plot} marks={marks} />
  ) : (
    <RangedPlot
      {...plot}
      views={[
        { name: `Since ${first}`, shade: SHADED, note: 'The shaded years are past land-cycle peaks.' },
        { name: 'Since 2009', from: SINCE, marks },
      ]}
    />
  );
}

export function SignPanel({ sign: s }: { sign: SignView }) {
  if (!s.points.length) return null;
  const years = s.points.slice(-6).reverse();
  const notes = [
    s.log && 'Prices are drawn so that equal steps are equal percentages.',
    isCurve(s) && 'Red shows when it was inverted.',
    s.key === 'sahm' && `Red shows when it was past the recession line, ${SAHM_LINE}.`,
  ].filter(Boolean);
  return (
    <Panel id={s.key} title={s.name}>
      {s.key === 'sahm' && (
        <div className="mx-auto mb-5 max-w-[330px]">
          <SahmDial value={s.points[s.points.length - 1][1]} line={SAHM_LINE} />
        </div>
      )}
      <div className="big">{s.reading}</div>
      <p className="unit mt-1">
        {s.unit}, {s.when}
      </p>
      <p className="mt-1!">
        <Status tone={s.tone}>
          {s.stands} {s.standsMore}
        </Status>
      </p>
      <History sign={s} />
      {s.beside && (
        <ul className="legend mt-3">
          <li>
            <i className="key-line" style={vars({ c: paint(s.tone) })} aria-hidden /> {s.beside.own}
          </li>
          <li>
            <i className="key-line" style={vars({ c: paint('avg') })} aria-hidden /> {s.beside.name}
          </li>
        </ul>
      )}
      {notes.length > 0 && <p className="note">{notes.join(' ')}</p>}
      <Facts
        items={s.facts.map(([label, value, note]) => [
          label,
          <>
            {value}
            {note && <small>{note}</small>}
          </>,
        ])}
      />
      {s.changes.length > 0 && (
        <>
          <h3>Change on a year earlier</h3>
          <div className="mt-4">
            <Columns
              label={`${s.name}: change on a year earlier, in percent`}
              rows={s.changes.map(([day, value]) => ({
                day,
                values: [value],
                color: value < 0 ? paintFill('danger') : undefined,
                under: Number(isoOfDay(day).slice(0, 4)) % 5 === 0 ? isoOfDay(day).slice(0, 4) : undefined,
              }))}
              keys={[{ name: 'change', color: paintFill('steel') }]}
              value="percent1"
              tick="percent"
              date="june"
              height={180}
              phoneHeight={170}
            />
          </div>
        </>
      )}
      <h3>What it means</h3>
      <p>{s.about}</p>
      <h3>What happened last time</h3>
      <p>{s.last}</p>
      <Figures head={['When', 'Reading']} rows={years.map(([day, value]) => [showDate(s.date, isoOfDay(day)), showValue(s.value, value)])} />
      <p className="note">
        Source: <Links text={s.source} /> {s.remark}{' '}
        {s.saved && `The ABS website couldn’t be read today, so these are its figures as saved on ${fmtDate(ABS_SAVED_ON)}.`}
      </p>
    </Panel>
  );
}
