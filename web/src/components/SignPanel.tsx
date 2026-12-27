// One sign of a cycle's end in full: whether it's showing and by which rule, its long
// history with the past land-cycle peaks shaded, what it means, what it did last time,
// and where it comes from. Opened from its row on the Cycle page.

import { Fragment } from 'react';
import { isoOfDay, nearest, type Point } from '@/lib/chart';
import { ABS_SAVED_ON } from '@/lib/cycle-signs';
import { fmtDate } from '@/lib/format';
import { showDate, showValue } from '@/lib/formats';
import { LINES, type Kind } from '@/lib/sign-rules';
import { PEAK_YEARS, RULE_WORDS, SAHM_LINE, STATES, isCurve, keepDates, type Linked, type SignView } from '@/lib/sign-view';
import { paint, paintFill, vars, type ToneBand } from '@/lib/theme';
import { Columns } from './charts/Columns';
import { SahmDial } from './charts/Dial';
import { Lamp } from './charts/Lights';
import { Plot, RangedPlot, type PlotProps } from './charts/Plot';
import { Panel } from './Panels';
import { Facts, Figures, Source } from './ui';

export function Links({ text }: { text: Linked }) {
  return text.map((part, i) => <Fragment key={i}>{typeof part === 'string' ? part : <Source href={part[1]}>{part[0]}</Source>}</Fragment>);
}

/** The light's own colours for a line that has a value to cross, so the graph turns
 *  amber and red exactly where the light does. */
const CURVE_BANDS: ToneBand[] = [
  { from: null, to: LINES.curve.showing, tone: 'danger' },
  { from: LINES.curve.showing, to: LINES.curve.partly, tone: 'caution' },
  { from: LINES.curve.partly, to: null, tone: 'steel' },
];
const SAHM_BANDS: ToneBand[] = [
  { from: null, to: LINES.jobs.partly, tone: 'steel' },
  { from: LINES.jobs.partly, to: LINES.jobs.showing, tone: 'caution' },
  { from: LINES.jobs.showing, to: null, tone: 'danger' },
];

const yearOf = (points: readonly Point[]) => isoOfDay(points[0][0]).slice(0, 4);
/** Ten years, in days: how far back the rows on the page look too. */
const TEN_YEARS = 3652;

/** The last ten years, as in the row that was tapped, or all of it with the past peaks shaded. */
function LongAndShort({ points, marks, ...plot }: Omit<PlotProps, 'shade'> & { points: readonly Point[] }) {
  const from = points[points.length - 1][0] - TEN_YEARS;
  if (points[0][0] > from - 366) return <Plot {...plot} marks={marks} />;
  return (
    <RangedPlot
      {...plot}
      views={[
        { name: '10 years', from, marks },
        { name: `Since ${yearOf(points)}`, shade: PEAK_YEARS, note: 'The shaded years are past land-cycle peaks.' },
      ]}
    />
  );
}

function History({ sign: s }: { sign: SignView }) {
  const lines: PlotProps['lines'] = [
    { points: s.points, tone: s.tone, name: s.beside?.own, since: isCurve(s) ? undefined : (s.turned ?? undefined), bands: isCurve(s) ? CURVE_BANDS : undefined, width: 2.75 },
  ];
  const longest = s.beside && s.beside.points[0][0] < s.points[0][0] ? s.beside.points : s.points;
  const turn = s.turned === null ? null : s.points[nearest(s.points, s.turned)];
  return (
    <LongAndShort
      points={longest}
      label={`${s.name} since ${yearOf(longest)}, latest ${s.reading}, ${s.when}`}
      lines={s.beside ? [...lines, { points: s.beside.points, tone: 'avg', name: s.beside.name, width: 2 }] : lines}
      value={s.value}
      tick={s.tick}
      date={s.date}
      log={s.log}
      base={s.crossed ? 0 : undefined}
      crossed={s.crossed}
      marks={turn ? [{ at: turn[0], label: showValue(s.value, turn[1]) }] : []}
      height={290}
    />
  );
}

/** A series that belongs with the sign, with a graph of its own. */
function Also({ sign: s }: { sign: SignView }) {
  if (!s.also) return null;
  const { title, text, points, value, tick } = s.also;
  const jobs = s.kind === 'jobs';
  return (
    <>
      <h3>{title}</h3>
      <p>{keepDates(text)}</p>
      {jobs && (
        <div className="mx-auto mt-5 max-w-[300px]">
          <SahmDial value={points[points.length - 1][1]} partly={LINES.jobs.partly} line={SAHM_LINE} />
        </div>
      )}
      <LongAndShort
        points={points}
        label={`${title}, since ${yearOf(points)}, latest ${showValue(value, points[points.length - 1][1])}`}
        lines={[{ points, tone: 'steel', bands: jobs ? SAHM_BANDS : undefined, width: 2.5 }]}
        value={value}
        tick={tick}
        date={s.date}
        rules={jobs ? [{ at: SAHM_LINE, label: String(SAHM_LINE), onAxis: true }] : []}
        fill={jobs ? 'none' : 'fade'}
        height={230}
        phoneHeight={210}
      />
    </>
  );
}

/** A rule in words, each half beside the light it turns on. */
function Rule({ kind }: { kind: Kind }) {
  return (
    <ul className="lamp-list">
      {(['showing', 'partly'] as const).map((state) => (
        <li key={state} className="lamp-line">
          <Lamp state={state} />
          <span>
            {STATES[state].word} when {RULE_WORDS[kind][state]}.
          </span>
        </li>
      ))}
    </ul>
  );
}

export function SignPanel({ sign: s }: { sign: SignView }) {
  if (!s.state) return null;
  const newest = s.points.slice(-6).reverse();
  return (
    <Panel id={s.key} title={s.name}>
      <div className="big">{s.reading}</div>
      <p className="unit mt-1">
        {s.unit}, {s.when}
      </p>
      <p className="lamp-line">
        <Lamp state={s.state} />
        <span>
          <b>{STATES[s.state].word}.</b> {s.says}.
        </span>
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
      {s.log && <p className="note">Prices are drawn so that equal steps are equal percentages.</p>}
      <Facts
        items={s.facts.map(([label, value, note]) => [
          label,
          <>
            {value}
            {note && <small>{note}</small>}
          </>,
        ])}
      />
      <h3>When its light comes on</h3>
      <Rule kind={s.kind} />
      <h3>What it means</h3>
      <p>{keepDates(s.about)}</p>
      <Also sign={s} />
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
      <h3>What happened last time</h3>
      <p>{keepDates(s.last)}</p>
      <Figures head={['When', 'Reading']} rows={newest.map(([day, value]) => [showDate(s.date, isoOfDay(day)), showValue(s.value, value)])} />
      <p className="note">
        Source: <Links text={s.source} /> {s.remark}{' '}
        {s.saved && `The ABS website couldn’t be read today, so these are its figures as saved on ${fmtDate(ABS_SAVED_ON)}.`}
      </p>
    </Panel>
  );
}

/** Every rule on one panel: "How the lights work". */
export function LightsPanel() {
  return (
    <Panel id="lights" title="How the lights work">
      <p>
        Each light checks one sign’s newest figure against a rule, and one that meets neither half stays off. The rules never change with the
        year, so any month can be judged the way today is.
      </p>
      <div className="rules">
        {(Object.keys(RULE_WORDS) as Kind[]).map((kind) => (
          <section key={kind}>
            <h3>{RULE_WORDS[kind].what}</h3>
            <Rule kind={kind} />
          </section>
        ))}
      </div>
      <h3>Where the lines come from</h3>
      <p>
        Two are standard: a yield curve below zero, and the Sahm rule’s half a point. The rest were chosen for this page, to be simple and the
        same for every cycle. They aren’t Anderson’s or Patel’s, and a sign close to its line could go either way next month.
      </p>
      <p>A sign that can’t be read isn’t counted. None of this changes the market score.</p>
    </Panel>
  );
}
