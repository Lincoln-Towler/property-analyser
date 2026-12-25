import type { Metadata } from 'next';
import type { ReactNode } from 'react';
import { ABS_SAVED_ON, CYCLE_FROM, LAST_CYCLE_TOPS, fetchCycleSigns, withSavedCopy } from '@/lib/cycle-signs';
import { cycleSentence, cycleTitle, currentCycle, phaseLabel, phaseNotes, phaseYears, theoryAdvice, whatComesNext, yearSpan } from '@/lib/cycle-view';
import { buildingWentFirst, orderOfTops, signViews, topsTitle, type SignView } from '@/lib/sign-view';
import { dayOf, isoOfDay, nearest } from '@/lib/chart';
import { countWord, fmtDate, fmtMonth, sentenceCase } from '@/lib/format';
import type { AndersonState } from '@/lib/scoring/anderson';
import { vars, type Tone } from '@/lib/theme';
import { Spark } from '@/components/charts/Spark';
import { TopLine } from '@/components/charts/TopLine';
import { Wave } from '@/components/charts/Wave';
import { Chevron } from '@/components/icons';
import { Panel } from '@/components/Panels';
import { SignPanel } from '@/components/SignPanel';
import { Big, CardHead, Colophon, Dot, Facts, Fold, Pairs, PageTitle, PanelLink, SectionHead, Status } from '@/components/ui';

export const revalidate = 3600;
export const metadata: Metadata = { title: 'Cycle' };

const SINCE = dayOf(CYCLE_FROM);

/** The short name on a phone, the full one everywhere else. */
function Name({ sign: v }: { sign: SignView }) {
  if (!v.short) return v.name;
  return (
    <>
      <span className="short">{v.short}</span>
      <span className="full">{v.name}</span>
    </>
  );
}

/* ---------- the order of tops ---------- */

/** A stretch of whole years, and where a day falls along it in percent. */
function yearTrack(from: number, to: number) {
  const days = [dayOf(`${from}-01-01`), dayOf(`${to}-01-01`)] as const;
  return { from, to, days, x: (day: number) => Number((((day - days[0]) / (days[1] - days[0])) * 100).toFixed(2)) };
}
type YearTrack = ReturnType<typeof yearTrack>;

function Years({ track, step }: { track: YearTrack; step: number }) {
  const years: number[] = [];
  for (let y = Math.ceil(track.from / step) * step; y < track.to; y += step) years.push(y);
  return (
    <span className="years">
      {years.map((y) => (
        <span key={y} style={{ left: `${track.x(dayOf(`${y}-01-01`))}%` }}>
          {y}
        </span>
      ))}
    </span>
  );
}

/** One sign on the shared timeline. The line needs no scale: what counts is when it topped. */
function TopRow({ sign: v, track }: { sign: SignView; track: YearTrack }) {
  if (!v.points.length) {
    return (
      <PanelLink to="health" className="top-row" label={`${v.name}, not read today. See which source is offline`}>
        <span className="name">
          <Name sign={v} />
          <small>not read today</small>
        </span>
        <span />
        <span />
        <Chevron />
      </PanelLink>
    );
  }
  const topped = v.high ? `topped ${fmtMonth(isoOfDay(v.high[0]))}` : 'still at its high';
  return (
    <PanelLink to={v.key} className="top-row" label={`${v.name}, ${topped}. ${v.high ? `${v.stands} since, to ${v.reading}` : v.reading}`}>
      <span className="name">
        <Name sign={v} />
        <small>{topped}</small>
      </span>
      <TopLine points={v.points.filter(([day]) => day >= track.days[0])} high={v.high} days={track.days} tone={v.tone} log={v.log} />
      <span className="figure">
        {v.high ? v.stands.replace(' points', ' pts') : v.reading}
        {v.high && (
          <small>
            <span className="wide-only">to </span>
            {v.reading}
          </small>
        )}
      </span>
      <Chevron />
    </PanelLink>
  );
}

/* ---------- a sign's tile ---------- */

function SignTile({ sign: v, n }: { sign: SignView; n: number }) {
  if (!v.points.length) {
    return (
      <section className="card tile span4" style={vars({ n })}>
        <CardHead>{v.name}</CardHead>
        <p className="note mt-2 mb-5">
          {v.publisher}’s {v.file} couldn’t be read today, so nothing is drawn.
        </p>
      </section>
    );
  }
  const recent = v.points.filter(([day]) => day >= SINCE);
  return (
    <PanelLink to={v.key} className="card tile span4" style={vars({ n })} label={`${v.name}: ${v.reading}, ${v.when}. ${v.stands} ${v.standsMore ?? ''}`}>
      <CardHead opens>
        <Name sign={v} />
      </CardHead>
      <Big>{v.reading}</Big>
      <span className="meta">
        <Status tone={v.tone}>{v.stands}</Status>
        {v.standsMore && <span>{v.standsMore}</span>}
      </span>
      <Spark
        points={recent}
        tone={v.tone}
        split={v.high ? nearest(recent, v.high[0]) : null}
        height={66}
        log={v.log}
        crossed={v.crossed}
      />
    </PanelLink>
  );
}

/* ---------- panels ---------- */

function PhasesPanel({ state }: { state: AndersonState }) {
  const next = whatComesNext(state);
  const marks: Record<string, [Tone, string]> = {
    completed: ['steel', 'Done'],
    in_progress: ['danger', 'Now'],
    approaching: ['caution', 'Next'],
    upcoming: ['steel', 'Later'],
  };
  return (
    <Panel id="phases" title="The five phases">
      <p>
        Anderson counts {state.cycleLength} years from one low to the next. This one is counted from {state.cycleStart}
        {state.cycleStart === 2008 && ', the bottom of the global financial crisis'}, the same year the market score uses.
      </p>
      <ol className="rows">
        {state.phases.map((p) => (
          <li key={p.start} className="row phase-row" aria-current={p.status === 'in_progress' ? 'step' : undefined}>
            <Dot tone={marks[p.status][0]} />
            <span className="name">
              {phaseLabel(p)}, {phaseYears(p)}
              <small>{phaseNotes(p)}</small>
            </span>
            <span className="figure">{marks[p.status][1]}</span>
          </li>
        ))}
      </ol>
      <Facts
        items={[
          ['Predicted peak', state.predictedPeakYear],
          ['Downturn', yearSpan(state.crashStartYear, state.crashEndYear)],
          ['Best time to buy', yearSpan(state.bestBuyStart, state.bestBuyEnd)],
        ]}
      />
      <h3>Signs of this phase</h3>
      <p>{state.warningSigns.map((w, i) => (i ? w[0].toLowerCase() + w.slice(1) : w)).join(', ')}.</p>
      <h3>{next.title}</h3>
      <p>{next.text}</p>
      <h3>What the theory suggests now</h3>
      <ul className="advice">
        {theoryAdvice(state).map((a) => (
          <li key={a.text}>
            <Dot tone={a.tone} />
            {a.text}
          </li>
        ))}
      </ul>
      <p className="note">One theory among many. It has fitted past cycles well, but nothing guarantees the next one. Not financial advice.</p>
    </Panel>
  );
}

function LastTimePanel() {
  const track = yearTrack(2005, 2009);
  return (
    <Panel id="last-time" title="The tops of 2005–08">
      <p>In the United States, builders’ shares topped three years before oil. Commodities came last, five to nine months after shares.</p>
      <div className="tops last-tops mt-4">
        <div className="top-row years-row" aria-hidden>
          <span />
          <Years track={track} step={1} />
        </div>
        {LAST_CYCLE_TOPS.map((t) => (
          <div key={t.sign} className="top-row">
            <span className="name">{t.sign}</span>
            <span className="track">
              <b style={{ left: `${track.x(dayOf(t.date))}%` }} />
            </span>
            <span className="figure">{fmtMonth(t.date)}</span>
          </div>
        ))}
      </div>
      <h3>Bear in mind</h3>
      <p>
        The order has held in past cycles, but the lead times vary too much to time a peak. Australian building led by about a year in the
        1980s and by four or five in the 2000s. Commodity tops alone don’t mark the end.
      </p>
      <p>Anderson’s and Patel’s paid newsletters aren’t used. This draws on their public work.</p>
      <Fold title="Where each date comes from">
        <Pairs items={LAST_CYCLE_TOPS.map((t): [ReactNode, ReactNode] => [t.sign, t.source])} />
      </Fold>
    </Panel>
  );
}

/* ---------- the page ---------- */

export default async function CyclePage() {
  const state = currentCycle(new Date());
  // Display only: the signs never reach the score (lib/cycle-signs.ts). An ABS
  // sign that can't be read today comes from the saved copy, and says so.
  const { signs, saved } = withSavedCopy(await fetchCycleSigns());
  const views = signViews(signs, saved);
  const tops = orderOfTops(views);
  const newest = Math.max(dayOf('2026-01-01'), ...tops.flatMap((v) => v.points.slice(-1).map(([day]) => day)));
  const track = yearTrack(2009, Number(isoOfDay(newest).slice(0, 4)) + 1);

  return (
    <>
      <PageTitle title={cycleTitle(state)}>{cycleSentence(state)}</PageTitle>

      <PanelLink to="phases" className="card wave-card">
        <CardHead opens>The shape of a land cycle</CardHead>
        <span className="note mt-0.5!">An illustration, not data</span>
        <div className="mt-2">
          <Wave state={state} full h={290} phoneH={230} />
        </div>
      </PanelLink>

      <SectionHead
        title={topsTitle(tops)}
        side={
          <PanelLink to="last-time" className="push">
            How it went last time <Chevron />
          </PanelLink>
        }
      >
        {sentenceCase(countWord(tops.length))} signs that Anderson and Patel say come near a cycle’s end, in the order they topped.
        {buildingWentFirst(tops) && ' Building went before commodities, as it did in 2005–08.'}
      </SectionHead>
      <section className="card">
        <div className="tops">
          <div className="top-row years-row" aria-hidden>
            <span />
            <Years track={track} step={5} />
          </div>
          {tops.map((v) => (
            <TopRow key={v.key} sign={v} track={track} />
          ))}
        </div>
      </section>

      <SectionHead title="Rates, land and jobs">Rates tend to rise into a peak. Land and jobs confirm it afterwards.</SectionHead>
      <div className="deck tiles">
        {views
          .filter((v) => !v.tops)
          .map((v, n) => (
            <SignTile key={v.key} sign={v} n={n} />
          ))}
      </div>

      <Colophon>
        Shown for context: none of these signs change the market score. Each one is its publisher’s own figures, read once a day, and each
        line has its own scale.
        {saved.length > 0 && ` The ABS website couldn’t be read today, so its figures come from a copy saved on ${fmtDate(ABS_SAVED_ON)}.`}
      </Colophon>

      <PhasesPanel state={state} />
      <LastTimePanel />
      {views.map((v) => (
        <SignPanel key={v.key} sign={v} />
      ))}
    </>
  );
}
