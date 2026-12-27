import type { Metadata } from 'next';
import { ABS_SAVED_ON, fetchCycleSigns, withSavedCopy } from '@/lib/cycle-signs';
import { WAVE_TOP, calendarNote, cycleSentence, cycleTitle, currentCycle, currentPhase, phaseLabel, phaseNotes, phaseTone, phaseYears, theoryAdvice, whatComesNext, yearSpan } from '@/lib/cycle-view';
import { STEPS, countStates, signViews, signsTitle, stepFromPeak, yearAgoSays } from '@/lib/sign-view';
import { tallies } from '@/lib/sign-rules';
import { dayOf } from '@/lib/chart';
import { fmtDate } from '@/lib/format';
import type { AndersonState } from '@/lib/scoring/anderson';
import { vars, type Tone } from '@/lib/theme';
import { LightKey, Lights, lightsSay } from '@/components/charts/Lights';
import { Wave } from '@/components/charts/Wave';
import { Chevron } from '@/components/icons';
import { Panel } from '@/components/Panels';
import { LightsPanel, SignPanel } from '@/components/SignPanel';
import { StepCard } from '@/components/SignSteps';
import { BeforeCard, BeforePanel, LastTimeCard, LastTimePanel } from '@/components/SignsBefore';
import { CardHead, Colophon, Dot, Facts, PageTitle, PanelLink, SectionHead } from '@/components/ui';

export const revalidate = 3600;
export const metadata: Metadata = { title: 'Cycle' };

/** How far back each sign's line goes: ten years, the same stretch its rule looks at. */
const LINE_DAYS = 3652;

function PhasesPanel({ state }: { state: AndersonState }) {
  const next = whatComesNext(state);
  const marks: Record<string, [Tone, string]> = {
    completed: ['steel', 'Done'],
    in_progress: [phaseTone(currentPhase(state)), 'Now'],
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

export default async function CyclePage() {
  const now = new Date();
  const state = currentCycle(now);
  // Display only: the signs never reach the score (lib/cycle-signs.ts). An ABS
  // sign that can't be read today comes from the saved copy, and says so.
  const { signs, saved } = withSavedCopy(await fetchCycleSigns());
  const views = signViews(signs, saved);
  const steps = STEPS.map((step) => ({ step, views: views.filter((v) => v.step === step.key) }));
  const all = tallies(views.map((v) => ({ kind: v.kind, rows: v.judged })));
  const { read } = countStates(views);
  const today = dayOf(now.toISOString().slice(0, 10));
  const days = [today - LINE_DAYS, today] as const;

  return (
    <>
      <PageTitle title={cycleTitle(state)}>{cycleSentence(state)}</PageTitle>

      <PanelLink to="phases" className="card wave-card">
        <CardHead opens>The shape of a land cycle</CardHead>
        <span className="note mt-0.5!">An illustration, not data. The numbers are the four steps below.</span>
        <div className="mt-2">
          <Wave state={state} full marks={steps.map((s) => ({ n: s.step.n, year: WAVE_TOP + stepFromPeak(s.views) }))} h={290} phoneH={230} />
        </div>
      </PanelLink>

      <SectionHead title={signsTitle(views)}>
        {yearAgoSays(all)} They’re in four steps, in the order they turned last time. {read > 0 && calendarNote(state)}
      </SectionHead>
      <div className="signs">
        <PanelLink to="lights" className="card count" style={vars({ n: 1 })} label={`${lightsSay(steps)} How the lights work`}>
          <span className="hd">
            <LightKey views={views} />
            <Chevron />
          </span>
          <Lights steps={steps} />
        </PanelLink>
        {read > 0 && <BeforeCard all={all} n={2} />}
        <div className="half">
          <StepCard {...steps[0]} days={days} n={3} />
          <StepCard {...steps[1]} days={days} n={4} />
        </div>
        <div className="half">
          <StepCard {...steps[2]} days={days} n={5} />
          <StepCard {...steps[3]} days={days} n={6} />
          <LastTimeCard steps={steps} n={7} />
        </div>
      </div>

      <Colophon>
        Shown for context: none of these signs change the market score. Each one is its publisher’s own figures, read once a day. They’re for
        Australia unless they say US, and metals and oil are world prices. Each line covers ten years, on a scale of its own.
        {saved.length > 0 && ` The ABS website couldn’t be read today, so its figures come from a copy saved on ${fmtDate(ABS_SAVED_ON)}.`}
      </Colophon>

      <PhasesPanel state={state} />
      <LightsPanel />
      <BeforePanel all={all} />
      <LastTimePanel steps={steps} />
      {views.map((v) => (
        <SignPanel key={v.key} sign={v} />
      ))}
    </>
  );
}
