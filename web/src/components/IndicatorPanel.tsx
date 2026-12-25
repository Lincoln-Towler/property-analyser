// One indicator in full: its graph against its target, what it does to the score,
// what it means, and the figures behind it. Opened from its tile on Home, and by
// the old /indicators#interest_rate links.

import { graphReach, warningInView, type IndicatorView } from '@/lib/indicator-view';
import { isoOfDay } from '@/lib/chart';
import { fmtMonth, fmtSigned } from '@/lib/format';
import { showDate, showValue } from '@/lib/formats';
import { Plot } from './charts/Plot';
import { Panel } from './Panels';
import { Facts, Figures, Status } from './ui';

export function IndicatorPanel({ view: v }: { view: IndicatorView }) {
  const { look, scored } = v;
  const reach = graphReach(v);
  const warned = warningInView(v, reach) ? v.warning! : null;
  const none = Math.abs(v.effect) < 0.05;
  return (
    <Panel id={v.key} title={v.name}>
      <div className="big">{v.reading}</div>
      <p className="unit mt-1">
        {v.status && (
          <>
            <Status tone={v.status.tone}>{v.status.label}</Status>
            {', '}
          </>
        )}
        {v.when}
      </p>
      {v.points.length > 1 ? (
        <Plot
          label={`${v.name} since ${fmtMonth(isoOfDay(v.points[0][0]))}, latest ${v.reading}${v.target ? `, target ${v.target}` : ''}`}
          lines={[{ points: v.points, tone: v.status?.tone ?? 'steel', step: look.step, width: 3 }]}
          value={look.value}
          tick={look.tick}
          date={look.date}
          include={reach}
          zone={v.zone && v.target ? { range: v.zone, label: `Target ${v.target}` } : null}
          rules={warned ? [{ at: warned.value, label: `${warned.name} ${warned.words}` }] : []}
        />
      ) : (
        <p>{v.points.length ? 'Only one reading so far, so there’s nothing to draw yet.' : 'No readings yet.'}</p>
      )}
      {v.weight > 0 && (
        <Facts
          items={[
            ['Target', v.target ?? 'None set'],
            ...(v.warning ? [[v.warning.name, v.warning.words] as [string, string]] : []),
            ['Counts for', `${Math.round(v.share)}% of the score`],
            ['Effect today', none ? 'None' : `${fmtSigned(v.effect)} points`],
          ]}
        />
      )}
      <p>
        {look.about}
        {scored && scored.trend_bonus !== 0 && (
          <>
            {' '}
            It has been {scored.trend} over three months, which {scored.trend_bonus > 0 ? 'adds 10 to' : 'takes 10 off'} its own score of {scored.score}.
          </>
        )}
      </p>
      {v.drift && <p>{v.drift}</p>}
      {v.weight === 0 && <p>Tracked for background. It isn’t part of the score.</p>}
      {look.source && <p className="note">Source: {look.source}.</p>}
      {v.points.length > 1 && (
        <Figures
          head={[look.step ? 'From' : 'When', 'Reading']}
          rows={v.points
            .slice(look.step ? -9 : -8, look.step ? -1 : undefined)
            .reverse()
            .map(([day, value]) => [showDate(look.date, isoOfDay(day)), showValue(look.value, value)])}
        />
      )}
    </Panel>
  );
}
