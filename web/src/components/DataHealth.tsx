// The health light in the header, and the panel behind it. The light is one word
// for a quick look; the panel says what's wrong, what ran and when, and which
// readings are worth a second look. The check itself is in lib/health.ts.

import { getHealth } from '@/lib/health';
import type { HealthRow } from '@/lib/health-view';
import { fmtAdelaideTime } from '@/lib/format';
import type { Tone } from '@/lib/theme';
import { Panel } from './Panels';
import { Dot, Fold, PanelLink } from './ui';

function Light({ tone, count, noun, state }: { tone: Tone; count: number; noun: string; state: string }) {
  return (
    <PanelLink to="health" className="health floating" label={`Data health: ${count ? `${count} ${noun} ${state}` : state}`}>
      <Dot tone={tone} />
      <span>
        {count > 0 && (
          <>
            {count} <span className="wide-only">{noun} </span>
          </>
        )}
        {state}
      </span>
    </PanelLink>
  );
}

function Rows({ rows, late }: { rows: HealthRow[]; late: Tone }) {
  return (
    <div className="rows mt-2">
      {rows.map((r) => (
        <div key={r.name} className="row phase-row">
          <Dot tone={r.ok ? 'go' : late} />
          <span className="name whitespace-normal">
            {r.name}
            <small>{r.note}</small>
          </span>
          <span className="figure">{r.figure}</span>
        </div>
      ))}
    </div>
  );
}

export async function DataHealth() {
  const health = await getHealth().catch((error: unknown) => {
    console.error('The data health check failed.', error);
    return undefined;
  });
  if (health === null) return null;
  if (!health) {
    return (
      <>
        <Light tone="steel" count={0} noun="" state="Not checked" />
        <Panel id="health" title="Data health">
          <p>The check couldn’t run, because the database didn’t answer. It runs again within the hour.</p>
        </Panel>
      </>
    );
  }

  const { light, lead, issues, automations, sources, trendless, readings, adjustments, places } = health;
  return (
    <>
      <Light {...light} />
      <Panel id="health" title="Data health">
        <p>{lead}</p>
        {issues.length > 0 && (
          <ul className="advice">
            {issues.map((i) => (
              <li key={i.text}>
                <Dot tone={i.tone} />
                {i.text}
              </li>
            ))}
          </ul>
        )}

        <h3>Automations</h3>
        <Rows rows={automations} late="danger" />

        <h3>Files the Cycle page reads each day</h3>
        <Rows rows={sources} late="caution" />

        {trendless.rows.length > 0 && (
          <>
            <h3>{trendless.share}% of the score can’t show a trend</h3>
            <p>These count in full, but have too few recent readings to say which way they’re heading.</p>
            <dl className="pairs">
              {trendless.rows.map((t) => (
                <div key={t.name}>
                  <dt>
                    {t.name}
                    <small>{t.why}</small>
                  </dt>
                  <dd>{t.share.toFixed(1)}%</dd>
                </div>
              ))}
            </dl>
          </>
        )}

        <Fold title="Each indicator’s readings">
          <dl className="pairs">
            {readings.map((r) => (
              <div key={r.name}>
                <dt>
                  {r.name}
                  <small>{r.from}</small>
                </dt>
                <dd>
                  {r.date}
                  <small>{r.age}</small>
                </dd>
              </div>
            ))}
          </dl>
        </Fold>

        {adjustments.length > 0 && (
          <Fold title="How the raw figures are adjusted">
            {adjustments.map((text) => (
              <p key={text}>{text}</p>
            ))}
          </Fold>
        )}

        {(places.odd.length > 0 || places.repeats.length > 0 || places.missing) && (
          <Fold title="Location figures worth a second look">
            <p>
              None of these are left out. The locations mix capitals, suburbs and towns, so an extreme figure is often a small sample rather than a mistake.
            </p>
            {places.odd.length > 0 && (
              <dl className="pairs">
                {places.odd.map((o) => (
                  <div key={`${o.name} ${o.note}`}>
                    <dt>
                      {o.name}
                      <small>{o.note}</small>
                    </dt>
                    <dd>{o.value}</dd>
                  </div>
                ))}
              </dl>
            )}
            {places.repeats.length > 0 && (
              <>
                <h4>Saved twice</h4>
                <p>
                  {places.repeated} readings were saved again under a second date, when a set was imported twice. The scores use only the newest of each.
                </p>
                <dl className="pairs">
                  {places.repeats.map((r) => (
                    <div key={`${r.name} ${r.dates}`}>
                      <dt>
                        {r.name}
                        <small>{r.dates}</small>
                      </dt>
                      <dd>{r.count}</dd>
                    </div>
                  ))}
                </dl>
              </>
            )}
            {places.missing && <p>{places.missing}</p>}
          </Fold>
        )}
        <p className="note">Checked at {fmtAdelaideTime(health.checkedAt)}.</p>
      </Panel>
    </>
  );
}
