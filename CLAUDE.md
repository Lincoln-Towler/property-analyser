# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Lincoln's personal Australian property-market analyser, plus a separate Bitcoin cycle signal that shares the same database. Lincoln is a coding beginner: explain changes in plain language and keep PRs small.

- **Live site:** `web/` (Next.js on Vercel, https://property-analyser-three.vercel.app). The site is public.
- **Data:** the Supabase project `property-analyzer` (ref `uorrpukzqwyvzbewgudk`, ap-southeast-2).
- **Feeds:** n8n workflows on Lincoln's self-hosted n8n (TrueNAS, behind Cloudflare Access). Cloud sessions can't reach it, so workflow changes are delivered as JSON files for him to import.
- **Legacy:** `legacy/` holds the retired Streamlit app (`property_analysis_dashboard.py`). It's no longer deployed, but it's still the reference the web scoring engine is parity-tested against. Don't change scoring in it.
- **Notes:** `obsidian-vault/` holds Lincoln's notes: architecture, `Changelog.md`, dated handoff notes and the cutover checklist. Add a changelog entry for notable changes.
- **In-flight work:** read the newest `obsidian-vault/*Handoff*.md` before starting. It records decisions waiting on Lincoln that aren't visible in the code.

## Commands

The web app needs Node 22, from 22.12 up (Vitest's minimum).

```bash
cd web
npm ci
npm run dev                       # needs .env.local (copy .env.example); without env vars pages show a setup notice
npm test                          # vitest: scoring parity + unit tests
npx vitest run tests/ui.test.ts   # one file
npx vitest run -t "readable"      # tests whose name matches
npm run typecheck
npm run build
```

CI (`.github/workflows/web-ci.yml`) runs test, typecheck and build on every change under `web/`.

**Next.js 16** (since 25 Dec 2026, with React 19.3):
- Much has changed since 15. The docs for the exact version installed are in `web/node_modules/next/dist/docs/`, so read the page you need there first.
- If `next dev` or `next build` stops to say the installed version has a known security hole, tell Lincoln. Running the same command again within five minutes carries on. It only stops for coding agents and people at a terminal, so it can't hold up Vercel or CI.
- `next dev` writes `web/AGENTS.md` each time it runs. Git ignores it.

The parity fixtures come from running the original Python. Regenerate them only when you change scoring on purpose: `python3 tests/generate_fixtures.py tests/fixtures/golden.json` (run from `web/`). Then commit the scoring change on its own, with the score delta recorded.

n8n workflows (Node 22 for the tests, Python 3 for the builders; neither needs dependencies):

```bash
cd n8n/src
node test.js && node test_locations.js && node test_location_facts.js && node test_btc.js
python3 build.py && python3 build_locations.py && python3 build_location_facts.py && python3 build_btc.py   # writes n8n/workflows/*.json
node dry_run_location_facts.js "Wodonga VIC"   # the location_facts feeds against the live sources; writes nothing
```

Edit `n8n/src/code/*.js` and `n8n/src/build_*.py`, then rebuild. Never hand-edit `n8n/workflows/*.json`. A rebuild gives every node a fresh random ID, and nothing else changes.

## How a change reaches the site

1. Commit to a `claude/…` branch and push.
2. Lincoln merges the PR into `main`.
3. Vercel auto-deploys from `main`. Pages use ISR (`revalidate = 3600`), so a deploy is what makes a change visible, not a page refresh.

Nothing is live until the merge. If he says "I can't see X", check `git log origin/main` first, then whether Vercel redeployed.

**Vercel isn't quite a local build.** When it rebuilds Home it calls the page `/index`, not `/`, which had the site drawing Home twice on every visit until December 2026 (`lib/tabs.ts`; DESIGN.md, "The server and the browser must agree"). After a deploy, look at the live page as well.

## Architecture

**Data flows** from n8n into Supabase, and the site reads it. Writes use the service role: the "Supabase account" credential in n8n, and `SUPABASE_SERVICE_ROLE_KEY` in Vercel, which is used by `/api/snapshot` and the server-side BTC reads. `anon` and `authenticated` can only read: RLS blocks their writes, and migration `0015` removed the write permissions as well.

**Economic indicators**
- n8n upserts into `economic_indicators_history` (`on_conflict=date,indicator_name`).
- Manual or backfilled rows go into `economic_indicators`, with a `source` label.
- The view `economic_indicators_combined` (SECURITY INVOKER) merges the two. A manual row wins when both have the same date and indicator. The site and the snapshot cron read only this view.
- A `CHECK (is_known_indicator(...))` constraint allows only the 12 known names.
- Monthly and quarterly values are dated the first day of the period.
- **Household debt** comes from the BIS's data service (added 23 Dec 2026, `n8n/README.md`). Each run saves the newest 8 quarters, so the BIS's revisions come through. The five quarters entered by hand (June 2025 to June 2026, `0027`) win over the feed's copies of the same dates until they leave the two-year window in mid-2028. They matched the BIS's December 2026 release.
- The feed runs daily and saves the cash rate on every run, which is how the health check can tell it's alive. So `prepareSeries` returns two things: `series` (every reading, for charts and the audit) and `scoring` (what the engine reads, where the cash rate keeps only the rows where it changed). Without that, a repeat of the same rate reads as "stable" a week after a rise.

**Web data path**
- `web/src/lib/data.ts` makes one query per table per ISR window (`revalidate = 3600`).
- **Use `supabaseClient` (`lib/supabase.ts`) for all database access, never `createClient`.** It retries a read when Supabase can't be reached. Without that, one timeout (Cloudflare's 522) fails a whole Vercel deploy.
- `lib/transforms.ts` then drops implausible values and annualises building approvals, since the feed delivers monthly *original*, not seasonally adjusted, readings.
- `/api/snapshot` runs on Vercel Cron at 21:00 UTC (`web/vercel.json`) and upserts the day's score into `market_score_history`. Then it moves Bitcoin's price levels (see "BTC signal"). If that part fails, the score is still saved.

**Scoring**
- `web/src/lib/scoring/` is a pure TypeScript port of the Python engine: `engine.ts` (v3 score, audit), `commentary.ts`, `anderson.ts` and `location.ts`.
- `config.ts` (`INDICATORS_CONFIG`) is the single source of thresholds for both the score and the UI.
- Known quirks of the Python are kept on purpose (see the PARITY NOTE in `engine.ts`). Output must match `tests/fixtures/golden.json` exactly.
- UI-only derivations live outside the engine: `scoring/ui-helpers.ts` (each reading's status, target and warning in words), `lib/indicator-view.ts`, `lib/score-build.ts` (what each indicator adds or takes away), `lib/score-moves.ts` (why the score moved from one day to another), `lib/format.ts` and `lib/theme.ts`.
- **Why the score moved** is worked out from what each day's snapshot saved about itself (`market_score_history.breakdown`), never from today's readings. A day saved without one says so rather than guess. Tests check that the causes add up to the move.

**Property data**
- `property_data` holds `(date, location, metric_name, value, source)`.
- `median_price` is SQM's 13-week average **asking** price for 3-bed houses, not a sold median. Rows before October 2026 are sold medians from other publishers, so never join them into one line: Sydney would "rise" 39% from August to October just by changing measure. The site's price graphs use `location_facts` instead, which is SQM throughout (`askingPriceHistory`).
- `days_on_market` and `sales_volume` are entered manually, by Lincoln's choice.

**Location pages** (`/locations/[slug]`, e.g. `/locations/wodonga-vic`)
- One page per location, linked from its panel on `/locations` and on Home. Each has the score broken into its four readings, the EMPIRICAL checklist, long-run history and checked projects. `locationSlug` turns 'Port-Adelaide SA' into `port-adelaide-sa`.
- **Two tables** (`0023`), read-only to the public like the rest:
  - `location_facts`: long-run figures, one row per `(location, metric_name, detail, as_of)`.
    - Sources: SQM asking prices and listings by age; ABS population, migration, building approvals and Census industry shares; DEWR unemployment.
    - `as_of` is the end of the period: the month's end, 30 June for a financial year, or Census night.
    - `detail` splits a series ('3-bed houses', 'under 30 days', an industry name). It's '' when there's nothing to split.
  - `location_projects`: infrastructure projects, each checked against its owner's own page (`source_url`, `checked_on`). Hotspotting's list is for leads only.
    - All 11 have them: 50 projects, entered by hand (`0025` Wodonga, `0026` the other ten, 14 Dec 2026). How they were chosen and measured is in `0026`'s header.
    - Capitals list only their largest projects within 35 km. Port Adelaide's list holds the projects around the Port; Adelaide's holds the city-wide ones, and the Osborne yard is on both.
    - `value_m` is empty unless the owner publishes one figure for the whole project, so the page's total says "where a value is published".
- **Loading: n8n, for all 11** (`n8n/README.md`, "The location pages' figures").
  - *Location Data (SQM)* saves SQM's history every Monday; *Location Facts (ABS, DEWR)* saves the ABS and DEWR figures on the 1st of each month. Both send the whole history each run, one save per location.
  - The locations, with their SQM query, ABS area and DEWR code, are in `n8n/src/code/locations.js`.
  - **Capitals** are read for the ABS's Greater Capital City area (`ABS_REGIONAL_ASGS2021`), the whole city, like SQM's city figures. DEWR covers council areas only, so capitals have no unemployment figures, and their Increasing employment test says so. The page labels capitals' figures with the city's name (`absAreaKind`, from the ABS dataset in `source`).
  - DEWR's file address changes each quarter; the workflow reads the newest from DEWR's page. DEWR's site blocks the user agent "axios", so the fetches name themselves.
  - Lincoln imported both on 14 Dec 2026 and ran them once: all 11 loaded, 15,796 rows. Wodonga's first load was by hand (`0024`).
  - `supabase/loaders/location_facts.mjs` (Wodonga only, prints SQL, writes nothing) is the hand loader the n8n code was ported from. `test_location_facts.js` checks the two still agree, and `dry_run_location_facts.js` prints the same summary as its `--summary`.
- **Supabase returns at most 1,000 rows a request.** Wodonga alone has 1,504 facts, so `getLocationDetail` pages through them. Any new read of `location_facts` must page too.
- **EMPIRICAL:** the checklist uses Hotspotting's nine test names word for word and in order, credited (Lincoln's request, 14 Dec 2026). Every finding comes from our own data: never copy Hotspotting's text, results or project list. The checklist sits beside the score and doesn't change it.
- **Increasing employment** passes when DEWR's unemployment rate is lower than in the same quarter a year earlier, compared to one decimal place as published. DEWR says employment shouldn't be worked out from its figures (labour force less the unemployed), so the page never shows a number of people in work (Lincoln, 14 Dec 2026).
- `locationScoreParts` (`scoring/location.ts`) breaks the score into its readings, and `locationScore` is their sum. A test checks it against the old rules at every band edge.

**BTC signal** (separate from the property score)
- `btc_key_levels` holds the price levels. Each is a whole percentage of Bitcoin's 200-week average (`pct_of_200w_avg`) and has a `base_score`.
- **The levels follow the average** (`0029`, 27 Dec 2026). `level_usd` is worked out from the percentage, to the nearest $100. To move a level, change its percentage.
  - The average is the mean of the last 200 Sunday closes (UTC), so it changes once a week, by about 0.2%.
  - The site's daily job (`/api/snapshot`) works it out from Coin Metrics (`lib/btc-levels.ts`) and hands it to `set_btc_200w_average()`, which saves it in `btc_200w_average` and rewrites every `level_usd`. A new week's average arrives on Tuesday morning in Adelaide, after that day's brief, so Wednesday's is the first to use it.
  - The function refuses an older week, or a move of more than 2% a week. Then the levels stay as they were, and the health check notices after a week.
- `btc_context_flags` holds the flags: `score_modifier` ±0.5 each, `is_active`.
- `get_btc_signal(price)` = base score of the price's band, plus the sum of active modifiers **capped at ±2**, clamped to 1–10. The band changes only once the price is **2.5% past a level** (`btc_band_for_price`, starting from the last reading's band, which is found by its level's id, `band_id`, because its dollar figure moves). Below every band, the deepest band's score applies. It logs to `btc_signal_log`. Lincoln's separate BTC brief workflow calls it daily. Only the service role may call it.
- `preview_btc_signal(price)` gives the same answer without logging. **Use it to try prices.** Trial calls to `get_btc_signal` used to land in the log; the 43 from April and July are marked `is_test` (not deleted), and `/btc` and the buffer ignore them.
- **Cowen workflow:** writes paraphrased video summaries to `btc_video_analysis` and flag changes to `btc_flag_suggestions`. Saving a row applies it straight away (trigger `apply_on_insert`), and the table stays as the log of what changed and why.
  - **Only Cowen's own views change a flag.** Claude says who speaks in each video and which changes rest on a guest's view, and *Prepare rows* drops the guests' ones. Guests' videos still get a summary.
  - A new flag with no size, or switched off, is left out, because it would only take one of the 20 places.
  - It runs at 5:30am, because the morning brief reads the flags at 6:00.
- **Limits:** ±0.5 per flag and a maximum of 20 active flags. When the list is full, the flag that's gone longest without a refresh retires to make room, so it can't jam.
- **The site** reads these tables server-side with the service role (`lib/btc.ts`), for `/btc`, Home's Bitcoin card and the health check. Pure view logic lives in `lib/btc-view.ts`. When something about a reading needs saying (an old price, flags changed since), `signalNotes` puts it at the top of `/btc`.
- **Live indicators on `/btc`:** the 200-week average and realized price come from Coin Metrics' free community API (`lib/btc-indicators.ts`, no key, cached 6 hours). The daily job takes its average from the same code. The realized price is display only: Coin Metrics matched Cowen's ~$54K from April to mid-November 2026, then slid to $51.4K in the December crash while he still quoted ~$54K.

**Late-cycle signs on `/cycle`** (December 2026)
- The leading indicators Anderson and Patel watch near a land-cycle peak, as 14 lights under the page's wave. They're in four steps, in the order they turned around 2008, and the headline counts them ("8 of 14 signs of a cycle's end are showing"). Each sign's words and its place are in `lib/sign-view.ts`. The research, with a source for every figure, is `obsidian-vault/Research 2026-12-23 (Cycle leading indicators).md`.
- **When a sign counts as showing** is in `lib/sign-rules.ts`: one rule for each kind of figure (`LINES`). It looks only at readings up to a given day, so any month can be judged the way today is. That's how the page can say "A year ago, one was showing" and answer "Has it been this high before?"
  - The lines are this site's own (27 Dec 2026), except two standard ones: a yield curve below zero, and the Sahm rule's 0.5. They aren't Anderson's or Patel's, and the page says so.
  - A high count has also come when no cycle ended (1986–87, 2000–01, 2020, 2022–24), so the page has to keep saying it isn't proof of an end.
- **The wave goes by the calendar and the signs go by the figures,** so they can disagree. From 1 Jan 2027 the calendar says "A new cycle", and `calendarNote` explains why the signs don't follow it.
- `lib/cycle-signs.ts` reads each sign straight from its publisher's own file: the ABS (building approvals and activity), the World Bank's Pink Sheet (copper, gold, silver and Brent oil), State Street (the XHB fund's daily prices), the RBA's CSV tables (D1 credit growth, F1.1 bank bills, F2.1 bond yields), the US Treasury's daily yield CSVs, the ABS's national accounts (land values and land's share, Tables 10 and 41, yearly at 30 June) and the ABS's Labour Force (Table 1, for the Sahm rule, worked out by `sahmRule`; kept apart from the score's unemployment feed, as the research note advises). There's no n8n feed and no table: the server fetches each file at most once a day (`next.revalidate`), like `/btc`'s live indicators. `lib/xlsx.ts` is a small .xlsx reader for those files, built on Node's zlib.
- **Two committed histories** in `lib/history/` fill in what the live files don't reach back to. Each JSON names its source.
  - `rba-10-year-1969-2013.json`: the 10-year yield from the RBA's archived F2 table, the same series ID (FCMYGBAG10) that F2.1 continues from Jun 2013. Where they overlap, the history wins (`continueHistory`).
  - `us-10y-2y-1990-2025.json`: monthly averages of the Treasury's 10-year less 2-year, built once from its yearly CSVs. The site reads live only the years after it (`liveTreasuryYears`), so the list grows by one each January. Extend the history from the same CSVs if that ever gets slow.
- F1.1 shows bank bills as 0.00 for Nov 1969, between 5.60 and 5.65: a placeholder, not a rate. `placeholderZeros` leaves it out, and the page says so under the chart.
- The ABS and World Bank files keep their names, but their folders change with each release, so the loader takes the current link from the publisher's page (`FILE_PATTERNS`).
- **Display only:** nothing in `scoring/` imports any of this, and a test keeps it that way.
- A file that can't be read leaves its sign unlit and out of the count, and the page says so. The health check looks at each file's newest figure (`cycleSignSources`).
  - **The ABS's are the exception while a saved copy is fresh enough.** The ABS took its website offline from 24 Dec 2026 to 4 Jan 2027. `lib/history/abs-saved-copy.json` holds its six series as the live read gave them on 23 Dec, from the ABS's own spreadsheets, each with its file's address. `withSavedCopy` draws an ABS sign from it when the live read comes back empty, and the sign says so, with the date. The health check still judges the live read, so it shows the ABS as offline.
  - The copy retires itself: a series is used only while it's no older than its file's age limit in the health check (`ABS_LIMIT_DAYS`). That's until 19 Jan 2027 for approvals, 4 Feb for the labour force, 6 Feb for building activity and 28 Dec 2027 for the balance sheets. To refresh it after a future outage, rebuild it the same way from the newest files (its `note` says how).

**Design system** (frosted glass, December 2026)
- Read `web/DESIGN.md` before changing the UI. `tests/design.test.ts` enforces most of it.
- **Colour values live only in `app/globals.css`** (`@theme`). Everything else names them: `paint('go')` from `lib/theme.ts`, or `var(--color-go)`. Surfaces and layout are in `app/glass.css` and graphs in `app/charts.css`. Both load into Tailwind's components layer, so a utility class wins over them.
- **Four tabs:** Home, Locations, Cycle and Bitcoin. A page shows a number, a word and a graph; the details open in a panel. `<PanelLink to="x">` (`components/ui.tsx`) opens `<Panel id="x">` (`components/Panels.tsx`), and the address holds which is open. `/indicators` and `/audit` redirect to where their contents went (`next.config.ts`).
- **One status rule:** `readingStatus` in `scoring/ui-helpers.ts`, which asks the engine's own classifier. Don't write another. The same goes for a score's colour: `signalBand` for the market score and its parts, `locationTone` for a location's (`lib/theme.ts`).
- **Graphs are our own SVG** (`components/charts/`), on geometry in `lib/chart.ts`, and panels are the browser's own `<dialog>`. Recharts and Base UI were removed. Don't add a chart or component library.
- **Check it in Safari,** not just Chrome: Lincoln reads the site on an iPhone, and Safari has already drawn things differently (DESIGN.md, "Safari").

**Automation health**
- The light in the header, on every page, opens the health panel (`components/DataHealth.tsx`). Nobody checks the feeds by hand, and they once died unnoticed for months, so the site has to say when one stops.
- `lib/health.ts` runs the check when a page refreshes, at most hourly. `lib/feed-health.ts` decides what's late, and `lib/health-view.ts` puts it into words and picks the light's colour. When a table can't be read, its automations say "Not checked" rather than late. If the whole check fails, the light says so and the page still loads.
- **Each indicator has its own age limit** (`MAX_AGE_DAYS`): its longest normal wait for the next release, plus at least a week. A monthly figure is dated the 1st, and the next can take 77 to 102 days to come out, so one shared limit raised false alarms. The weekly auction report skips the odd weekend, and stops from mid-December to early February. If a feed is flagged, check the publisher's release dates before changing a limit or a workflow.

## Rules

- **Production database changes:** back up first and get Lincoln's OK. Record each change as the next numbered file in `supabase/migrations/`. Some migrations were applied through the Supabase dashboard or MCP and committed afterwards as records. Their headers say "ALREADY APPLIED", so check `list_migrations` before running anything.
- **No approval steps, and nothing writable on the website.** Lincoln's decision, November 2026. BTC flag changes apply automatically, and the public site stays read-only: no login, admin page, approval screen or public write route. The only writers are the service-role automations. Don't propose adding one back.
- **Change BTC flags through the log.** To change a flag by hand, insert a row into `btc_flag_suggestions` (`video_id` NULL, with a `reason`). It applies straight away and leaves a record. Don't edit `btc_context_flags` directly.
- **Keep these in sync** when one changes (only with Lincoln's agreement):
  - **Flag cap ±2:** `preview_btc_signal` (which `get_btc_signal` calls), `BTC_MODIFIER_CAP` in `web/src/lib/btc-view.ts`, and `n8n/src/code/btc_build_request.js`.
  - **20-flag limit:** `apply_btc_flag_suggestion`, `btc_build_request.js` and `BTC_MAX_ACTIVE_FLAGS` in `btc-view.ts`.
  - **BTC signal thresholds:** `preview_btc_signal` and `BTC_SIGNALS` in `btc-view.ts`.
  - **BTC band buffer 2.5%:** `btc_band_for_price` and `BTC_BAND_BUFFER` in `btc-view.ts`.
  - **Market-score bands:** `signalForScore` in `engine.ts` and `SIGNAL_BANDS` in `lib/theme.ts` (pinned by `tests/ui.test.ts`).
- **The repo is public.** Credentials live in n8n and Vercel only. n8n credential blocks in the workflow JSON hold only an internal ID and name, which is fine to commit.
- **Cowen content:** store and display only paraphrased summaries and price levels. Never store or show transcript text.
- **n8n pitfalls:**
  - Supabase save nodes must leave Response Format on Autodetect, because JSON crashes on Supabase's empty 201 reply.
  - Use On Error → Continue, so one bad source doesn't stop the run.
  - Turn on Always Output Data for lookups that can be empty.
  - Upsert instead of using Supabase "Update row" nodes.
  - Batch rate-limited APIs one request at a time.
- Keep the site's "not financial advice" framing.

### Never modify Lincoln's data to make a problem go away

An August 2026 audit proposed deleting 31 "outlier" readings. An adversarial review rejected every one, and several accusations contained arithmetic errors (e.g. calling Brisbane's −30.93% growth impossible by comparing two non-overlapping windows). **Surface anomalies, never delete them.** `web/src/lib/property-audit.ts` and the health panel ("Location figures worth a second look") are the mechanism. Read-time filtering (`transforms.ts`) is acceptable; deleting rows is not.

Values that look impossible often aren't. "Locations" mix capitals, suburbs and regional towns at different geographic scopes, so Sydney's February snapshot (sales volume 13, 106 days on market) is a sub-market sample, not a city-wide figure.

Correcting a value against a named source, after a backup and with Lincoln's OK, is different. That's what the 2 Nov indicator cleanup did.

### The scoring engine is parity-tested

`web/tests/scoring.parity.test.ts` pins the TypeScript engine against fixtures generated by the real Python. Any change to scoring maths must be its own commit, regenerate the fixtures, and record the before/after score delta for Lincoln. Prefer display-only additions that leave scoring untouched; that's how `getWindowContext` and the cadence flags were added.

### Don't invent data

Published figures differ by methodology: Australian household debt-to-GDP spans 108–120% across IMF, ABS and CEIC for the same quarter, crossing this project's own warning (110) and danger (120) thresholds. This project's series is the Bank for International Settlements' (BIS) total credit to households, `Q.AU.H.A.M.770.A`, which Trading Economics republishes. Never mix sources inside one series, and never fill a gap with a plausible-looking number. `supabase/backfill-indicator.sql` is the template.

## Decisions already made (don't relitigate)

- **Anderson cycle anchor: 2008.** Unified June 2026; puts 2026 at Year 18, Crash phase. The old Streamlit page used 2011.
- **Next.js over a static site**, for a live site.
- **Zero-valued readings are real values, not absences.** `locationScore` uses a presence check, matching `calculateRegionalDivergence`. The Python's `if x and x > n` idiom was a None-check, not a decision about zero.
- **Location Analysis was deferred, then rebuilt** as `/locations` once an August 2026 snapshot landed.
- **Streamlit is dropped.** Lincoln's decision, November 2026. Don't redeploy it: the page has no login, and its Data Management tab can add, edit and delete production data using the owner password. Its code stays in `legacy/` for the parity tests.
- **Design: frosted glass, per `web/DESIGN.md`.** Lincoln asked for it on 25 Dec 2026: dark, smooth and sleek, with no grain, on cool grey with vibrant colours. It replaced November's borderless system. Still no outlines on cards. `web/tests/design.test.ts` enforces the rules, so fix the design rather than the test.
- **Four tabs, not six pages** (Lincoln, 25 Dec 2026). Indicators became part of Home, and Audit became the health light.
- **The BTC flags stay.** Replacing them with one number per video was considered and declined in November 2026. It's known and accepted that the ±2 cap usually absorbs a single flag change.
- **BTC flip-flopping is fixed with a 2.5% buffer** (Dec 2026, backtested in the Changelog). A sliding scale was rejected because it changed what the signal said (Light buy mornings 58 → 20). Waiting for a second morning gave the same result a day later.
- **The BTC selling side waits for a bull market.** Lincoln buys and holds for now (Dec 2026). `/btc` says when the price is back above the 200-week average; design the selling side then, not before.
- **Every BTC level follows the 200-week average** (Lincoln, 27 Dec 2026). This settles the question raised on 12 Dec 2026, whether levels should follow their averages. They all move together, so they can't cross each other.
- **Only Cowen's own views count towards the BTC score** (Lincoln, 27 Dec 2026), not his guests'.

## Known open issues

- **The market score jumps on 1 January 2027.** `cyclePosition` counts whole calendar years, so the multiplier goes from ×0.9 to ×1.1 for 2027–2030. On unchanged data the score goes from about 43 (Hold) to 52.6 (Moderate Buy), labelled "Prime Opportunity Window". Lincoln chose to leave it for now (3 Nov 2026). The recommendation was to take the multiplier out of the score and keep `/cycle` as context. Raise it once more before the date.
- **"High confidence" overstates.** `calculateConfidenceInterval` only counts whether each indicator has a value, not how old it is. Fixing it changes the label, not the number.
- **Mortgage stress is still entered by hand.** `mortgage_stress_rate` (Roy Morgan's "At Risk" share, weight 15) has no feed. It was last brought up to date on 16 Dec 2026 (`0027`: October's figure). Where to get the next one is in `supabase/backfill-indicator.sql`, and the health light turns amber when a newer one should be out. Household debt, the second-highest weight, has had a feed since December 2026.
- **Quarterly indicators can never trend or register volatility.** The engine needs 2 readings in 3 months and 3 in 6 months; a quarterly cadence supplies 1 and 2. Backfilling can't fix this; only frequency-aware windows would, which is a scoring change. Pinned by a test in `window-context.test.ts`.
- **Monthly series drop out of the trend window for part of each month.** They're dated the first of the month, so on the 2nd the reading from three months ago falls outside the 3-month window, and it stays out until the next release arrives. On 2 Nov that took the share of the score that "can't show a trend" (in the health panel) from 22% to 70%. The score didn't move that day (43.02 either way), but a large move could be missed during those weeks. Month-aligned windows would fix it, which is a scoring change.
- **Location scores now use asking-price growth.** The thresholds (growth above 10% and so on) were set for sold prices, and asking prices move more smoothly. They haven't been retuned.
- **Days on market is manual and can go stale.** It counts toward the location score (+10 under 30 days, −5 over 60).
  - Refreshed on 14 Dec 2026 for the capitals (Cotality's monthly chart pack, three months to October: `0021`) and Wodonga (Hotspotting, November: `0022`).
  - The other six regional locations are still August 2026. HtAG, their source then, now charges for days on market.
  - Domain's free figures are a different measure (12-month average, 3-bed houses), so don't mix them in.
  - `sales_volume` is also manual, but it's display-only.
- **Location scores barely separate.** 6 of 11 scored 80 or more on 14 Dec 2026.
- **Auction clearance mixes sources.** Rows up to 11 Oct 2026 are Cotality finals; the feed's rows come from PropertyUpdate's weekly report, dated when it's published.
- **The BTC ladder has no selling side yet.** The top levels (9% and 21% above the average) and the "trim" and "take profit" wording predate the buy-and-hold decision above. `/btc` flags the cue to redesign them.
- **The BTC price isn't live.** It's one reading a day at about 6:01am Adelaide, from the n8n morning brief (that workflow isn't in this repo). `/btc` gives the time it was taken, and says at the top when no reading has arrived for two days. Logged prices were within 0.07% of CoinGecko on 3 and 4 Nov.
- **The two-point trend rule is blind on weekly series.** Auction clearance fell 17% over six readings and scored "stable". `getWindowContext` surfaces the contradiction without changing the score.
- **Three EMPIRICAL tests wait for sales records:** Market size, Capital growth and Acceleration. VIC, SA and NSW publish sales free; WA and QLD don't, so Perth, Albany and Brisbane can't have those three.
- **Checked projects go stale.** Each shows the date it was checked, which turns amber after six months. Nothing re-checks them.
