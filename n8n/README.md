# n8n workflows

The data feeds that fill Supabase. They run on Lincoln's self-hosted n8n (TrueNAS),
not in this repo, so this folder is the source of truth and history for them.

| File in `workflows/` | Schedule (Adelaide) | Writes to |
|---|---|---|
| `Economic Indicators.json` | Daily 7:00am | `economic_indicators_history` |
| `Location Data (SQM).json` | Mondays 7:15am | `property_data`, `location_facts` |
| `Location Facts (ABS, DEWR).json` | 1st of each month, 7:30am | `location_facts` |
| `Cowen Videos - BTC Flag Suggestions.json` | Daily 5:30am | `btc_video_analysis`, `btc_flag_suggestions` |

## Editing a workflow

Don't hand-edit the JSON in `workflows/`. It's generated.

1. Edit the Code-node scripts in `src/code/*.js` (or the node layout in `src/build_*.py`).
2. Run the tests (Node 22, no dependencies):
   ```bash
   cd n8n/src
   node test.js                # Economic Indicators
   node test_locations.js      # Location Data
   node test_location_facts.js # the location_facts steps in both location workflows
   node test_btc.js            # Cowen videos -> BTC flag suggestions
   ```
3. Rebuild the importable JSON (Python 3, no dependencies):
   ```bash
   python3 build.py                # -> workflows/Economic Indicators.json (starts from original.json)
   python3 build_locations.py      # -> workflows/Location Data (SQM).json
   python3 build_location_facts.py # -> workflows/Location Facts (ABS, DEWR).json
   python3 build_btc.py            # -> workflows/Cowen Videos - BTC Flag Suggestions.json
   ```
4. Lincoln imports it in n8n: open the workflow, select all and delete, then
   **… → Import from File…**, re-select credentials if prompted, then **Save** and
   **Publish** (top right). In n8n 2, a change only runs on schedule once it's published.

## The location pages' figures (`location_facts`)

Two workflows fill `location_facts`, the long-run figures behind each `/locations/[slug]` page, for all 11 locations:

- **Location Data (SQM)**, every Monday. Its bottom row saves SQM's history: one asking price a month since 2009, and homes for sale by how long they've been listed at each month's end. During the current month, each Monday adds that week's asking price as a row of its own; the page reads each month's last.
- **Location Facts (ABS, DEWR)**, on the 1st of each month:
  - **ABS:** population, net migration, building approvals and the Census industry mix. Towns are read for their council area. Capital cities are read for the whole city (the ABS's Greater Capital City area, such as Greater Sydney), because SQM's city figures cover the whole city too.
  - **DEWR's Small Area Labour Markets:** unemployment and the labour force, each quarter. DEWR covers council areas only, so the four capital cities have none.
  - The schedule is monthly, though DEWR publishes quarterly and the ABS yearly, because their release dates move. DEWR's next is due "December 2026 or January 2027", so a monthly look picks each one up within a month. A run that finds nothing new changes nothing.

How they work:
- Every run sends each location's whole history, one save per location. Rows upsert on `(location, metric_name, detail, as_of)`, so a rerun only refreshes values. The ABS and DEWR revise earlier figures, and DEWR asks for its latest release to be used for every period.
- Nothing is ever deleted, and gaps aren't filled. A source that fails skips that location's figures from it; the step's `missing` says why.
- **DEWR's file moves every quarter**, so *Find newest DEWR file* reads its address from [DEWR's page](https://www.dewr.gov.au/employment-research/resources/salm-smoothed-lga-datafiles-asgs-2025). If DEWR moves the page itself, the site's health check shows the ABS and DEWR line as late.
- **User agent:** DEWR's site drops requests whose user agent says "axios" (the library behind n8n's HTTP step), and the ABS refuses requests with none. So the ABS and DEWR fetches send `Mozilla/5.0 (property-analyser feed)`.
- `location_facts` dates each figure at the end of its period (the month's or quarter's last day, 30 June for a financial year, Census night), not the first day like the rule below. See `supabase/migrations/0023_location_pages_tables.sql`.
- **The locations** are listed once, in `src/code/locations.js`, and both workflows use it: SQM's query, the ABS area and DEWR's code. Port Adelaide is in the City of Port Adelaide Enfield (45890).
- The site's health check (the light at the top of every page) has a line for each: *Location pages: SQM history* is late after 21 days without a new week; *Location pages: ABS and DEWR* after 250 days without a new DEWR quarter.

**Try them without n8n.** This fetches the same public sources, runs the exact code inside the built workflow files, and prints what would be saved. It writes nothing:

```bash
cd n8n/src
node dry_run_location_facts.js "Wodonga VIC"
node ../../supabase/loaders/location_facts.mjs "Wodonga VIC" --summary   # the hand loader, for comparison
```

### Importing them (Lincoln)

1. **Location Data (SQM):** open it in n8n, select all and delete, then **… → Import from File…** and pick `n8n/workflows/Location Data (SQM).json`. Check both Supabase steps show the *Supabase account* credential, then **Save** and **Publish**. It should now have a second row of steps, *Build location facts (SQM)* → *Save to location_facts*, and its *Locations* step gives 44 items. If those steps are missing, it's an older copy of the file.
2. **Location Facts (ABS, DEWR)** is new: **Create Workflow**, then **… → Import from File…** and pick `n8n/workflows/Location Facts (ABS, DEWR).json`. Check *Save to location_facts* shows the *Supabase account* credential, then **Save** and **Publish**, which turns its schedule on.
3. **Load everything now** rather than waiting for the schedules: open each workflow and click **Execute workflow**. The SQM one takes about a minute (44 pages, 1.5 seconds apart), the ABS and DEWR one about 20 seconds.
4. **Check:** in each run, the *Save to location_facts* step should show 11 items. Then `/locations/sydney-nsw` should show Sydney's asking prices and homes for sale, and the site's health check (the light at the top of every page) should list both *Location pages* lines as on schedule. The site refreshes within the hour.

## BTC flag changes apply automatically

There's no approval step. *Save flag changes* inserts rows into `btc_flag_suggestions`, and a database trigger applies each one as it's saved, so that table is now the log of what changed and why. Supabase enforces the limits: ±0.5 per flag, ±2 on the score overall, and at most 20 active flags (when full, the stalest retires).

**Only Cowen's own views count** (since December 2026). His channel also carries interviews, panels and conference talks, and the transcripts have no speaker labels. So Claude has to say who speaks in the video (`who_speaks`), and whether each change rests on something a guest said (`from_guest`). *Prepare rows* drops the guests' ones, and every change from a video Cowen isn't in. Those videos still get a summary.

**A flag that does nothing never takes a place.** A new flag with no size, or one Claude wants switched off, is left out, and a flag taken down to 0 is retired. On 27 December 2026 a flag of size 0 took one of the 20 places and pushed out a real one.

It runs at 5:30am because the morning brief reads the flags at 6:00. A run takes about a minute.

## Household debt (BIS)

Added in December 2026. *Economic Indicators* has a ninth row: *Fetch household debt (BIS)* → *Parse household debt* → *Save household debt*.

- It reads the Bank for International Settlements' total credit to households (`Q.AU.H.A.M.770.A`, % of GDP) from the BIS's data service, as CSV. No key is needed.
- Each run saves the newest 8 quarters, so the BIS's small revisions come through. A new quarter comes out each March, June, September and December, 5 to 6 months after it ends.
- The five quarters entered by hand on 16 Dec 2026 (June 2025 to June 2026) take priority over the feed's copies of the same quarters. They're the same figures, so only a later revision to one of those five won't show.
- If the BIS's service is down, the step saves nothing and the next morning's run tries again. It was down on 23 Dec 2026, when this was built.

### Importing it (Lincoln)

1. Open *Economic Indicators* in n8n, select all and delete, then **… → Import from File…** and pick `n8n/workflows/Economic Indicators.json`. Check *Save household debt* shows the *Supabase account* credential, then **Save** and **Publish**.
2. Click **Execute workflow**. *Save household debt* should show 8 items. If it shows none, open *Fetch household debt (BIS)*:
   - An error in its output (a 503 status, for example) means the BIS's service was down. The next morning's run will try again.
   - If it has the BIS's figures instead, *Parse household debt* turned them down. Its reason, starting "Household debt skipped:", is in the editor's **Logs** panel, not in the step itself. Ask Claude to look.
3. Household debt on the site's Home page should then have an extra, earlier reading: March 2025, 112.5%. Tap its tile to see it. The site refreshes within the hour.

## Credentials (in n8n only, never in this repo)

- **Supabase account**: Supabase API credential (service role). Used by every Supabase step and links automatically on import.
- **Supadata**: Header Auth, header name `x-api-key`. Used by *Get transcript (Supadata)*. Must be re-selected after import.
- **Anthropic**: Claude API key. Used by *Ask Claude*. Must be re-selected after import.

This repo is public, so never commit keys, tokens or exported credentials.

## Rules every workflow follows

- Every fetch and save step uses **On Error: Continue**, and parsers return nothing when the data looks wrong (range checks). One broken source skips that figure; it doesn't stop the run.
- Supabase saves are upserts (`?on_conflict=...`) with the HTTP node's **Response Format left on Autodetect**. Forcing JSON crashes on Supabase's empty 201 reply.
- Monthly and quarterly values are dated the first day of the period (Sep 2026 → `2026-09-01`, Q2 → `2026-06-01`).
