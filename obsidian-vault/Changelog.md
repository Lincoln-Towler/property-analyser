# Changelog

## December 2026 - Bitcoin score

### Only Cowen's own views count, and the price levels move by themselves (27 Dec, see [[Handoff 2026-12-27 (BTC levels and guests)]])
- **Why:** Lincoln asked for the Bitcoin score to be reviewed, then for both of the changes it suggested.
  - Cowen's channel also carries interviews, and his guests' views were moving the score. 15 of the 201 flag changes since 3 Nov came from guests, and on 27 Dec four of the 20 flags were on because of one.
  - The price levels were dollar figures set by hand, so they went stale as Bitcoin's 200-week average rose. On 12 Dec the level named after it had to be raised by 14%.
- **Guests no longer count.** Claude says who speaks in each video and what came from a guest, and the workflow leaves those changes out. Their videos still get a summary.
- **Every price level is now a percentage of the 200-week average.** The site's daily job works the average out, and the levels move with it once a week. There's nothing left to edit by hand, and because they all move together they can't cross.
- **The levels are named for where they sit,** such as "34% below average". Where each one came from is in its notes: tap a level to read them.
- **A flag that does nothing no longer takes a place.** On 27 Dec a new flag of size 0 pushed out a real one, and the signal went from Buy to Strong buy because of it.
- **The Cowen workflow runs at 5:30am** instead of 8:30, so the 6:00 brief has that morning's changes. For most videos that's a day sooner.
- **The flags were put back where Cowen's own videos left them:** five switched off and five back on. They went from −1.7 to −2.1, which counts as −2.0. At $49,224 that takes the score from 7.5, Strong buy, to 7.2, Buy.
- **The health check watches the levels too,** and warns if they haven't been worked out for a week. The old warning about levels drifting is gone, because they can't now.

**Checked:**
- Replayed over the 20 readings since 12 Dec, the signal wouldn't have changed at all. As it ran, it changed five times.
- The new levels alone would have scored all 20 the same. Replayed since April, with the flags held at −2, they give 6 changes of signal, where today's fixed levels give 8.
- In the database, on copies of the tables: 2,954 old and new answers matched with the levels standing still, and it refused every bad average it was given.
- The daily job was run on a computer with Coin Metrics' real prices and a stand-in database, once normally and once with the new average refused.
- Not tried yet: the new instructions to Claude on a real guest video. The next interview will be the first.

## December 2026 - The Cycle page's signs, made easier to follow

### The page says how many signs of a cycle's end are showing (27 Dec)
- **Why:** Lincoln found the page's indicators hard to understand. It showed fifteen readings but never said what they added up to. Its headline, "All nine have come off their highs", sounded like an alarm, yet at least seven of the nine have in 94% of months since 2012.
- **The answer comes first:** "8 of 14 signs of a cycle's end are showing. A year ago, one was showing."
- **Each sign has a light:** full and red when it's showing, half and amber when it's partly showing, off when it isn't.
- **They're in four steps, in the order they turned last time:** building slows, money gets tighter, metals and oil fall, land and jobs fall. The same four numbers are on the wave, where each step came last time.
- **Every sign reads the same way:** a light, a plain sentence ("Down 24% since Feb 2026") and its last ten years, coloured from where it turned. The names are plainer too: "Homes started" was "Dwellings commenced".
- **"Has it been this high before?"** Yes, around each of the last two cycle ends, in 1989–92 and 2008–09. But also in 1986–87, 2000–01, 2020 and 2022–24, so the page says a high count isn't proof of an end.
- **Ready for 1 January,** when the calendar rolls over to "A new cycle". The signs go by the figures, not the date, and the page now says so. The marker on the wave is red only in a correction.
- **No score change:** display only.

**The lines are this site's own choice,** not Anderson's or Patel's. Prices and building work show at 20% below their highest in ten years, for example. Only two are standard: a yield curve below zero, and the Sahm rule's half a point. "How the lights work" on the page lists them all, and `web/src/lib/sign-rules.ts` holds them.

**Checked:** the page at 12 widths from 320 to 1440 with every panel open in turn (228), 6,549 pieces of text for contrast (the faintest is 5.6 to 1, where 4.5 is needed), the keyboard, and by touch in the iPhone simulator's Safari. It was also drawn for three pretend days: 2 January 2027, one with the Reserve Bank offline and one with every source offline. The tests caught all 42 small faults planted in the rules and the wording. Not yet checked on a real iPhone.

## December 2026 - Next.js 16

### The tools that test the site are up to date too (25 Dec)
- **Why:** after the move to Next.js 16, five packages still had published security holes. They only run while the site is tested or built, so none of them reaches a visitor.
- **What:** Vitest, which runs the tests, went from 3.2.7 to 5.1.2 and brought Vite 8 with it. `source-map-js` took its fix. The security check, `npm audit`, now lists nothing.
- **Visitors get exactly the same site.** Every script, stylesheet and page came out identical, built with the old tools and then with the new.
- **The tests still catch mistakes.** The same 348 pass. With 62 small faults planted on purpose, one at a time, the old and new versions noticed exactly the same ones.

### The site runs on the newest Next.js, the framework it's built with (25 Dec)
- **Why:** version 15.5.20 has 17 published security holes, three of them rated critical, and 16.5.3 has none. Some may never have affected a read-only site like this one, but updating closes them all. React, which draws the pages, moved to 19.3 with it.
- **Pages no longer draw themselves twice.** When part of a page arrived late, version 15 could throw the page away and start again, so the cards slid in a second time. On a slow connection, about 1 visit in 60 to the Cycle page did it.
- **How we know:** pages were held back part-way on purpose, at every point they can be split. Version 15 drew them again in 97 of 936 loads, and version 16 in none of 1,090. In the iPhone simulator's Safari it was 4 of 60, then none of 60.
- **Nothing else looks different.** Every word, size, colour and position was compared, on all 15 pages and in every panel, at phone and computer width.
- **Heavier, but no slower.** A first visit to Home downloads 411 kB instead of 366, mostly because Next.js and React themselves have grown. On a slow 4G phone it still answers a tap about 0.2 seconds sooner.
- **Put back by hand:** tapping the tab you're already on goes back to the top. Version 16 stopped doing that by itself. It also downloaded the page on screen a second time in the background, and now it doesn't.
- **No score change:** 37.2 on both versions, and the daily job would save exactly the same figures.

**Checked:** the same 33 taps and addresses on both versions, at phone and computer size; tapping the tabs with no connection; the hourly refresh, including while the database is down; the error page; and by touch in the iPhone simulator's Safari, in the browser and from the home screen. On the live site after the merge, Home drew once on all 24 visits, where it used to draw twice on every one, and every page read the same as before. Not yet checked on a real iPhone.

## December 2026 - Frosted glass redesign

### A second look at the redesign, and everything it found fixed (25 Dec)
- **Why:** once the redesign was live, Lincoln asked for it to be reviewed and critiqued, then for all five findings to be fixed.
- **On an iPhone, the tab bar covered the four gauges** when Home opened. The score and its gauges now fit above it on every iPhone except the SE, which is too short.
- **Home says why the score moved.** The card names the biggest cause. In its panel, every change since July has a dot, and tapping one says what caused it.
- **Home's numbers add up.** A new card shows the whole run from a neutral 50 to today's score, with the two steps the tiles can't show: big swings in vacancy, and the land cycle.
- **The Cycle page draws each sign once,** as its real line on one shared timeline, in the order they topped. Nine of them used to appear twice.
- **Every line on the Locations graph can name itself.** Touch one and it lights up. On a phone, ten of the eleven had no name.
- **Smaller fixes:**
  - A score has the same colour wherever it appears.
  - The tabs' names stay readable when bright colours slide under them.
  - "Port-Adelaide" fits in Compare, and every card, row and gauge that opens a panel has an arrow.
  - The health panel explains why SQM's dates look ten days old.
  - The pages fit an iPhone set to show larger text.
  - There's an icon for browser tabs and the home screen.
- **A fault the review missed:** on the live site, Home drew itself twice on every visit, from the redesign until this. Vercel calls the page `/index` when it rebuilds it, so the server and the browser disagreed about which tab to light. A local build doesn't do that, so it only showed on the live site.
- **No score change:** display only.

**Checked:** every kind of page and every panel at 12 widths from 320 to 1440 (996 panels opened), the other ten locations' pages at two, 3,082 pieces of text for contrast, and by touch in the iPhone simulator's Safari, in the browser and from the home screen. Not yet checked on a real iPhone.

### The whole site rebuilt in frosted glass (25 Dec)
- **Why:** Lincoln asked for "nice graphs, minimal but useful look at first glance and clickable items to draw the more intricate details out", in frosted glass on grey with vibrant colours, and with nothing granular about it.
- **Four tabs instead of six pages:** Home, Locations, Cycle and Bitcoin, in a bar at the thumb on a phone. Indicators became part of Home. Audit became a small health light at the top of every page. Old links still work.
- **A look, then a tap.** Each page opens on a number, a word and a graph. Tapping almost anything opens a glass panel with the rest: how the score is made step by step, every indicator, every late-cycle sign, any two locations side by side, each Bitcoin level.
- **New graphs, drawn by the site itself.** The shading shows the gap between a reading and its target. Drag across one, or use the arrow keys, to read any point.
- **Shorter on a phone:** the Cycle page went from 12 screens to 4.4, and Bitcoin from 7.3 to 3.3.
- **Lighter:** each page sends about 120 kB of script instead of 250. The Recharts and Base UI libraries are gone.
- **No score change.** The scoring engine and its settings are untouched, and the parity tests still pass.

**What reads differently, on purpose:**
- **One rule for every status,** taken from the scoring engine: On target, Watch, Past warning, or Below target. Before, two pages could word the same reading differently.
- **The spread between locations** is now the gap between the scores on the page: 45 points, Perth's 90 less Sydney's 45. The old page said 50, from a different formula.
- **Dates and times** are Adelaide's.
- **Bitcoin** says at the top when its price is more than a day old, or when a level has drifted from the average it's named after.
- **The health light** turns amber when a hand-entered figure is due or a publisher is offline, as the ABS is until 4 Jan 2027, and red when an automation stops.
- **Readings saved twice:** 42, all from February's import. The old page said 64, because it counted SQM repeating the same figure from one week to the next.
- **The Sahm rule's gauge** turns red past its line of 0.5, the way an indicator does past its warning. It used to have no colour on purpose, so it couldn't pass for a second verdict beside the market's meter.
- **The count of daily scores saved is gone.** It was read from a list that stops at 180, so it would have been wrong from about 12 January. The date of the newest one is shown instead.

**Checked:** every page and every panel at seven widths from 360 to 1440, and in the iPhone simulator's Safari, which showed two faults Chrome didn't. 1,757 pieces of text measured for contrast there; the faintest is 5.3 to 1, where 4.5 is needed. Not yet checked on a real iPhone.

The rules, with the reasons, are in `web/DESIGN.md`.

## December 2026 - Late-cycle signs

### /cycle shows the ABS's signs from a saved copy while its website is offline (24 Dec)
- **Why:** the ABS took its whole website offline on 24 Dec 2026, until 9am AEDT on 4 Jan 2027, half an hour before parts A to D went live. Five signs had nothing to draw: dwelling approvals, dwellings commenced, land value, land's share and the Sahm rule.
- **What:** `web/src/lib/history/abs-saved-copy.json` holds those series as the site read them before the outage, from the ABS's own spreadsheets (downloaded 23 Dec), each with its file's address. When a live read comes back empty, `/cycle` draws the sign from the copy and says so under its source, with the date it was saved.
- **It retires itself:** each series is used only while it's no older than `/audit` allows the live file to be: approvals until 19 Jan 2027, the labour force until 4 Feb, building activity until 6 Feb and the balance sheets until 28 Dec 2027. Whenever the ABS can be read, the live figures win.
- **`/audit` still tells the truth:** it's given the live read, so the five ABS lines stay Late until the ABS is back.
- **No score change:** display only.

### /cycle shows the late-cycle signs: part D, the Sahm rule (24 Dec)
- **What:** an "Unemployment" group at the end of the late-cycle signs: a gauge of the Sahm rule, with a small chart of the reading since 1979 beside it.
  - **The rule:** the 3-month average unemployment rate less its lowest 3-month average of the previous 12 months. A rise of 0.5 points has marked US recessions.
  - **Now:** 0.65 in Nov 2026, at or above 0.5 since Oct 2026. Unemployment was 4.8%, up from 4.1% in Jan 2026.
  - **What it can't do, said on the gauge:** it confirms a downturn once it has started and doesn't predict one. In Australia it has also crossed 0.5 briefly with no downturn, in 1986, 1987, 2013 and 2014.
- **Where the figures come from:** the ABS's Labour Force, Table 1 (seasonally adjusted), a spreadsheet the site reads itself once a day. The reading is worked out on the site from today's revised figures, so it can differ from versions built from figures as first published.
- **Neutral by design:** the gauge has no traffic-light colours, so it can't read as a second verdict beside the dashboard's meter.
- **No score change:** display only. **`/audit`:** one new line, with the same limit as the score's unemployment rate.

### /cycle shows the late-cycle signs: part C, land (24 Dec)
- **What:** a "Land" group at the end of the late-cycle signs.
  - **Value of all land** in Australia, at 30 June each year since 1989: $11.4 trillion in 2026, up 9.0% on a year earlier. Each year's change sits underneath as thin bars, so the falls show: 1991–92 after the 1989 peak, 2009 after the 2008 top, and 2011–12 and 2019 between peaks.
  - **Land's share of home values:** households' land as a share of their land and dwellings. It was 74.4% in 2026, below its 75.0% high in 2022; last time it peaked at 68.9% in 2007.
- **Where the figures come from:** the ABS's national accounts (Tables 10 and 41), spreadsheets the site reads itself once a day. They're yearly and come out about five months after 30 June, so they confirm a peak late, and the page says so.
- **No score change:** display only. **`/audit`:** two new lines. Their limit is 575 days, since a yearly figure is up to about 18 months old just before the next one comes out.

### /cycle shows the late-cycle signs: part B, credit and rates (24 Dec)
- **What:** a "Credit and rates" group between Building and Commodities.
  - **Housing credit growth** since 1977, and investors' since 1991, from the RBA. Both join the order of tops, measured in points off their high since 2009.
  - **The yield curve** for Australia (the 10-year bond less 90-day bills, since 1969) and the US (the 10-year Treasury less the 2-year, since 1990), with inverted spells filled. Australia's has inverted far more often than it has peaked, and the hint says so.
  - **Interest rates:** 90-day bank bills since 1969, with the peaks near 1974, 1989 and 2008 marked. The cash rate target only starts in 1990, which is why this uses bills.
- **Where the figures come from:** the RBA's and the US Treasury's own CSV files, read by the site once a day, plus two histories saved in the repo (`web/src/lib/history/`) for the years those files don't reach. Nothing goes through n8n or the database.
- **Left out, and said on the page:** F1.1 shows bank bills as 0.00 for Nov 1969, between 5.60 and 5.65. It's a placeholder, not a rate, and drawn it made the yield curve spike.
- **Research note corrected:** Australia's curve also inverted in 1970–71 with no peak. The note had missed it.
- **No score change:** display only, as before. **`/audit`:** four new lines, one for each new file.

### /cycle shows the late-cycle signs: part A (24 Dec)
- **Why:** the cycle clock says where Anderson's 18-year cycle should be, but not what the market is doing. These are the signs he and Akhil Patel watch near a peak, each from its publisher's own figures. The research behind them, with every source, is `Research 2026-12-23 (Cycle leading indicators).md`.
- **What:** a "Late-cycle signs" section under the cycle clock.
  - **Order of tops:** when each sign topped last time (the US, 2005–08), beside how far each has come off its high since 2009.
  - **Building:** dwelling approvals since 1983 and dwellings commenced (new houses since 1955), both from the ABS, and the US builders' fund XHB from State Street.
  - **Commodities:** copper, gold, silver and Brent oil since 1960, from the World Bank's Pink Sheet.
- **Where the figures come from:** the site reads each publisher's spreadsheet itself, at most once a day. Nothing goes through n8n or the database, so there's nothing to import.
- **No score change:** it's display only. Nothing in the scoring code reads it, and a test keeps it that way.
- **`/audit`:** four new lines check that each publisher's file is still being read and is up to date.
- **Parts B, C and D** followed the same day, each its own PR (above).

## December 2026 - Household debt feed

### Household debt loads itself (23 Dec)
- **Why:** it's 18.5% of the market score, and it was entered by hand. By mid-December its newest reading was a year old.
- **What:** *Economic Indicators* now reads it each morning from the data service of the Bank for International Settlements (BIS). It's the same series as before. Each run saves the newest 8 quarters, so the BIS's small revisions come through.
- **`/audit`:** a late household debt reading now counts as a fault, like the other feeds, rather than a reminder to update it by hand.
- **No score change:** 37.17 with or without the feed's extra quarters. Only one falls inside the site's two-year window: March 2025, 112.5%.
- **Still by hand:** mortgage stress (Roy Morgan).
- **Not yet tried live:** the BIS's service was down on 23 Dec, so the new step was tested against its reply from 16 Dec. If it's still down when Lincoln imports, the step saves nothing and tries again the next morning.
- **Lincoln's step:** import the new *Economic Indicators.json* into n8n, as in `n8n/README.md`.

## December 2026 - Deploys

### One timed-out database read no longer fails a deploy (16 Dec)
- **What happened:** two Vercel deploys failed ten minutes apart, including the live one for the household debt update. The site stayed up on its previous version.
- **Why:** each time, one read from Supabase timed out (error 522) and the site gave up on the first try. The library that reads the database does retry, but not after that error.
- **Fix:** `web/src/lib/supabase.ts` makes it retry after a 522 as well, up to three times. Saves are never repeated.
- **If Supabase is really down,** the deploy still fails and the old version stays up.

## December 2026 - Household debt and mortgage stress

### Both brought up to date (16 Dec)
- **Why:** these are the two scored indicators entered by hand. Household debt is 18.5% of the market score, and its newest reading was a year old.
- **Household debt** (`0027`): 114.1% of GDP in March 2026 and 115.2% in June, from the 7 December release by the Bank for International Settlements (BIS).
  - The BIS had also revised two saved readings: September 2025 from 113.4 to 113.2, and December 2025 from 114.0 to 113.8.
  - All five readings now carry one BIS label. They had been labelled "ABS" and "BIS via Trading Economics", but it's the same BIS series throughout.
- **Mortgage stress** (`0027`): 30.9% in October 2026, down from 31.8% in September. Roy Morgan published it on 8 December.
- **No score change:** 37.2 before and after.
- **`/audit` reminders:** these two limits were too short as well, so the page would have asked for updates with nothing newer to enter. Mortgage stress goes from 75 days to 110, and household debt from 200 to 300.
- **Next figures:** Roy Morgan's for November should be out in January, and the BIS's for the September quarter on 15 March 2027.
- **Backup:** `economic_indicators_backup_20261216`, taken just before the change.

## December 2026 - Audit page

### "Needs a look" only when something is wrong (16 Dec)
- **Why:** `/audit` said the unemployment, building approvals and credit growth feeds "may have stopped" when they hadn't. October was the newest figure out for all three. It was the same false alarm seen on 18 November.
- **Cause:** every monthly figure shared one limit of 75 days, counted from the 1st of its month. The next figure can take longer than that to come out: up to 85 days for unemployment, 94 for credit growth and 102 for building approvals.
- **Fix:** each indicator has its own limit, which is its longest normal wait plus at least a week.
  - Unemployment 95 days, credit growth 105, building approvals 110, rental vacancy 90.
  - The waits come from ABS and RBA release dates since January 2023 and the dates of 15 SQM releases.
- **Auctions had the same problem.** With the old 14-day limit, the warning would have come back as early as 27 December.
  - The weekly report skips the odd weekend (Easter 2022, early October 2024, early August 2025), so its limit is now 21 days.
  - It also stops from mid-December to early February, so the last one before the break gets 65 days.
- A feed that really stops is still flagged, within about a month of the release it missed. Tests cover both sides.
- Display only: no scores, data or workflows changed.

## December 2026 - Days on market refresh

### Capitals and Wodonga updated (14 Dec)
- **Why:** days on market counts toward the location score, and every reading was from August.
- **Capitals** (`0021`): Cotality's monthly chart pack, November edition, median days on market over the three months to October. It's the same series as August's capital readings.
  - Sydney 42 → 46, Brisbane 28 → 41, Adelaide 24 → 37, Perth 18 → 28.
  - Brisbane and Adelaide are now over 30 days, so each loses the location score's +10: Brisbane 65 → 55, Adelaide 85 → 75.
- **Wodonga** (`0022`): 33 days in November, from Hotspotting (snapshot 30 Nov). Lincoln supplied it, and Wodonga's April reading came from Hotspotting too. It was 32 in August, so the score doesn't change.
- **The other six regional locations stay at August.**
  - HtAG, their August source, now charges for days on market.
  - PRD's next Tamworth report is due in early 2027.
  - Domain's free suburb pages measure something else (12-month average, 3-bed houses). Against August they jump both ways, so they'd move scores for no market reason.
- Rows were added, not changed: the August readings stay as history.

## December 2026 - BTC signal review

### Useful links on `/btc` (14 Dec)
- A "Useful links" section at the bottom of `/btc`, starting with a button to the Bitcoin Rainbow Chart (blockchaincenter.net). It opens in a new tab.
- **To add a link,** copy an entry in `web/src/lib/useful-links.ts` and change its name and address. A test checks each address starts with `https://`.

### `/btc` chart and "Why" redesign (14 Dec)
- **Bigger, coloured chart:** full width and taller (400px on a computer, 304px on a phone).
  - Each band of the ladder is tinted with the signal it gives at today's flags, from red (Sell) to green (Strong buy). The band that set the score is tinted more strongly.
  - Level lines take their band's colour. The labels are spread apart, so close levels ($57K, $55K and $54K; $42K and $40K) no longer overlap, on a phone too.
- **The averages show their values:** the 200-week average (lavender) and realized price (pink) have their own colours, with today's values in the legend and a dot where each line ends. The 200-week average is also labelled on the chart. The key-level markers use the same colours.
- **"Why" card:** full width, with two small graphics.
  - The first shows where the price sits in its band, and the range the band holds in. Support and resistance sit under it.
  - The second shows how the score is made: band score, what the flags took off, and the score.
- **A wrong note fixed:** since the 13 Dec reading, "Why" had said the signal "reads Strong buy at every price". That note was meant only for when the flags swamp the price and every band gives the same signal. It now shows only then.
- **Two colour tokens added** (`avg`, `realized`), both readable as text on a card and a tile. Measurements are in `web/DESIGN.md`.
- Display only: no scores, data or workflows changed. Lincoln chose this design from a mockup and asked for no meter on this page.

### Backtest and fixes (11–12 Dec, see [[Handoff 2026-12-12 (BTC review)]])

**How the backtest was done**
- Daily prices and realized price came from Coin Metrics community data.
- Every scheduled morning in `btc_signal_log` was replayed: 201 mornings, 20 Apr to 11 Dec.
- Two things were compared:
  - what each signal said against where the price went 30 and 90 days later
  - how often the signal flipped

**What it found**
- **Before the ±2 cap (3 Nov):** the flags pinned the score at 1.0 (Sell) for 164 mornings, at prices from $60.7K to $87.3K.
- **Replayed under today's rules:**
  - Light buy mornings averaged $63.2K, and every one of them was higher 90 days later (median +23.9%).
  - Sell mornings were followed by a median −20.6% over 90 days.
- **Flip-flopping:** after 3 Nov the signal changed 12 times in 37 mornings, 9 of them around $60K on moves as small as 0.6%.

**Fixes**
- **2.5% band buffer:** a band changes only once the price is 2.5% past a level (`btc_band_for_price`, migration `0019`).
  - Over the whole log that gives 11 changes instead of 25, with none undone within a week (11 before).
  - Since 3 Nov: 4 changes instead of 12.
  - The Python and SQL replays matched exactly.
- **Trial runs:** the 43 rows with made-up round prices are marked `is_test` and left out of `/btc`. None were deleted.
  - `preview_btc_signal(price)` answers without logging.
  - `get_btc_signal(price)` keeps its signature, so the n8n brief needs no change.
- **`/btc` shows Coin Metrics' live 200-week average and realized price:**
  - on the chart and in the key levels, display only
  - a "Band holds" range
  - a warning when a 200-week-average level has drifted more than 5% (the $60K level was 14% below the average, which prompted the redraw below)
- **Selling side deferred:** Lincoln buys and holds for now. When the price is back above the 200-week average, `/btc` says it's time to design the selling side.
- **Ladder redraw (`0020`, with Lincoln's OK):**
  - The 200-week-average levels moved: $60K to $68.5K and $69K to $72K, and $65K was dropped.
  - The $42K label's maths was fixed.
  - Today's signal didn't change.
  - At today's price the drift warning should return around August 2027. The projection is in the handoff note.

## December 2026 - Location pages

### Projects for the other ten (14 Dec)
- **What:** every location page now lists checked infrastructure projects: 42 for the other ten (`0026`), on top of Wodonga's eight.
- **Each one was checked on its owner's page or a government page**, and links there. Leads came from searches and state budget papers, never from Hotspotting.
- **Capital cities list only their largest projects** within 35 km, such as Sydney Metro West, Cross River Rail, Perth's new Women and Babies Hospital and Adelaide's T2D.
- **Port Adelaide's list holds the projects around the Port.** The city-wide ones are on Adelaide's list, and the Osborne submarine yard is on both.
- **A value shows only where the owner publishes one figure for the whole project.** Sydney Metro West's cost is published as a range ($27–29b), so it has none, and the page's total says "where a value is published".
- **All ten now pass Infrastructure**, each with at least one project committed or being built within 35 km. The checklist sits beside the score, so no score changes.
- **Left out:** projects whose site or status couldn't be confirmed, and two that are more than 35 km away (Western Sydney Airport, the Hills of Gold wind farm). The list is in `0026`'s header.
- **No deploy needed:** the rows went straight into the database (applied 14 Dec), and the pages pick them up when their cache refreshes.

### n8n loads the figures for all 11 (14 Dec)
- **What:** two n8n workflows now fill `location_facts` for all 11 locations, so nothing is loaded by hand any more. Projects still are: they're checked against their owners.
  - **Location Data (SQM)**, every Monday, also fetches each location's listings page and saves SQM's history: one asking price a month since 2009, and homes for sale by how long they've been listed.
  - **Location Facts (ABS, DEWR)**, new, on the 1st of each month: the ABS's population, migration, building approvals and Census industries, and DEWR's quarterly unemployment and labour force.
- **Capital cities** get the ABS's figures for the whole city (Greater Sydney, Greater Brisbane, Greater Perth, Greater Adelaide), the same area as SQM's city figures. DEWR covers council areas only, so they have no unemployment figures. Their pages name the city instead of "Council area", and the Increasing employment test says why it waits.
- **Port Adelaide** uses the City of Port Adelaide Enfield (45890).
- **DEWR's file moves every quarter**, so the workflow reads its address from DEWR's page. DEWR's site blocks n8n's usual user agent, so the fetches name themselves.
- **Monthly, not quarterly:** DEWR and the ABS publish on dates that move (DEWR's next is "December 2026 or January 2027"), so a monthly look picks each release up within a month.
- **Checked against Wodonga:** a dry run of the workflows' own code against the live sources gave Wodonga's 1,504 rows, identical to the database in every date, value and source. All 11 load: 15,796 rows.
- **`/audit`** has a line for each feed. The SQM history is late after 21 days; the ABS and DEWR line after 250 days without a new DEWR quarter, since DEWR publishes 3 to 4 months after a quarter ends.
- **Increasing employment now asks whether unemployment fell.** It used to count people in work as the labour force less the unemployed, but DEWR says employment shouldn't be worked out from its figures. Lincoln chose the new test on 14 Dec: the unemployment rate lower than in the same quarter a year earlier. The page's "People in work" row now shows the unemployment rate instead. Wodonga still passes (5.6% to 4.3%).
- **Imported and run on 14 Dec:** all 11 locations loaded, 15,796 rows, the same as the dry run.

### A page for each location, with Wodonga in full (14 Dec)
- **Where:** tap a location's name on `/locations`. Each of the 11 has its own page, such as `/locations/wodonga-vic`.
- **On every page:**
  - **Market now:** the score, its rank (ties share a place) and a sentence on rentals, price growth and homes for sale.
  - **How the score is made:** the same four readings and rules as before, as a bar and a row each, with what the next band up would give. No score changes.
  - **Long-term checklist:** Hotspotting's nine EMPIRICAL tests, named word for word at Lincoln's request and run on our own data. It sits beside the score and doesn't change it. Market size, Capital growth and Acceleration wait for state sales records.
- **Wodonga only, for now:**
  - asking prices since 2009, with the worst fall (11.7%, February to October 2019)
  - homes for sale by how long they've been listed
  - people, jobs, industries and building approvals
  - eight projects, each checked against its owner
  - Its checklist: 6 pass, 3 wait for sales records.
- **Two new tables** (`0023`): `location_facts` holds Wodonga's 1,504 figures from SQM, the ABS and DEWR (`0024`). `location_projects` holds its eight projects (`0025`). Both are read-only to the public.
- **Projects came from their owners, not from Hotspotting**, whose list was used as leads. Hydrogen Park Murray Valley, which Hotspotting lists at $10bn, was cancelled in June 2026. Two leads were left out: "The Quarter" (no trace of it anywhere) and a Junction Place hotel (trade press only).
- **Still to do:** the other ten locations' figures and projects, and loading them with n8n. See [[Handoff 2026-12-14 (Location deep-dive)]].

## November 2026 - Data pipelines, BTC review loop, UI rework

### Borderless design and the meter (18 Nov)
- **New look:** the borderless system from WeatherApp. Surfaces are separated by tone, with no outlines, dividers, shadows or gradients. The rules and measurements are in `web/DESIGN.md`, and `web/tests/design.test.ts` checks them.
- **Lessons from *Ban the AI Look*:** each page has one standout (the dashboard meter, the BTC verdict, the audit health chip). Other statuses are coloured text, not chips. Explanations are tap-to-read popovers built on Base UI, because hover tooltips never show on a phone. Specialist libraries (toasts, drawers, command palette, animated numbers) were skipped, since a read-only site has no use for them yet.
- **The meter is back, redesigned:** a half dial with the signal bands lit, a needle that sweeps to the score, a 30-day trail, and the distance to the next band either way.
- **Readability:** the red used for warnings was too dark on open rows (4.13:1), so it's slightly lighter now (4.67:1). The cycle phases use equal columns on desktop, and the score chart's "Moderate buy" label no longer clips.

### Data pipelines (2 Nov, see [[Data Pipelines Handoff 2026-11-02]])
- **Diagnosis:** only the cash rate was still updating. The credit branch requested an RBA page that usually isn't published yet, and its 404 stopped every later branch. Several parsers and URLs were outdated, and the cash-rate "Update row" node was overwriting the unemployment row.
- **Economic Indicators workflow fixed:** new ABS API host, correct series (seasonally adjusted unemployment, housing credit), cash-rate parser, credit-page fallback, isolated failures, range checks; "Update row" nodes removed.
- **Data backfilled and cleaned** after a full backup (migration `0007`): ~45 sourced rows, official figures aligned, every series dated first-of-period with one point per period.
- **Location data:** new SQM workflow replaces Hotspotting for vacancy, yield, growth and asking price on all 11 locations.
- **BTC:** `btc_video_analysis` and `btc_flag_suggestions` tables with approve-to-apply, supersede and 20-flag-limit triggers; `get_btc_signal` caps the flags' combined effect at ±2 (migrations `0008`–`0010`). First review cycle: 11 suggestions applied, 8 rejected.
- **Repo:** workflow source, tests and importable JSON committed under `n8n/`; `CLAUDE.md` added for future Claude sessions.

### Cash rate and price chart (4 Nov)
- **Data review:** the Cowen automation ran on 3 and 4 Nov and applied four flag changes with no failures. Every fed indicator except the cash rate matched its official source, using a dry run of the workflow's own parsers. BTC prices were within 0.07% of CoinGecko.
- **Cash rate:** the RBA moved to 4.85% on 4 Nov, and the Monday-only feed wouldn't have seen it until 9 Nov. Added by hand (`0017`), with the RBA as its source.
- **Score now counts real rate changes only:** repeated readings made the trend read "stable" a week after a rise. The engine is unchanged; `prepareSeries` gives it the changes only. Score: 43.02 before, 41.04 with 4.85% and a rising trend, holding until about 30 Dec, when the 30 Sep decision leaves the 3-month window.
- **Indicators feed runs daily:** new figures arrive within a day (needs a re-import).
- **`/locations` chart:** now plots SQM asking prices only. It had joined them to older sold medians, which drew moves that never happened (Sydney "+39%").

### Close-out (2 Nov, see [[Handoff 2026-11-02 (close-out)]])
- **No more approvals:** BTC flag changes apply as soon as the workflow saves them (migration `0014`). `btc_flag_suggestions` stays as the log. When 20 flags are active, the stalest retires to make room.
- **Website can't change anything:** the public key and signed-up users lost every write permission (migration `0015`). Tested by attempting writes with the public key; all were refused. The `/admin` and approval-screen plans are dropped.
- **BTC flags 36 → 19:** applied the 13 waiting suggestions and retired 12 duplicates or stale flags (`0012`). The raw total went from −6.7 to −3.4, which still caps at −2, so scores didn't move.
- **Price bands 16 → 14 (`0013`):** a price below every band now gets the deepest band's score instead of reading SELL; the $38K and $39K rows merged; $57K and $42K put in order; three labels refreshed.
- **Site:** `/btc` shows Cowen summaries and recent flag changes; `/audit` has an automation health panel; Locations calls its price an asking price and shows older readings' dates.
- **Legacy rows stay:** the plan to delete odd `property_data` rows was dropped, as it contradicted the rule against deleting anomalies.
- **Repo:** Streamlit and its files moved to `legacy/`, which stops the old deployed app; missing migration records added; docs brought up to date.

### Site UI rework (PR #26)
- Mobile nav no longer scrolls the page sideways; active page highlighted.
- Charts use real time axes, straight or stepped lines, shaded target zones and correctly labelled warning lines.
- Dashboard: gauge marker, zoned score history, coloured pillars, tile sparklines, commentary columns. Indicators grouped by pillar.
- BTC page: price against key levels, price ladder, flags grouped by category. Locations, Audit and Cycle tidied; contradictory cycle advice fixed.
## August 2026 - Data quality sweep + Location Analysis

### `/locations` — Location Analysis rebuilt
- Deferred during the rebuild because `property_data` was stale; revived once an Aug 2026 snapshot landed for all locations
- Regional divergence summary, all-locations ranked table, head-to-head comparison (two selectors, metric table, dual median-price chart, recommendation)
- `locationScore()` ported from `calculate_location_score()`; `sales_volume` declares no winner (readings mix geographic scope and period)

### Outlier audit — 31 findings, zero deletions
- Adversarial review **rejected every proposed deletion**. Several accusations were wrong: Brisbane's −30.93% growth was called impossible by comparing two non-overlapping windows; Sydney's 19.83% vacancy sits inside the project's own plausibility band and comes from a sub-market sample (sales_volume 13, DOM 106)
- Standing rule recorded in `CLAUDE.md`: **surface anomalies, never delete them**
- `lib/property-audit.ts` + `/audit` section: readings to verify, duplicate snapshots, metrics missing from the newest snapshot
- Only data touched all month: the four n8n scraper zeros deleted in July

### Scoring honesty (no score changes)
- `getWindowContext` — the two-point trend rule called auction clearance "stable" while it fell 17.2% over 6 readings (5 of 5 consecutive declines). The contradiction is now shown on `/indicators`; scoring and the parity suite untouched
- **Weight at risk** on `/audit`: ~43% of the score rides on indicators that cannot move; `household_debt_gdp` alone is 18.5% off one 404-day-old reading
- **Cadence flags**: quarterly indicators can *never* satisfy a 3-month trend or 6-month volatility window — proven by test, so `/audit` no longer implies a backfill would help
- Zero-valued readings now count as real values in `locationScore`, matching `calculateRegionalDivergence` (the Python's `if x and x > n` was a None-check, not a decision about zero)

### Data-layer fixes
- Building-approvals annualisation no longer emits partial-window points (a widening window alone drew a fake uptrend)
- `getSiteData` now records query errors: a denied read (RLS) and an empty table looked identical, so `/locations` could report "no data" when the query had actually failed
- Migration `0006`: plausibility guard — hard CHECK on manual entry, skip-trigger on the n8n feed
- Household debt series identified as **ABS 5232.0** (113.x family, not IMF 108–112 or CEIC 119–120); no figures inserted, `supabase/backfill-indicator.sql` records which family to use

### `CLAUDE.md` added
Project context for future sessions: deployment flow, the never-delete-data rule, parity discipline, decisions already made, open issues.

## June/July 2026 - Rebuild Phase 1 (Next.js)

### Rebuild kickoff — engine port + public site
Decisions locked: cycle anchor **2008** everywhere, **Next.js** (live site), property_data kept but Location Analysis deferred. See [[Rebuild Proposal]].

- **`supabase/migrations/`** created (apply in order; manual pg_dump first):
  - `0001` history dedupe + `UNIQUE(date, indicator_name)` + `is_known_indicator()` CHECK on both tables
  - `0002` combined view recreated as SECURITY INVOKER with deterministic tiebreaker (owned by migrations, not app code)
  - `0003` `market_score_history` table (daily score snapshots)
  - `0004` RLS everywhere — anon read-only on 4 public tables, deny-all elsewhere (pre-flight: verify n8n credential first)
- **`web/`** — Next.js 15 App Router + Tailwind 4 + Recharts:
  - `src/lib/scoring/` — pure-TS port of v2/v3 engine, Anderson tracker, auto-commentary, UI helpers. Bug-for-bug (unreachable danger/crisis elif branches preserved; v3 seeds from rounded base score) so numbers match the old app exactly
  - **24/24 golden-master parity tests** — fixtures generated by running the real Python functions against synthetic SQLite scenarios (baseline, perfect storm, crisis, supply squeeze, oversupply, sparse-like-production, regions, empty)
  - Pages: `/` (score+gauge+pillars+tiles+commentary+sparkline), `/indicators` (config-driven cards, honest single-point handling), `/cycle` (2008 anchor → Year 18/Crash in 2026), `/audit` (freshness flags >90d)
  - `/api/snapshot` + Vercel Cron (daily 21:00 UTC) writes score history — the signal-over-time series the old app never had
  - One data query per page render instead of ~40; ISR revalidate hourly
- **`.github/workflows/web-ci.yml`** — vitest + typecheck + build on every web/ change
- Anderson consequence of the 2008 anchor: tracker now reads **Year 18 — Crash/Correction** (was Year 15/Winner's Curse under 2011)
- Not yet: admin data entry (Supabase Studio in the interim), migrations not applied, Vercel not deployed

### Mortgage stress graphing fix (22df685)
- Registered psycopg2 DEC2FLOAT caster: the combined view's NUMERIC column returned Decimals that Plotly can't serialise — history-fed indicators (mortgage stress especially) now chart correctly in the legacy app
- `pd.to_numeric` + re-sort guard on the trend chart

## April 2026 - Claude Code Session

### Score Data Audit (e4ceb4f)
- Added **Score Data Audit** expander to Ultimate Analysis page
- Shows row counts from current table, history table, and combined view
- Per-indicator breakdown: latest value, date, score, trend data points, volatility stats
- Source breakdown showing how many rows come from current vs history per indicator

### Combined View Fix - DROP before CREATE (47ccc6b)
- PostgreSQL `CREATE OR REPLACE VIEW` cannot drop columns from an existing view
- Changed to `DROP VIEW IF EXISTS` then `CREATE VIEW` to handle column schema changes
- Fixed error: "cannot drop columns from view"

### Combined View Fix - Missing Source Column (3c57561)
- Root cause found: `economic_indicators_history` has no `source` column
- View creation was failing silently, falling back to current-table-only
- This is why graphs were only showing current data, not historical
- Now dynamically inspects history table columns before building SQL
- Fixed `get_indicator_data()` using SQLite date syntax on PostgreSQL
- View creation errors now surface via `st.warning()` instead of silent catch

### Combined View Improvements (36457e0)
- Replaced `UNION` with `UNION ALL` + `ROW_NUMBER` deduplication
- Current table data takes priority over history when same `(date, indicator_name)` exists
- Added SQLite support for the combined view (was PostgreSQL-only)
- Fixed global view cache to re-check for history table each call
- Included `source` column in the combined view

### UndefinedColumn Fix (5e2617d)
- Simplified combined view to 3 columns (`date`, `indicator_name`, `value`)
- View/Edit Data tab now uses base table directly (needs `id` and `source` for CRUD)
- Export report handles missing `source` column gracefully

### History Table Integration Attempts (4bf19f7, 176f780, edb2593, ffc0ca0)
- Series of fixes to integrate `economic_indicators_history` table
- Progressed through: inline subquery -> CREATE VIEW -> column mapping -> dynamic inspection
- Each iteration addressed a new `UndefinedColumn` error variant

### Data Management Updates (64ab712)
- Added leading indicator CSV imports to Data Management tab
- Added delete functionality for all leading indicator data types
- CSV Import tab now supports 6 data types
- View/Edit Data tab now supports 10 data types

### Code Simplification (c46f5e2)
- Extracted 3 helper functions: `get_ph()`, `db_upsert()`, `csv_import_section()`
- Eliminated 9 repeated placeholder detections, 5 paired pg/sqlite blocks, 4 CSV import workflows
- Net reduction: -106 lines

### Leading Indicators Implementation (b4085af area)
- Built 5 new modules: Infrastructure Tracker, Migration Monitor, Jobs Growth Tracker, Supply/Demand Analyzer, Suburb Scorer
- Created 5 new database tables
- Added navigation entry and full UI with tabs
- Created 4 CSV template files
- Added scoring functions for each module (0-10 scale, 0-50 composite)

### Score Calculation Fix (earlier)
- Fixed v3 score using already cycle-adjusted score from v2
- Now extracts true pre-cycle `base_score` from v2 breakdown
- Applies volatility penalty, then cycle multiplier, in correct order

## Pre-Claude Code

Initial development via GitHub web editor:
- Core dashboard with economic indicators, property data, market commentary
- Market score v1/v2/v3 calculation pipeline
- Location comparison and Anderson Cycle Tracker
- Streamlit Cloud deployment with Supabase integration

## Related Notes

- [[Property Analyser - Architecture]]
- [[Score Calculation Pipeline]]
- [[Economic Indicators Integration]]
- [[Leading Indicators Modules]]
