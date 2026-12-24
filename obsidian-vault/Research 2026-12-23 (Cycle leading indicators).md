# Research 2026-12-23 (Cycle leading indicators)

*Written 23 Dec 2026. This is research and a design proposal only. Nothing on the site, in the database or in n8n has changed. **Lincoln picks which parts to build (end of Part 2) before any code is written.***

**The question.** Which signs do Phillip J. Anderson and Akhil Patel use to judge where we are in the 18-year land cycle, and whether the peak is near? How did each sign behave before past peaks? Is there free data with enough history to chart it? Australian data is preferred, and ideally n8n or the site can fetch it without a key. And how could `/cycle` show it without changing the market score?

**How to read this note.**
- **Sources.** Every claim has one. Numbers in square brackets point to the list at the end, and data figures name the file and series they came from.
- ***(our calc)*** marks a figure worked out here from an official file. The method is given so anyone can check it.
- **Our own words.** Anderson's newsletter (*Property Sharemarket Economics*) is paid and wasn't read. His and Patel's ideas are summarised from public sources. Nothing is copied from the newsletter, and no charts are reproduced.
- **Settled, and not revisited here:**
  - the cycle anchor is 2008, which makes 2026 Year 18, the Crash phase;
  - the score's jump on 1 Jan 2027 is known.
- **When.** Data was downloaded on 23 Dec 2026. The ABS data API is offline until about 9am AEDT on 4 Jan 2027, so ABS figures come from the spreadsheets on the ABS website, which still work.

## Short version

- **The signs the theory watches** (our summary of [1]–[10]).
  - Land prices and bank credit drive the cycle.
  - Late in the cycle, builders' shares and building approvals turn down first, and credit growth peaks.
  - Interest rates rise into the top, and the yield curve flattens or inverts.
  - Commodity prices top out late, often after shares.
  - Rising unemployment confirms the downturn once it has begun.
  - Record-breaking towers are a famous sign too, but the evidence for them is weak [12].
- **The last peak, in the US.** Anderson says end-of-cycle events start in the US [2]. There, the tops came in this order:
  - builders' shares in Jul 2005 [13];
  - permits in Sep 2005 and housing starts in Jan 2006 [16];
  - house prices in Jul 2006 [17];
  - the S&P 500 in Oct 2007 [7];
  - gold and silver in Mar 2008, copper in Apr 2008 and oil in Jul 2008 [15].

  Commodities came **last**, five to nine months after shares.
- **Where the signs stand now.** These are facts only, to 22 Dec 2026; the full table is in Part 1.
  - US builders' shares are 24% below their Oct 2024 high.
  - Australian dwelling approvals are a quarter below their 2017 record.
  - Housing credit growth peaked at 7.5% in Apr–Jul 2026 and is falling.
  - The RBA raised its cash rate target through 2026.
  - The Australian and US yield curves have both flattened. Neither has inverted.
  - Gold, silver and copper set records in 2026 and have fallen since.
  - Land values were still rising at 30 June 2026.
  - Our Australian Sahm-rule reading passed 0.5 in Oct 2026.
- **Proposal.** A display-only "Late-cycle signs" section on `/cycle`:
  - a crafted "order of tops" chart comparing 2005–08 with this cycle;
  - long-run charts with past peaks shaded;
  - a Sahm-rule gauge.

  Data comes keylessly from the RBA, ABS, World Bank and State Street, and nothing feeds the score. It is split into four parts, **A–D**, for Lincoln to choose from.

---

## Part 1 — Research

### Where the ideas come from

| Source | What it is | How far to trust it |
|---|---|---|
| Anderson, *The Secret Life of Real Estate and Banking* (2008), via Mason Gaffney's review [1] | The book behind the site's model | Good for what Anderson claims; the reviewer is sympathetic but notes loose ends |
| Anderson on Optuma's blog, Mar 2020 [2] | His public article on the mid-cycle | Primary, public |
| Patel, *The Secret Wealth Advantage* (2023), via Optuma's review [3] and a Progress.org summary [4] | Patel's book | Secondary summaries; the book itself wasn't read |
| Patel interviewed by Catherine Cashmore, Fat Tail Daily, Aug 2023 [5]; Patel in MoneyWeek, Jul 2021 [6] | Patel's own views in public | Primary, public |
| Cashmore, *The Land Cycle: Australia*, Prosper Australia, May 2026 [7] | A 62-page paper applying the cycle to Australia, citing the older research | The most thorough Australian source; written by an advocate |
| Fat Tail Daily: Cashmore, Mar and Sep 2023 [8][9]; Greg Canavan, Oct 2024 [10] | Newsletter articles | Shows what the camp says, not evidence |
| MoneyWeek, Dominic Frisby, Apr 2022 [11] | A sympathetic but sceptical check against UK prices | Commentary |
| Barr, Mizrach & Mundra (2015), *Applied Economics* [12] | A peer-reviewed test of the skyscraper index | Strong |
| floydm-wiki.pages.dev [20] | An unofficial wiki written by an AI from the paid newsletter's archive | **Low.** Used only as a lead; nothing from it is treated as fact |

**The theory in brief (our words).**
- **Land and credit.** Land is fixed in supply, so as an economy grows, more of the gain ends up in land prices. Banks lend against land, which lifts prices, which supports more lending [1][6].
- **The shape.** The upswing lasts about 14 years with a pause in the middle. Anderson dates the mid-cycle events to 1961, 1981, 2001 and 2020, and says land prices don't fall in them [2].
- **The end.** The last two years of the upswing are the speculative "winner's curse" [5][8]. About four years of bust follow [6].
- **What peaks when.** Anderson's book says land prices peak before construction does, and construction peaks before the recession [1].
- **Where it starts.** End-of-cycle events begin in the US, and each US cycle since 1800 has been bigger than the last [2].

### The signs, one at a time

#### 1. Builders' shares

- **What it signals.**
  - Patel expects shares to reach new highs late in the cycle, led by construction, building and banking stocks [5].
  - Cashmore expects banks, construction and materials to do well in the last phase [8].
  - So a warning is builders' shares turning down while the wider market still rises.
  - The unofficial wiki says Anderson expects builders to peak first, then copper, gold, silver and oil, then the share market [20]. That is unverified.
- **Before past peaks.**
  - The S&P Homebuilding Select Industry Index closed at a record on 20 Jul 2005. It didn't close higher until 5 Oct 2020, more than 15 years later [13].
  - That top came a year before US house prices peaked (Jul 2006 [17]) and more than two years before the S&P 500 did (Oct 2007 [7, PDF p.55]).
  - XHB, State Street's homebuilders fund, has NAV history from 3 Feb 2006, when it stood at $51.12. By 6 Mar 2009 it was $8.24, 84% lower [14] *(our calc)*.
- **This cycle.** XHB's highest NAV was $125.49 on 18 Oct 2024. It was $94.80 on 22 Dec 2026, 24.5% lower [14] *(our calc)*.
- **Free data.**
  - State Street publishes XHB's full daily NAV history as a keyless spreadsheet [14]. It is US-only, and it's the only builders' series found with a keyless download.
  - No keyless source of ASX share prices was found. Yahoo's chart API refused with "too many requests", Stooq now shows a bot check, and the iShares ITB download returned a web page.
  - The wiki says Anderson watches James Hardie (ASX: JHX) [20]. That is unverified, and there's no feed for it anyway.
- **For the page: yes**, from XHB, clearly labelled as US.

#### 2. Building approvals and starts

- **What it signals.**
  - Building follows land prices up. Once values pass what it costs to build, a building boom starts, the new supply raises vacancies, and prices fall. This was Roy Wenzlick's 1936 model [7, PDF p.33].
  - Earlier studies found building turns before the wider economy does. Riggleman compared business and building cycles from 1830 to 1937, and Warren & Pearson found falls in brick output came before crashes [7, PDF pp.36, 39].
  - LaPoint & Cortes (2023) studied a century of US data. They found sharp surges then drops in building permits are among the most reliable warnings of financial turmoil [7, PDF p.42].
  - Anderson says construction peaks after land prices but before the recession [1].
- **Before past peaks, US.** Permits peaked in Sep 2005 at an annual rate of 2.26 million, and starts in Jan 2006 at 2.27 million [16] *(our calc)*. Both came before house prices (Jul 2006) and shares (Oct 2007).
- **Before past peaks, Australia** [21][22] *(our calc)*.
  - **Ahead of the 1974 and 1989–90 busts:** new houses commenced (quarterly since 1955) peaked in the Jun quarter of 1973 and the Dec quarter of 1988.
  - **Ahead of 2008, much earlier:** houses commenced peaked in the Sep quarter of 2002, total approvals in Oct 2002 and private-house approvals in Jun 2003. That was four or five years before the 2008 peak, near the time Sydney's prices peaked in 2004 [7, PDF p.55].
  - **Total approvals' main peaks:** Aug 1988, May 1994, Oct 2002, Nov 2017 (23,238, the record) and Mar 2021.
- **This cycle** *(our calc)*.
  - **Total approvals** (seasonally adjusted): 17,336 in Oct 2026, 25% below the Nov 2017 record.
  - **Private-house approvals:** 10,070 in Oct 2026, 30% below their Mar 2021 record of 14,356.
  - **Dwellings commenced** (all types, seasonally adjusted): 52,201 in the Jun quarter of 2026, 22% below the Jun quarter 2021 record of 66,817.
- **Free data.**
  - **ABS spreadsheets, both keyless** [21][22]:
    - Building Approvals Table 6, monthly from Jul 1983;
    - Building Activity Table 33, quarterly, with new houses from 1955.

    Their links change with every release. A feed would read the current link from the "latest release" page, as the DEWR feed does.
  - **On the site now:** the latest approvals figure loads daily from the ABS API, but only the newest month.
  - **No keyless current US source:**
    - the Census spreadsheets found end in Dec 2023;
    - the Census API now needs a key;
    - FRED didn't respond from this Mac.
- **For the page: yes**, Australian approvals and commencements.

#### 3. Credit growth

- **What it signals.**
  - In Anderson's account, bank credit and land prices feed each other: they grow together and shrink together [1].
  - Warren & Pearson found bank lending followed building with a lag of about three years [7, PDF p.40].
  - Cashmore describes Australian lending standards loosening in the early-to-mid 2000s, with low-doc and interest-only loans [7, PDF p.55].
- **Before past peaks** [23] *(our calc)*.
  - Housing credit growth (over 12 months) peaked at 23.2% in May 1989, 21.7% in Aug 1994 and 21.9% in Mar 2004.
  - Investor housing credit growth peaked at 31.3% in Feb 2004.
  - So in the 2000s, credit growth peaked four years before the 2008 top, as building did.
- **This cycle** [23] *(our calc)*.
  - **Housing credit growth:** peaked at 7.5% in Apr–Jul 2026, below the 8.0% of Apr 2022, and fell to 6.4% by Nov 2026.
  - **Investor credit growth:** reached 10.4% in Jun 2026, its highest since Apr 2015 (10.8%), and fell to 7.5% by Nov 2026.
- **Free data.** RBA table D1, a keyless CSV: monthly from Aug 1977, with investor lending from Jan 1991 [23]. The site's own credit-growth indicator scrapes a different RBA page, so the two should stay separate series.
- **For the page: yes.** It's the sign most central to the theory.

#### 4. Interest rates rising into the top

- **What it signals.**
  - Patel expects rates to keep rising through the last two years [5].
  - Cashmore finds every Australian cycle since the war ended with aggressive tightening [7, PDF p.57]:
    - early 1970s: rates nearly doubled;
    - late 1980s: mortgage rates reached 17%;
    - 2000s: the cash rate rose to 6.75% by late 2007 [7, PDF p.56] and 7.25% by 2008 [7, PDF p.15].
  - In the US, the Fed raised rates from 1% in 2004 to 5.25% by 2006 [7, PDF p.15].
- **This cycle.** The monthly average of the RBA cash rate target was 3.60% from Oct 2025 to Jan 2026. It was 4.35% by Jun 2026 and 4.83% in Nov 2026 [24] *(our calc)*.
- **Free data.** RBA F1.1, a keyless CSV [24]. The cash rate target only starts in Aug 1990, so for the 1974 and 1989 peaks the chart would use 90-day bank bills, a single series from Jun 1969 in the same table. The site already shows the cash rate.
- **For the page: yes**, as a chart of rates going into past peaks, beside the existing figure.

#### 5. The yield curve

- **What it signals.** Patel says the curve inverts before the downturn, while other signs still look good [5]. "Inverted" means long-term rates are below short-term ones.
- **Before past peaks, US** [25] *(our calc)*.
  - **10-year below 2-year:**
    - first on 27 Dec 2005;
    - on 163 of 250 trading days in 2006;
    - last on 5 Jun 2007.
  - **10-year below 3-month:** from 17 Jan 2006 to 27 Aug 2007.
  - All of that came before the Oct 2007 share peak.
- **Before past peaks, Australia** [24][26] *(our calc)*. The spread is the 10-year bond yield minus the 90-day bank bill rate.
  - It was negative in Sep 1973–Dec 1974, Jun 1988–Aug 1990 and Sep 2004–Oct 2008, so it was inverted at each of the last three peaks.
  - But it also inverted in 1970–71, 1977–78, 1980–83, 1985–87, 2000–01, 2011–12 and 2023–24, with no land-cycle peak, and for a month or two in other years. In Australia it raises many false alarms. *(1970–71 added on 24 Dec, found while building the page.)*
- **This cycle** *(our calc)*. Neither curve is inverted.
  - **Australia:** the spread fell from +0.80 points in Feb 2026 to +0.06 in Nov 2026, so the curve is nearly flat.
  - **US 10-year minus 2-year:** fell from +0.68 (Jan 2026 average) to +0.17 on 22 Dec 2026.
  - **US 10-year minus 3-month:** +0.57 on 22 Dec 2026.
- **Free data.** All three are keyless:
  - RBA F2.1, a CSV with the 10-year yield from 2013, plus the RBA's historical spreadsheet for 1969–2013 [26];
  - F1.1 for bank bills [24];
  - the US Treasury's daily CSVs, one per year [25].
- **For the page: yes**, with the false alarms shown honestly.

#### 6. Commodities: copper, gold, silver, oil

- **What it signals.**
  - Warren & Pearson (1937) ranked basic commodity prices as the most important business indicator and the building cycle second [7, PDF p.39].
  - Construction drives demand for metals. Cashmore infers from this that building materials such as copper reach new highs before a land-cycle collapse [7, PDF p.40].
  - Canavan writes that commodity prices are expected to peak with the land cycle [10].
  - The unofficial wiki puts copper, gold, silver and oil after builders in the order of tops [20]. That is unverified.
- **Before past peaks.** World Bank monthly averages, in US$ [15] *(our calc)*:
  - **1973–74:** oil (Brent) Jan 1974, silver Feb 1974, copper Apr 1974, gold Dec 1974.
  - **Around the 1981 mid-cycle:** oil Nov 1979, gold and silver Jan 1980, copper Feb 1980. Big commodity tops have also come in the **middle** of the cycle [2], not only at the end.
  - **1987–90:** silver May 1987, gold Dec 1987, copper Dec 1988, oil Oct 1990 (the Gulf War).
  - **2008:** gold, silver and iron ore Mar 2008, copper Apr 2008, oil Jul 2008 ($133.90, its record). All came **after** the S&P 500's Oct 2007 peak [7, PDF p.55]. The RBA's commodity price index (in US$) peaked in Jul 2008 [27].
- **This cycle** [15][27] *(our calc)*.
  - **Record monthly averages:** silver $92.10 an ounce in Jan 2026, gold $5,020 in Feb 2026, copper $14,508 a tonne in Oct 2026.
  - **Oil:** Brent averaged $125.00 a barrel in Oct 2026, its highest since 2008.
  - **By Nov 2026:**
    - copper $13,109 (−9.6%)
    - gold $3,821 (−23.9%)
    - silver $47.40 (−48.5%)
    - Brent $95.30 (−23.8%)
  - **RBA index:** its base-metals index (in US$) set a record of 138.8 in May 2026 and was 119.8 in Dec 2026.
- **The order doesn't match the claim.** In 2008, gold and silver topped first, then copper, then oil. This cycle it was silver, then gold, then copper and oil together. Neither matches the claimed order of copper before gold [20].
- **Free data.** Both keyless:
  - the World Bank "Pink Sheet", a spreadsheet of monthly prices since 1960 [15]. Its link changes monthly, so a feed would read the current one from the World Bank's commodity page;
  - RBA I2, a CSV, monthly since Jul 1982 [27].
- **For the page: yes.** Commodity tops are a late sign, so they belong at the end of the order of tops.

#### 7. Land values

- **What it signals.** This is the heart of the theory: land prices peak first and drive everything else [1]. Patel notes that only the US and UK have long, continuous records of land prices [4].
- **Australia** *(our calc)*.
  - **Value of all land** (at 30 June each year, current prices) [28]:
    - $672 billion in 1989, rising to $3,371 billion in 2008;
    - down 2.6% in 2009, to $3,284 billion;
    - also down in 1991–92, 2011–12 and 2019;
    - $11,397 billion in 2026, up 9.0% on 2025.
  - **Land's share** of households' land and dwellings together [29]:
    - 57.8% in 1989 and 68.9% in 2007;
    - a high of 75.0% in 2022;
    - 74.4% in 2026.
- **Limits.** The figures are yearly and come out about five months after 30 June, so this series would confirm a land peak a year or more late.
- **Free data.** ABS 5204.0 Tables 10 and 41, keyless spreadsheets, yearly from 1989 [28][29].
- **For the page: yes, as context.** It's the slow-moving backdrop, not an early warning.

#### 8. House prices: the US goes first

- **What it signals.** Cashmore says US prices peak before Australia's, in 2006 against 2008 and in 1989 against about 1990 [8]. She also says Australia's 2008 stimulus pushed its own peak out to 2010 [9].
- **Before past peaks.** The Case-Shiller US National index peaked in Jul 2006 [17].
- **This cycle** [18].
  - The index set a new peak in Jun 2022 and fell 5.0% to Jan 2023.
  - By Aug 2026 it was 9.3% above the 2022 peak, and up 2.1% on a year earlier.
  - After inflation, though, prices have been lower than a year earlier for 15 months running.
- **Free data.** None that is keyless. S&P's files refuse scripts (403), and FRED didn't respond from this Mac. Australian prices are already on the site.
- **For the page: no.** Kept here for context.

#### 9. Unemployment: the Sahm rule

- **What it signals.** Rising unemployment confirms that a downturn has begun. It doesn't warn of a peak ahead.
  - **The rule.** Take the 3-month average of the unemployment rate. Subtract the lowest 3-month average of the previous 12 months. A rise of 0.5 points or more has marked US recessions; the rule was built on US data [31].
  - **Cashmore's use.** She shows Cameron Murray's real-time Australian version and says its spikes line up with the cycle's mid-points and ends [7, PDF pp.57–58].
- **Australia** [30] *(our calc)*. This uses ABS Labour Force Table 1, seasonally adjusted.
  - **Past signals:** the reading was 0.5 or more in 1982–83, 1990–93, 2001–02, 2009–10 and 2020–21.
  - **False signals:** brief ones in 1986, 1987, 2013 and 2014.
  - **Now:** 0.60 in Oct 2026 and 0.65 in Nov 2026. Unemployment was 4.83% in Nov, up from 4.08% in Jan 2026.
  - **A caveat:** our figures use today's revised data, while Murray's real-time version uses data as first published, so the two can differ.
- **Free data.** ABS 6202.0 Table 1, a keyless spreadsheet, monthly from Feb 1978 [30]. The site's own unemployment history shouldn't be used for this, so the sources stay separate.
- **For the page: yes**, as a gauge labelled "Confirms a downturn once it has started; doesn't predict one."

#### 10. Tallest buildings

- **What it signals.** Patel expects the world's tallest buildings to be nearing completion late in the cycle [5]. The idea comes from Andrew Lawrence, a Barclays economist, whose "Skyscraper Index" lines up the world's tallest buildings with financial crises [12].
- **The evidence** [12]. Barr, Mizrach & Mundra tested every record-breaking building since 1890 against the US business cycle:
  - announcements came anywhere from 41 months before a peak to 45 months after one;
  - the gap between an opening and the next low ranged from 1 to 54 months, with no pattern;
  - height didn't help predict output.

  Their conclusion: record-breakers can't be used to time the cycle.
- **Now.** Work on Jeddah Tower restarted in 2025. It aims to be the first building over 1,000 m and to finish in 2028, and it had passed half of the Burj Khalifa's 828 m by Aug 2026 [19].
- **For the page: no.** The evidence is weak, and there's no feed, so it would need updating by hand.

#### 11. Others mentioned, not researched further

The unofficial wiki lists more signs it says come from the newsletter: margin debt, a rush of share floats, fund managers' cash dropping below 4%, and market breadth [20]. They're unverified, US-centred, and have no free Australian series, so they're left out.

### The order of tops, cycle by cycle

**United States, 2005–08**, the clearest case:

| Date | Sign | Source |
|---|---|---|
| 20 Jul 2005 | Homebuilder shares (S&P Homebuilding Select Industry Index) top | [13] |
| Sep 2005 | Building permits peak | [16] *(our calc)* |
| 27 Dec 2005 | Yield curve first inverts (10-year below 2-year) | [25] *(our calc)* |
| Jan 2006 | Housing starts peak | [16] *(our calc)* |
| Jul 2006 | House prices (Case-Shiller National) peak | [17] |
| Oct 2007 | S&P 500 peaks | [7, PDF p.55] |
| Mar 2008 | Gold and silver peak | [15] *(our calc)* |
| Apr 2008 | Copper peaks | [15] *(our calc)* |
| Jul 2008 | Oil (Brent) peaks | [15] *(our calc)* |

**Australia, 2000s.** Building and credit peaked early. The curve stayed inverted for four years. Land values fell only in 2009.

| Date | Sign | Source |
|---|---|---|
| Sep qtr 2002 | New houses commenced peak | [22] *(our calc)* |
| Oct 2002 | Dwelling approvals peak | [21] *(our calc)* |
| Jun 2003 | Private-house approvals peak | [21] *(our calc)* |
| Feb 2004 | Investor credit growth peaks (31.3%) | [23] *(our calc)* |
| Mar 2004 | Housing credit growth peaks (21.9%) | [23] *(our calc)* |
| Sep 2004 – Oct 2008 | Yield curve inverted | [24][26] *(our calc)* |
| late 2007 – 2008 | Cash rate raised to 6.75%, then 7.25% | [7, PDF pp.15, 56] |
| Mar – Jul 2008 | Gold, silver, copper, oil peak | [15] *(our calc)* |
| 30 Jun 2009 | Land value 2.6% below a year earlier | [28] *(our calc)* |

**Australia, 1980s.** Approvals and the yield curve turned in 1988, ahead of the 1990 bust. The ABS land series starts only in 1989.

| Date | Sign | Source |
|---|---|---|
| Dec 1987 | Gold peaks | [15] *(our calc)* |
| Jun 1988 – Aug 1990 | Yield curve inverted | [24][26] *(our calc)* |
| Aug 1988 | Dwelling approvals peak | [21] *(our calc)* |
| Dec qtr 1988 | New houses commenced peak | [22] *(our calc)* |
| Dec 1988 | Copper peaks | [15] *(our calc)* |
| May 1989 | Housing credit growth peaks (23.2%) | [23] *(our calc)* |
| Oct 1990 | Oil peaks (the Gulf War) | [15] *(our calc)* |
| 1991–92 | Land value falls | [28] *(our calc)* |

**1970s.** New houses commenced peaked in the Jun quarter of 1973 [22]. The yield curve was inverted from Sep 1973 to Dec 1974 [24][26]. Oil topped in Jan 1974, silver in Feb, copper in Apr and gold in Dec 1974 [15] *(all our calc)*.

**What this shows.** Building and credit turn first, and commodities last. But the lead times vary a lot: in Australia, building led by about a year in the 1980s and by four or five years in the 2000s. It's an order, not a timetable.

### Where each sign stands now

"High" means the highest reading since Jan 2009, after the last bust. All figures are *our calc* from the sources named.

| Sign | High since 2009 | Latest | Change |
|---|---|---|---|
| US builders' shares (XHB NAV) [14] | $125.49, 18 Oct 2024 | $94.80, 22 Dec 2026 | −24.5% |
| Dwelling approvals, total, SA [21] | 23,238, Nov 2017 | 17,336, Oct 2026 | −25.4% |
| Private-house approvals, SA [21] | 14,356, Mar 2021 | 10,070, Oct 2026 | −29.9% |
| Dwellings commenced, total, SA [22] | 66,817, Jun qtr 2021 | 52,201, Jun qtr 2026 | −21.9% |
| Housing credit growth, 12 months [23] | 8.2%, Mar 2010 (7.5% in Apr–Jul 2026) | 6.4%, Nov 2026 | falling since Jul |
| Investor credit growth, 12 months [23] | 10.8%, Apr 2015 (10.4% in Jun 2026) | 7.5%, Nov 2026 | falling since Jun |
| Cash rate target, monthly average [24] | — | 3.60% in Jan 2026 → 4.83% in Nov 2026 | rising |
| Yield curve, Australia (10-year minus 90-day bills) [24][26] | — | +0.80 in Feb 2026 → +0.06 in Nov 2026 | flatter, not inverted |
| Yield curve, US (10-year minus 2-year) [25] | — | +0.68 in Jan 2026 → +0.17 on 22 Dec 2026 | flatter, not inverted |
| Copper, US$/t [15] | 14,508, Oct 2026 (record) | 13,109, Nov 2026 | −9.6% |
| Gold, US$/oz [15] | 5,020, Feb 2026 (record) | 3,821, Nov 2026 | −23.9% |
| Silver, US$/oz [15] | 92.10, Jan 2026 (record) | 47.40, Nov 2026 | −48.5% |
| Oil (Brent), US$/bbl [15] | 125.00, Oct 2026 | 95.30, Nov 2026 | −23.8% |
| RBA commodity index, US$ [27] | 155.8, Apr 2022 (record) | 111.1, Dec 2026 | −28.7% |
| RBA base-metals index, US$ [27] | 138.8, May 2026 (record) | 119.8, Dec 2026 | −13.7% |
| Land value, Australia [28] | $11,397b, 30 Jun 2026 (record) | +9.0% in the year to Jun 2026 | still rising |
| Land's share of household property [29] | 75.0%, 2022 | 74.4%, 2026 | slightly lower |
| Sahm-rule reading, Australia [30] | — | 0.60 in Oct 2026, 0.65 in Nov 2026 | above 0.5 |

### What the evidence does and doesn't support

- **The order of tops held in the US in 2005–08, and roughly in Australia.** Building and credit turned first; commodities turned last.
- **The lead times vary too much to time a peak.** Australian building and credit led by one year in the 1980s and by four to five in the 2000s.
- **Commodity tops alone don't mark the end.** Big ones also came around the 1981 mid-cycle, and in 2008 they came after shares had already turned.
- **Australia's yield curve raises many false alarms.** The US 10-year minus 2-year did better in 2005–07.
- **The skyscraper index fails when tested** [12].
- **The Sahm rule confirms rather than warns,** and in Australia it has given brief false signals.
- **The theory itself is contested.**
  - Frisby rates it a useful but imperfect guide [11].
  - Gaffney, a supporter, points out loose ends in Anderson's book [1].
  - Fat Tail itself says the Australian rhythm is only clear after the 1950s [9].
  - Patel accepts that it sits outside mainstream economics [4].

  So the page should present these signs as context, not as signals to act on.
- **The sources' own timing claims, for completeness.** These don't change the site's count, which stays as decided.
  - In 2020, Anderson expected the boom in 2021–26 [2].
  - In 2021, Patel put the peak around 2026 [6].
  - In 2026, Cashmore counted Australia's upswing from 2012 and put the land-value peak in late 2026, with recession into 2028 [7, PDF p.58].

  The signs above don't depend on any of these counts. That's what makes them useful next to the site's own.

---

## Part 2 — Proposed design for `/cycle`

### Ground rules

- **Display only.**
  - The new section reads its own data and never feeds `web/src/lib/scoring/`.
  - The market score, the cycle count and the 1 Jan 2027 jump are unchanged.
  - A test checks this (see "Keeping the score unchanged").
- **Facts, not forecasts.**
  - Each sign shows what its data says, with the date and the source, for example "24% below its Oct 2024 high".
  - Nothing says "sell" or "the peak is in".
- **Real data or nothing.**
  - If a source is down, its row says so ("ABS unavailable") and draws no chart.
  - No gaps are filled, and no sources are mixed within a series.
- **The borderless system from `web/DESIGN.md`.**
  - Tone separates surfaces, and rows are used rather than tiles.
  - No borders, shadows or gradients.
  - Sentence case and tabular numerals throughout.
- **Charts match the location pages' long-run charts.**
  - No axis lines, and a 7% white grid.
  - Past peaks are zones filled at 8%, named in the gutter.
  - The main line is in accent, with a dot and label where it ends.
- **One verdict per page.** The phase stays the page's only solid status colour. The new section uses lines, dots and text in accent and ink, never status fills.
- **Nothing gets plainer.** No existing card is removed or simplified.

### Where it goes

The page keeps its current order:
1. the header;
2. the "Year X of 18.6" card and phase bar;
3. the phases;
4. warning signs;
5. what to watch;
6. Anderson's view.

The new section, **"Late-cycle signs"**, goes straight after the phases, so the theory's clock sits next to the evidence. It opens with one sentence: *"Signs that Anderson and Patel say show a cycle's end is near. Shown for context; they don't change the market score."* An InfoTip carries the caveats from Part 1.

### A. "Order of tops" (the centrepiece)

A crafted timeline in one card, in two halves.

- **Last time, 2005–08.**
  - **Layout:** a time strip from 2005 to 2008, with one row per sign in the order of the US table above.
  - **Each row:** the sign's name in the left gutter and a dot at the month it topped, labelled ("Jul 2005").
  - **The cascade:** a faint diagonal guide runs through the dots, so the order reads at a glance. A caption sums it up: *"Builders topped three years before oil."*
  - **No upkeep:** these are fixed historical dates with sources, so they never need updating.
- **This cycle.** The same kind of rows for every sign with a feed: US builders (XHB), approvals, commencements, housing credit growth, investor credit growth, gold, silver, copper and oil.
  - **The marks:** a dot at each sign's highest point since 2009 and a ring at today, joined by a thin line.
  - **On the right:** how far below its high it is now, in tabular numerals ("−24%"). A sign within 2% of its high says "at its high".
- **Phone and desktop.** On a phone the halves stack. On desktop they sit side by side, each with its own row labels, since the two lists of signs differ.
- **Colour.** The past cycle is in muted ink, this cycle in accent, and the ring in ink. No status colours.

### B. Long-run charts, one row per sign

Each row has:
- the sign's name and one line on what it means;
- the latest value and date, large, in tabular numerals;
- a long-run chart with past peaks shaded (1974, 1989, 2008);
- a source line with a link;
- an InfoTip, "What happened last time".

Grouped like this:
1. **Building**
   - dwelling approvals, monthly since 1983;
   - dwellings commenced, quarterly, with houses since 1955;
   - US builders' shares (XHB), since 2006.
2. **Credit and rates**
   - housing credit growth, with investor credit growth as a second line;
   - the yield curve, with inverted spells filled below zero: Australia since 1969 and the US 10-year minus 2-year beside it;
   - interest rates going into past peaks: 90-day bank bills since 1969, as the cash rate target only starts in 1990.
3. **Commodities**
   - copper, gold, silver and Brent as four small charts since 1960, each with its record marked;
   - the RBA commodity index can be a fifth, if wanted.
4. **Land**
   - land value since 1989, with each year's change as thin bars underneath;
   - land's share of household property.

### C. Sahm-rule gauge

- **The gauge.** A half-circle from 0 to 1.5 points, with the 0.5 line marked and the needle at the latest reading ("0.65, Nov 2026").
- **Beside it.** A small chart of the reading since 1979, with the 0.5 line drawn across it, so past signals and false alarms both show.
- **The label.** *"Confirms a downturn once it has started; doesn't predict one."*
- **Colour.** The arc is neutral, with no traffic-light colours, so it can't read as a second verdict.

### How the data would load

Two options. Both are automatic and keyless, and neither touches the score.

**Option 1 — the site fetches it (recommended).** This is how the BTC page's live indicators work (`web/src/lib/btc-indicators.ts`).
- **How it runs.**
  - A new `web/src/lib/cycle-signs.ts` fetches each source on the server at most once a day, with an 8-second timeout.
  - It turns each file into monthly points for the page.
  - The files are small: 44–776 KB each.
  - Where a link changes with each release (the ABS, the World Bank), it first reads the current link from the source's own page, as the DEWR feed does.
  - It sends the same user agent as the n8n feeds, because the ABS refuses requests without one.
- **What it needs.**
  - **A reader for .xlsx spreadsheets.** About 80 lines using Node's built-in unzip (`zlib`), rather than a new library. That's my preference; Lincoln's call.
  - **A choice about Australian bond yields before 2013.** The RBA's 1969–2013 history exists only as an old-style .xls file. It's a closed, historical table, so it could be converted once into a small JSON file in the repo, with its source noted. Or the Australian yield curve could simply start in 2013. Lincoln's call.
- **Pros.**
  - No database change, migration or n8n import.
  - Every chart always shows the full official history.
- **Cons.**
  - If a source changes its file layout, that row shows "unavailable" until the code is fixed.
  - `/audit` would need its own line for these sources in `web/src/lib/feed-health.ts`, since the site has to say when a source stops.

**Option 2 — an n8n feed into Supabase.** This is how the location facts work.
- **How it runs.**
  - A new `cycle_signs` table that the public can read but only n8n can write, set up like `location_facts` in migration `0023`.
  - A monthly workflow built from `n8n/src/` fills it, with history loaded once from the same files.
  - `/audit` gets a freshness line per sign.
- **Pros.**
  - It matches how most of the site works.
  - It keeps history even if a source disappears.
- **Cons.**
  - It needs a migration (a backup first, and Lincoln's OK) and a workflow import by Lincoln.
  - Supabase's 1,000-row page limit applies. Monthly values keep each sign to about 800 rows at most, so one request per sign is enough.

**Recommendation: Option 1.** This is display-only data, like the BTC indicators, and it shares no tables with the score. Lincoln has nothing to do but merge. Option 2 stays available if a source turns out to be flaky.

### Keeping the score unchanged

- The new code lives outside `web/src/lib/scoring/`, and nothing in `scoring/` imports it.
- Nothing new is written to `economic_indicators_history`. Its CHECK constraint only allows the 12 known names anyway.
- A test checks two things:
  - nothing in `scoring/` imports `cycle-signs`;
  - the score from a fixed set of inputs is the same before and after.

### Left out, and why

- **Tallest buildings:** weak evidence [12], no feed.
- **US permits, starts and house prices:** no keyless current source. The Census API needs a key, S&P refuses scripts, and FRED didn't respond from this Mac. Their 2005–08 dates still appear in part A as fixed history.
- **ASX builders' shares** such as James Hardie: no keyless price source found.
- **The BIS credit-to-GDP gap:** the BIS service is down until January. Worth a look later.
- **Share-market indices:** no keyless source found, and not among the signs Lincoln asked for.

### Choices for Lincoln

Each part is one small PR on a `claude/…` branch, in this order:

- **A — Order of tops, building and commodities.** The core of what was asked: builders, building activity, and copper, gold, silver and oil topping out. It includes the spreadsheet reader the other parts reuse.
- **B — Credit and rates.** Housing and investor credit growth, both yield curves, and interest rates going into past peaks.
- **C — Land.** Land values and land's share. Yearly figures: the slow-moving backdrop.
- **D — The Sahm-rule gauge.**

Two smaller choices go with them:
1. Option 1 or Option 2 for loading the data. I recommend Option 1.
2. Whether the Australian yield curve starts in 1969, using a one-off JSON from the RBA's historical file, or in 2013.

---

## Sources

All accessed 23 Dec 2026.

1. Mason Gaffney, review of Phillip J. Anderson's *The Secret Life of Real Estate and Banking* (2008), *Georgist Journal* No. 113, Summer 2009. https://cooperative-individualism.org/gaffney-mason_review-of-phillip-anderson-the-secret-life-of-real-estate-2009-summer.pdf
2. Phillip J. Anderson, "The Mid-Cycle Slow Down – What Comes Next?", Optuma blog, dated 23 Mar 2020. https://optuma.com/blog/mid-cycle-slow-down/
3. Mathew Verdouw, review of Akhil Patel's *The Secret Wealth Advantage* (Harriman House, 2023), Optuma blog, 25 Jul 2023. https://optuma.com/blog/the-secret-wealth-advantage
4. "The Secret Wealth Advantage", Progress.org wiki, a secondary summary of the book. https://www.progress.org/wiki/patel-secret-wealth-advantage/
5. Catherine Cashmore, interview with Akhil Patel, Fat Tail Daily, 2 Aug 2023. https://daily.fattail.com.au/the-secret-wealth-advantage/20230802/
6. Akhil Patel, "Prepare for a five-year property and stockmarket boom", MoneyWeek, 9 Jul 2021. https://moneyweek.com/investments/property/603530/prepare-for-a-five-year-property-and-stockmarket-boom
7. Catherine Cashmore, *The Land Cycle: Australia — Forecasting the Great Recession of 2028*, Prosper Australia, May 2026. Page numbers are the PDF's own (the printed number is one lower). https://www.prosper.org.au/wp-content/uploads/2026/07/TheLandCycle_FullPaper.pdf
8. Catherine Cashmore, "A Boom into the 2026 Peak Is All but Baked in…", Fat Tail Daily, 17 Mar 2023. https://daily.fattail.com.au/a-boom-into-the-2026-peak-is-all-but-baked-in/20230317
9. Catherine Cashmore, "Decoding the Australian 18-Year Real Estate Cycle and Its Complexities", Fat Tail Daily, 1 Sep 2023. https://daily.fattail.com.au/decoding-the-australian-18-year-real-estate-cycle-and-its-complexities/20230901/
10. Greg Canavan, "The 18.6-year cycle says to look for a market peak in 2026", Fat Tail Daily, 5 Oct 2024. https://daily.fattail.com.au/the-18-6-year-cycle-says-to-look-for-a-market-peakin-2026/20241005/
11. Dominic Frisby, "Will house prices crash in 2026? This surprisingly reliable cycle theory suggests so", MoneyWeek, 20 Apr 2022. https://moneyweek.com/investments/property/house-prices/604726/will-house-prices-crash-in-2026-18-year-cycle
12. Jason Barr, Bruce Mizrach & Kusum Mundra, "Skyscraper Height and the Business Cycle: Separating Myth from Reality", *Applied Economics* 47(2), 2015, pp. 148–160. Author's version, 23 Sep 2014; Tables 1–2. https://kmundra.newark.rutgers.edu/files/2014/10/bmm_skyscraper_appliedeconfinal22sept14.pdf
13. First Trust, "Homebuilder-Related Stocks Have Finally Surpassed Their 2005 Peak", *View from the Observation Deck* blog, Dec 2020 (close of 5 Oct 2020 against 20 Jul 2005). https://www.ftportfolios.com/blogs/MarketBlog/2020/12/1/homebuilder-related-stocks-have-finally-surpassed-their-2005-peak
14. State Street, SPDR S&P Homebuilders ETF (XHB), daily NAV history from 3 Feb 2006. https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-xhb.xlsx
15. World Bank, Commodity Price Data ("Pink Sheet"), monthly prices, updated 2 Dec 2026: Brent, copper, gold, silver and iron ore. The link comes from https://www.worldbank.org/en/research/commodity-markets; the file used was https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/related/CMO-Historical-Data-Monthly.xlsx
16. US Census Bureau, New Residential Construction: permits and starts at seasonally adjusted annual rates, history to Dec 2023. https://www.census.gov/construction/nrc/xls/permits_cust.xls and https://www.census.gov/construction/nrc/xls/starts_cust.xls
17. S&P Dow Jones Indices, "The S&P CoreLogic Case-Shiller National Index Reaches New High As Home Price Gains Continue", 29 Nov 2016. It names Jul 2006 as the previous national peak. https://press.spglobal.com/2016-11-29-The-S-P-CoreLogic-Case-Shiller-National-Index-Reaches-New-High-As-Home-Price-Gains-Continue
18. S&P Dow Jones Indices, "S&P Cotality Case-Shiller Index Reports Annual Gain in August 2026", 27 Oct 2026, Table 1. https://press.spglobal.com/2026-10-27-S-P-Cotality-Case-Shiller-Index-Reports-Annual-Gain-in-August-2026
19. The National, "On the rise: Jeddah Tower soars past Burj Khalifa's midpoint", 9 Aug 2026. https://thenationalnews.com/news/uae/2026/08/09/on-the-rise-jeddah-tower-soars-past-burj-khalifas-midpoint
20. floydm-wiki.pages.dev, an unofficial wiki written by an AI from the *Property Sharemarket Economics* archive. **Unverified; leads only.** Pages: https://floydm-wiki.pages.dev/concepts/real-estate-cycle-peak, https://floydm-wiki.pages.dev/concepts/winners-curse-phase and https://floydm-wiki.pages.dev/sources/2026-05-27-bbi-may-2026-qa
21. ABS, Building Approvals, Australia, Oct 2026, Table 6. Series A422070J (total dwellings, seasonally adjusted) and A418371K (private houses, seasonally adjusted). https://www.abs.gov.au/statistics/industry/building-and-construction/building-approvals-australia/oct-2026/8731006.xlsx
22. ABS, Building Activity, Australia, Jun qtr 2026, Table 33. Series A83794272C (new houses commenced, original) and A83801544L (total dwellings commenced, seasonally adjusted). https://www.abs.gov.au/statistics/industry/building-and-construction/building-activity-australia/jun-2026/87520033.xlsx
23. RBA, D1 Growth in Selected Financial Aggregates. Series DGFACH12 (housing), DGFACIH12 (investor housing) and DGFACOH12 (owner-occupier housing), each the 12-month growth rate. https://www.rba.gov.au/statistics/tables/csv/d1-data.csv
24. RBA, F1.1 Interest Rates and Yields – Money Market. Series FIRMMCRT (cash rate target, monthly average) and FIRMMBAB90 (90-day bank bills). https://www.rba.gov.au/statistics/tables/csv/f1.1-data.csv
25. US Treasury, Daily Treasury Par Yield Curve Rates, one CSV per year; 2005, 2006, 2007 and 2026 were used. For example: https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/2006/all?type=daily_treasury_yield_curve&field_tdr_date_value=2006&page&_format=csv
26. RBA, F2.1 Capital Market Yields – Government Bonds, series FCMYGBAG10 (10-year), from 2013: https://www.rba.gov.au/statistics/tables/csv/f2.1-data.csv. History for 1969 to May 2013, same series: https://www.rba.gov.au/statistics/tables/xls-hist/f02histhist.xls
27. RBA, I2 Commodity Prices. Series GRCPAIUSD (all items, US$) and GRCPBMUSD (base metals, US$). https://www.rba.gov.au/statistics/tables/csv/i2-data.csv
28. ABS, Australian System of National Accounts 2025-26, Table 10 (National Balance Sheet). Series A2421132A (land, current prices, $ billion, at 30 June). https://www.abs.gov.au/statistics/economy/national-accounts/australian-system-national-accounts/2025-26/5204010_National_Balance_Sheet.xlsx
29. ABS, same release, Table 41 (Household Balance Sheet). Series A2422080C (land) and A2422069R (dwellings); the share is land ÷ (land + dwellings). https://www.abs.gov.au/statistics/economy/national-accounts/australian-system-national-accounts/2025-26/5204041_Household_Balance_Sheet.xlsx
30. ABS, Labour Force, Australia, Nov 2026, Table 1. Series A84423050A (unemployment rate, persons, seasonally adjusted). https://www.abs.gov.au/statistics/labour/employment-and-unemployment/labour-force-australia/nov-2026/62020001.xlsx
31. Federal Reserve Bank of St. Louis (FRED), Real-time Sahm Rule Recession Indicator (SAHMREALTIME): the series notes define the 0.50-point trigger. The page didn't load from this Mac; the definition was checked through search results. https://fred.stlouisfed.org/series/sahmrealtime

Related: [[Leading Indicators Modules]] (the retired Streamlit modules), [[Economic Indicators Integration]] (the 12 scored indicators), [[Handoff 2026-12-14 (Location deep-dive)]] (the DEWR link-reading pattern and the ABS spreadsheet notes).
