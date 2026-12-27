# Property Analyser — Design

Frosted glass on cool grey, adopted in December 2026. It replaced the borderless
system the site had used since November.

The brief is Lincoln's (25 Dec 2026): "nice graphs, minimal but useful look at
first glance and clickable items to draw the more intricate details out. modern,
minimal, aesthetic, apple style frosted glass, greys background with vibrant
indicators". And on the first mockup, whose glass had a grain in it: "a little
more glass like and not graphite like … more modern and sleek as opposed to
granular".

`tests/design.test.ts` checks most of what follows. If a check fails, fix the
design, not the check.

## Principles

1. **One look, then a tap.** A page answers its question at first glance, with a
   number, a word and a graph. Everything else is one tap away in a glass panel.
   If you don't need a detail to read the page, it belongs in the panel.
2. **Smooth glass.** Light comes from straight above and fades on the way down.
   No grain, no texture, no diagonal streaks.
3. **Light separates, lines don't.** A card shows itself by its paler top edge,
   which is gone 64 pixels down. Nothing runs down its sides, because that reads
   as an outline, and outlines are the "AI look" Lincoln asked to be rid of.
   There are no rules between rows and no capitals or spaced-out letters.
4. **Colour means something.** The greys stay quiet so a status can be vibrant.
   One rule decides each status (below), and the colour always comes with a word.
5. **Say it once, in plain words, from the data.** Headlines are worked out from
   the figures, so they can't go out of date. Each indicator has one name.
   Sentence case, and "Light buy", never "LIGHT_BUY".
6. **Made for a thumb.** Tabs at the bottom, panels that pull away, and at least
   44 pixels to press. Nothing depends on hovering.
7. **Honest graphs.** A real time axis, straight or stepped lines, the target
   drawn where it is. An illustration says that it is one.

## The four tabs

| Tab | Answers | On the page | In its panels |
|---|---|---|---|
| Home `/` | How is the market? | The score, its meter and four pillar gauges. The score since July and why it last moved, the land cycle and Bitcoin. The whole run from 50 to the score, then a tile per indicator, the heaviest first and largest. The locations | How the score is made, every change with its cause, each pillar, each indicator |
| Locations `/locations` | Where looks best? | Every asking price on one graph, where the line nearest your finger names itself, and the list, ranked by whichever measure you pick | Any two side by side, each location at a glance |
| Cycle `/cycle` | Where are we in the 18.6 years, and do the figures agree? | The wave. How many of the 14 signs of a cycle's end are showing, a light for each, and whether it's been this high before. Then the signs, in four steps | How the lights work, each sign with its rule and its history, every earlier time, last time, the phases |
| Bitcoin `/btc` | What does the signal say? | The price over its averages and bands, how firmly the band holds, how the score is made, the flags, the videos | Every price level, each group of flags, each video, what changed |

Each location also has its own page (`/locations/wodonga-vic`). The header's
light says whether the data feeds are healthy, on every page, and opens the full
check. `/indicators` and `/audit` are gone, and their old links still land in the
right panel (`next.config.ts`).

## Glass

From back to front:

- **The sky** (`.sky`): cool grey, lit from above the window and faintly from
  below it. It stays put while the page scrolls.
- **Cards** (`.card`): white at 16.5% along the top, down to 6%, with a lit rim
  that fades out by 64 pixels and a soft lens inside. **They don't blur anything.**
  Blurring dozens of cards as they scroll is hard work for a phone, and there's
  nothing behind them but smooth sky, so it wouldn't show.
- **Floating glass** (`.floating`: the tabs, the health light, a graph's tooltip):
  a live blur, because the page moves behind it. It also dims what's behind it to
  about 70%, so a bright colour sliding under can't drown the words. The header softens
  the page as it slides under, and the site's name steps aside.
- **The panel** (`.panel`): the deepest blur, 48 pixels, over a dimmed page.

Two things sit in the glass: a **well** (black at 27%) is sunk into it, for tracks
and fact boxes, and a **chip** (white at 13%) is raised out of it, for buttons and
the selected tab. A chip is only 1.5 to 1 against a card, so a button never relies
on its shape alone: it always has words, an arrow or both.

The values are variables at the top of `app/glass.css`: `--sky`, `--glass`,
`--rim`, `--lens`, `--float` and `--sheet`. **Lighter glass means fainter text**,
so measure again if you raise any of them (see Contrast).

## Colour

Every value lives once, in `app/globals.css` (`@theme`). Code names a colour and
never spells it: `paint('buy')` in `lib/theme.ts` gives `var(--color-buy)`.

| Token | Value | For |
|---|---|---|
| primary | `#f6f7f9` | figures, names, headings |
| secondary | the same at 84% | sentences |
| tertiary | the same at 72% | notes, units, axis labels |
| ink | `#111417` | text on a solid colour |
| danger | `#ff6257` | past its warning line; Wait |
| danger-fill | `#ff554a` | the same red for large shapes, where the lighter one looks washed out |
| reduce | `#ff9326` | Caution |
| caution | `#ffb928` | Watch; Hold |
| light-buy | `#e3dc3a` | Moderate buy; Light buy |
| buy | `#93e05a` | Buy |
| go | `#32d65c` | On target; Strong buy |
| max-buy | `#22e0a8` | Bitcoin's strongest signal |
| steel | `#c9ced8` | a line with no status, such as a sign that isn't showing |
| avg, realized | `#b9a2ff`, `#ff8fc4` | Bitcoin's 200-week average and realized price. avg is also the second line in a pair |
| accent | `#5fe0d0` | keyboard focus, and nothing else |

### Status

`readingStatus` in `lib/scoring/ui-helpers.ts` is the one rule, used everywhere.
It asks the scoring engine's own classifier, so a page can't disagree with the
score:

- **On target** (go), **Watch** (caution) or **Past warning** (danger).
- **Below target** (danger) when the engine marks a reading down but it hasn't
  reached its warning line yet.

The signs of a cycle's end have no target, so each has a light. One rule for each kind
of figure decides it (`lib/sign-rules.ts`):

- **Showing** (danger): a full light.
- **Partly showing** (caution): half a light.
- **Not showing:** off, with a dot in it. One that couldn't be read has a dash.

So the shape says as much as the colour. A sign's line takes its light's colour from
where it turned, and the words give the same figure the rule measured. The light, the
line and the words can't tell three stories. Most of the rules' lines are this site's
own choice, and the page says so.

**A score's colour is its band,** the same on the meter, on its gauge and on the bars
in its panel. The market score, its pillars and their parts use `signalBand`, the
six bands on the dial. A location's score has three (`locationTone`): green from
70, amber from 40, then red. There were once three rules between them, and one
number could be amber in one place and orange in the next.

### Contrast

Measured on the finished pages, not worked out from the tokens, because
see-through glass is as pale as whatever is behind it.

| Where | Lowest found | Needed |
|---|---|---|
| Phone, in Safari: every kind of page and 11 panels, 1,757 pieces of text | 5.3 to 1 | 4.5 |
| Desktop, 1440 to 2560 wide: the meter's "40", in the meter's own glow | 4.7 to 1 | 4.5 |
| Desktop panels | 6.5 to 1 | 4.5 |
| The tabs' names, at every scroll position on six pages | 4.7 to 1 | 4.5 |
| The Cycle page and its 18 panels, at 320, 402 and 1440: 6,549 pieces of text | 5.6 to 1 | 4.5 |
| Graph lines: red, at the top of a graph just under the header | 3.1 to 1 | 3 |
| Dark text on a solid colour: on red | 5.8 to 1 | 4.5 |

The palest glass found under each kind of text is pinned in `design.test.ts`.

**To measure again:** list every piece of text with its box and colour, hide the
text, take a full-size PNG, and compare each colour with what's behind it (the
darkest tenth, the middle and the palest tenth of the pixels in its box). Scroll
so that cards pass just under the header, where the glass is palest, and try a
very wide window. A shrunken or JPEG screenshot smears bright shapes into the
background and reads too low.

**What it caught:**

- The sky's light was once sized by the window's width. On a 2560-pixel window it
  reached down behind the cards, and the meter's numbers fell to 3.4 to 1. Both
  lights now stop at a share of the window's height.
- A green tile passing under the tabs took a name down to 3.5 to 1. It was missed at
  first because the check stopped at only a few scroll positions. **Measure anything
  that floats at every one,** 40 pixels apart.

## Type

The system font: SF Pro on Apple devices. Figures are tabular, so columns line up.

| Computer | Phone | For |
|---|---|---|
| 76–112px | 84px | the market score |
| 52px | 46px | the big figure in a panel |
| 46px | 42px | the figure on the two heaviest indicators' tiles |
| 34px | 28px | a card's figure |
| 40px | 31px | page titles |
| 26px | 24px | section headings |
| 15–16px | the same | sentences, rows, card headings |
| 13–14px | the same | notes, units, axis labels. Nothing is smaller than 13 |

The classes are in `app/glass.css`. In a component, use `.big`, `.unit` and `.note`
rather than one-off sizes.

## Layout

A `.deck` is 12 columns with 14-pixel gaps, on a page up to 1,272 wide.

| Width | What changes |
|---|---|
| over 1180 | the whole hero in one row |
| up to 1180 | the pillar gauges move below the meter |
| up to 1020 | small tiles two by two, a location's graphs in pairs, an odd one out full width |
| up to 760 | a phone: tabs at the bottom, panels become sheets, small tiles two by two with short names (`.short` and `.full`) |
| up to 374 | half-width tiles use 25px figures, so six digits clear the number beside them |
| up to 350 | an iPhone set to show larger text: small tiles one to a row, and lists drop their rank numbers |

**On a phone, Home opens on the whole hero.** The meter is sized from the window's
height, less the header, the gauges and the tab bar, so the four gauges stand clear
of the tabs. The height is `svh`, the one with Safari's toolbars showing. Only the
iPhone SE is too short. If you change what's in the hero, change `--others` with it.

**Every card, row and gauge that opens a panel has an arrow.**

After any layout change, look at 320, 360, 402, 700, 800, 1060 and 1320, with every
panel open in turn. A rule for tablets once squeezed the location pages into two
columns on phones.

## Panels

One `<dialog>` for the whole site sits in the layout (`Panels.tsx`). A page puts
`<Panel id="history" title="…">` anywhere, and
`<PanelLink to="history" className="card">` opens it.

- **The address holds which panel is open** (`/#interest_rate`). So the phone's
  back button closes it, it can be bookmarked, and one panel can open another,
  with a way back.
- **It grows out of the card you tapped** (a View Transition). With no card to grow
  from, it fades in, or slides up on a phone. There it's a sheet: pull it down to
  throw it away.
- **It's the browser's own dialog,** which handles focus, Escape and the page
  behind, so there's no library to load.
- **Its content isn't drawn until it's open,** so a page with 18 panels is no slower
  to show. It does travel with the page, so keep an eye on the size: Home is 69 kB
  zipped, Cycle 103.
- **It remembers what you picked** while you look at another panel and come back
  (`usePanelState`), until they're all closed.

Two traps, both met:

- Only add to the history through `history.pushState` and `replaceState`, with a
  fresh object. Next.js keeps its own notes in `history.state` and reloads the page
  if they're missing.
- A View Transition waits for the browser to draw another frame. When none came,
  the panel never opened. It now goes without the effect after 250 milliseconds.

## Graphs

They're our own SVG (`components/charts/`), on geometry tested in
`lib/chart.ts`. They're drawn on the server, so they're there before any script
is, and in percentages, so nothing moves as the page loads.

- **`Spark`:** the small line in a tile or a row. No axes, no script. In a sign's row
  it's grey up to where the sign turned.
- **`Plot`:** the full graph in a panel. Drag across it, or use the arrow keys, to
  read any point. `RangedPlot` adds a choice of how far back.
  - With `stops`, the crosshair lands only on those days, each with a dot. The
    score's history uses it (`ScoreMoves`): pick a change and read what caused it.
  - With `onLine`, the line nearest the finger lights up and names itself. The arrow
    keys go up and down between the lines.
- **`Run`:** the whole score in one picture, from a neutral 50 to today, a step for
  each thing that moves it.
- **`Lights`:** a light for each sign of a cycle's end, in its step, under a key that
  counts them.
- **`Years`:** a timeline that several things share. `Staircase` lays the four steps of
  a cycle's end along one.
- **`Columns`:** amounts that belong to a period, stacked when they have parts.
- **`Dial`:** the market meter: a half dial, a wide needle, the current band lit
  and glowing. `SahmDial` is the same gauge for the Sahm rule, marked where its light
  half comes on and where it fully does.
- **`Wave`:** the shape of a land cycle, with this year on it and the four steps where
  they came last time. It says it's an illustration. Today's marker is red in the
  correction and steel in every other phase. It's never green, because a calendar can
  say when trouble is due but not that all is well.

The rules:

- **The shading shows the gap** between the line and its target, or the line it
  shouldn't cross. That gap is what the status is about. With neither, the shading
  just fades out.
- The target is a green zone. The warning is a dashed red line, named by what the
  settings call it: warning, danger, oversupply.
- A line coloured by its value (the score, Bitcoin) changes colour where it crosses
  into the next band.
- Lines are 2 to 3 pixels, thinner only for the faint ones kept for company. The
  grid is a hairline.
- Labels go where there's room, clear of the line (`placeLabel`), at phone width as
  well.
- One vertical axis, always. Two measures get two graphs.
- **Looking isn't picking.** A finger or a mouse passing over a graph shows what's
  there. Only a tap, or lifting a drag, picks it. If the page starts to scroll
  instead, the graph goes back to what was picked.
- **Things counted together look the same.** Every sign is one row: a light, a sentence
  and ten years of line. A step's number is the same mark on the wave, the lights, its
  card and last time's timeline, so you can follow it from one to the next.
- **A count says what it's worth.** "8 of 14" sits beside every earlier time it was that
  high, including the times no cycle ended.
- An indicator's, a sign's and Bitcoin's readings are also listed under their graph,
  folded away (`Figures`).

## Components

- **`ui.tsx`:** the pieces every page is built from, with no script: `PanelLink`,
  `Status`, `PageTitle`, `SectionHead`, `CardHead`, `Big`, `Meter`, `ScoreSteps`,
  `Facts`, `Pairs`, `Fold`, `Figures`, `Notice`, `Source`, `StaleDate` and
  `Colophon`.
- **Panels:** `ScorePanels`, `IndicatorPanel`, `LocationPanel`, `SignPanel` and
  `BtcPanels`.
- **`DataHealth`:** the header's light and the check behind it.
- **`PlaceRanking`** and **`HeadToHead`:** the locations list and any two compared.
- **`SignSteps`** and **`SignsBefore`:** the signs of a cycle's end in their four steps,
  and what they did before.
- **`ScoreMoves`:** the score's history, one change at a time. The causes come from
  `lib/score-moves.ts`, which compares what each day's snapshot saved about itself.
- **`LevelLadder`:** Bitcoin's price levels, with today's price among them.
- **`Letters`:** the nine EMPIRICAL tests.
- **`TabBar`, `GlassLight`:** the tabs, and the light that follows a mouse. Tapping
  the tab you're on goes back to the top, as in an iPhone app: that's `NavLink`, in
  `TabBar.tsx`, since Next.js stopped doing it in version 16.
- **The icon:** `app/icon.svg`, the meter at rest. `apple-icon.png`, `favicon.ico` and
  the two in `public/` are pictures of it, so draw them again if it changes. Its
  colours are tokens spelt out, because an icon can't read the stylesheet, and a
  test keeps them in step.

`Notice` is a solid block of colour. Keep it for something broken or missing. A
page never uses one for ordinary news.

## Safari

The phone this is for is an iPhone, and Safari has its own ways:

- **A gradient on a line goes astray** once the page has scrolled, if the line's
  width doesn't scale. The score's line turned red. `BandedLine` draws the line once
  per colour, each cut to its own stripe. Never give a line a gradient `stroke`.
- **It paints the strip behind the clock with the page's flat background colour**
  and ignores everything else. So `html` has a flat colour, matching the top of the
  sky.
- **It cuts fixed backgrounds off at its toolbar,** but lets the page itself carry
  on behind. So `body::before` paints the page too, in the shade at the foot of the
  sky.
- **From the home screen it opens as its own app,** with no address bar. It needs no
  extra tags: the page starts below the clock, and the strip behind the clock takes
  `html`'s colour as before.
- **The tabs once sat 328 pixels too high,** in the simulator, just after the site was
  added to the home screen. That's exactly the height of the keyboard in that sheet,
  so Safari seems to have thought it was still up. It was gone on the next page and
  three more tries didn't bring it back. Nothing on the site opens a keyboard.

## The server and the browser must agree

The server draws each page, and React checks its work in the browser. If the two
differ anywhere, React throws the page away and draws it again, and the cards slide
in twice. Two things have caused it:

- **Vercel calls Home `/index`** when it rebuilds the page, though the browser calls
  it `/`. So the server left the Home tab unlit, the browser lit it, and Home was
  drawn twice on every visit. A build on your own computer never does this. Ask
  `isCurrentTab` (`lib/tabs.ts`), and after a deploy, check the live page too.
- **A fault in the React that Next.js 15 carried,** gone since the site moved to 16.
  When part of a page arrived a moment late, React could lose its place. Holding
  pages back part-way on purpose set it off in 97 of 936 loads on 15 and none of
  1,090 on 16. So if the dev server shows a red "Hydration failed" badge now, the
  server and the browser really do disagree about something.

## Preferences

- **Less motion:** nothing moves. A stylesheet can't stop motion started by code, so
  that asks `isCalm()` first. The site's name still fades as you scroll, because
  otherwise the page slides under it.
- **Less transparency:** the floating glass and the panels turn solid.
- **Keyboard:** everything that can be tapped can be reached with Tab, with a bright
  ring. Focus goes into a panel and comes back to what opened it.

## Things that were tried and removed

- Grain, a silver version, a diagonal light edge, a streak across the background.
- A glow behind the meter that turned it muddy brown.
- Labels sitting on the lines they name, and names cut off on small phones.
- `title` tooltips, which never show on a phone.
- Every late-cycle sign twice on the Cycle page: a dot on a line of dates, then the
  same sign again as a tile.
- Nine of those signs on one timeline, in the order they topped, and six more as tiles.
  It showed when each one topped but not what they added up to. "All nine have come off
  their highs" sounds like an alarm, yet at least seven of them have in 94% of months
  since 2012.
- Eleven lines on the Locations graph with only one of them named.
- A warning line drawn below a graph that didn't reach it. A tile now draws it only
  when it's in view, and the panel always does.
- Recharts and Base UI. The site needs neither, and dropping them halved the script
  each page sends, from about 250 kB to 120. Next.js 16 then added about 30.
