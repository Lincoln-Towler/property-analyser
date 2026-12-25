// The design rules from web/DESIGN.md, as checks. If one fails, fix the design
// rather than the check: each limit here was measured, or guards against
// something that already went wrong once.

import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { TONES } from '../src/lib/theme';

const web = path.join(__dirname, '..');
const src = path.join(web, 'src');
const read = (file: string) => fs.readFileSync(path.join(src, file), 'utf8');

const sheets = ['app/globals.css', 'app/glass.css', 'app/charts.css'];
const css = sheets.map(read).join('\n').replace(/\/\*[\s\S]*?\*\//g, '');

function files(dir: string): string[] {
  return fs.readdirSync(path.join(src, dir), { withFileTypes: true }).flatMap((e) => {
    const file = path.join(dir, e.name);
    return e.isDirectory() ? files(file) : /\.tsx?$/.test(e.name) ? [file] : [];
  });
}
const code = files('.');
const screens = code.filter((f) => f.endsWith('.tsx'));
/** The files whose text matches, so a failure names them. */
const matching = (list: string[], pattern: RegExp) => list.filter((f) => pattern.test(read(f)));

// ---------- reading the stylesheets ----------

interface Rule {
  selectors: string[];
  /** The blocks it sits in, outermost first: '@media (max-width: 760px)', '.top'. */
  inside: string[];
  declarations: string[];
}

function parse(text: string): Rule[] {
  const rules: Rule[] = [];
  const open: { name: string; declarations: string[] }[] = [];
  let words = '';
  for (const c of text) {
    if (c === '{') {
      open.push({ name: words.trim().replace(/\s+/g, ' '), declarations: [] });
      words = '';
    } else if (c === ';' || c === '}') {
      if (words.trim()) open.at(-1)?.declarations.push(words.trim());
      words = '';
      if (c === '}') {
        const { name, declarations } = open.pop()!;
        if (declarations.length) rules.push({ selectors: name.split(', '), inside: open.map((o) => o.name), declarations });
      }
    } else words += c;
  }
  return rules;
}
const rules = parse(css);
const having = (test: (declaration: string) => boolean) => rules.filter((r) => r.declarations.some(test));
const names = (list: Rule[]) => [...new Set(list.flatMap((r) => r.selectors))].sort();

/** A custom property's value: value('--color-ink') → '#111417'. */
function value(name: string): string {
  const found = css.match(new RegExp(`${name}:\\s*([^;]+);`));
  if (!found) throw new Error(`no ${name} in the stylesheets`);
  return found[1].trim();
}
const token = (name: string) => value(`--color-${name}`);

// ---------- measuring colours ----------

type RGB = [number, number, number];
const hex = (h: string) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)) as RGB;
/** A token as it looks on a surface: some are partly see-through. */
function on(name: string, surface: RGB): RGB {
  const t = token(name);
  if (t.startsWith('#')) return hex(t);
  const [r, g, b, a] = t.match(/[\d.]+/g)!.map(Number);
  return [r, g, b].map((c, i) => c * a + surface[i] * (1 - a)) as RGB;
}
const luminance = (colour: RGB) => {
  const [r, g, b] = colour.map((c) => (c / 255 <= 0.04045 ? c / 255 / 12.92 : ((c / 255 + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};
const contrast = (a: RGB, b: RGB) => {
  const [light, dark] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (light + 0.05) / (dark + 0.05);
};

/** The palest glass each kind of mark was found on, in screenshots from 1440 to
 *  2560 wide, scrolled to where it was palest (25 Dec 2026). Phones are darker.
 *  If you lighten the glass or the sky, measure again: DESIGN.md says how. */
const PALEST = {
  primary: hex('#60636c'), // the selected tab
  secondary: hex('#6a5d54'), // the meter's "40", in the meter's own glow
  tertiary: hex('#4d4e53'), // a note under a card's title, just below the header
  graph: hex('#45484d'), // the top of a graph, just below the header
};

describe('colours', () => {
  it('has a token for every tone, and only uses tokens that exist', () => {
    for (const tone of [...TONES, 'danger-fill']) expect(css, tone).toContain(`--color-${tone}:`);
    const used = [css, ...code.map(read)].flatMap((text) => [...text.matchAll(/--color-([a-z-]*[a-z])/g)].map((m) => m[1]));
    for (const name of new Set(used)) expect(css, name).toContain(`--color-${name}:`);
  });

  it('keeps every step of text readable on the palest glass it sits on', () => {
    for (const step of ['primary', 'secondary', 'tertiary'] as const) {
      expect(contrast(on(step, PALEST[step]), PALEST[step]), step).toBeGreaterThanOrEqual(4.5);
    }
  });

  it('is still the glass that was measured', () => {
    const lightest = (name: string) => Math.max(...[...value(name).matchAll(/\/ ([\d.]+)\)/g)].map((m) => Number(m[1])));
    expect(lightest('--glass')).toBeLessThanOrEqual(0.165);
    expect(lightest('--sky')).toBeLessThanOrEqual(0.38);
    // Both lights stop at a share of the window's height. Sized by its width alone
    // they reached down behind the cards, and text fell to 3.4 to 1 at 2560 wide.
    expect(value('--sky').match(/min\(\d+vmax, \d+vh\)/g)).toHaveLength(2);
  });

  it('lets each graph colour, and the keyboard’s focus ring, stand out from the glass', () => {
    for (const tone of [...TONES, 'accent']) expect(contrast(on(tone, PALEST.graph), PALEST.graph), tone).toBeGreaterThanOrEqual(3);
  });

  it('lets dark text sit on every solid status colour', () => {
    const ink = hex(token('ink'));
    for (const name of ['danger-fill', 'reduce', 'caution', 'light-buy', 'buy', 'go', 'max-buy', 'primary']) {
      expect(contrast(ink, hex(token(name))), name).toBeGreaterThanOrEqual(4.5);
    }
  });

  it('keeps the values in globals.css, so a dot, a line and a bar can’t drift apart', () => {
    // The exceptions: the meter's needle, white with a shaded side whatever it
    // points at, and the browser's own bars, which take the page's top shade.
    expect(matching(code, /#[0-9a-f]{3,8}\b|\brgba?\(/i).sort()).toEqual(['app/layout.tsx', 'components/charts/Dial.tsx']);
    expect(read('app/layout.tsx')).toContain(`themeColor: '${token('edge')}'`);
  });

  it('match in the icon and the home-screen app, which can’t read the stylesheet', () => {
    const app = JSON.parse(read('app/manifest.webmanifest'));
    expect(app).toMatchObject({ theme_color: token('edge'), background_color: token('canvas') });
    for (const icon of app.icons) expect(fs.existsSync(path.join(web, 'public', icon.src)), icon.src).toBe(true);
    const dial = [...read('app/icon.svg').matchAll(/Z" fill="(#\w{6})"\/>\n  (?=<path|<g)/g)].map((m) => m[1]);
    expect(dial).toEqual(['danger-fill', 'caution', 'buy', 'go'].map(token));
  });
});

describe('the glass', () => {
  it('is smooth: no grain, no textures, no pictures', () => {
    // Lincoln, 25 Dec 2026: "modern and sleek as opposed to granular".
    expect(css).not.toMatch(/url\(|repeating-/);
    expect(matching(screens, /feTurbulence|feDiffuseLighting|<image\b|<img\b/)).toEqual([]);
  });

  it('only blurs live what floats over moving content', () => {
    // Blurring every card as it scrolls is hard work for a phone. Cards are drawn.
    const blurred = names(having((d) => d.startsWith('backdrop-filter: blur')));
    expect(blurred).toEqual(['.floating', '.panel[open]', '.tabs.floating', '.top::before', 'dialog::backdrop']);
    for (const r of having((d) => d.startsWith('backdrop-filter'))) {
      expect(r.declarations.some((d) => d.startsWith('-webkit-backdrop-filter')), `${r.selectors}: older Safari`).toBe(true);
    }
  });

  it('dims what slides under the tabs, so their names stay readable', () => {
    // At full brightness a green tile passing behind took a name down to 3.5:1.
    for (const selector of ['.floating', '.tabs.floating']) {
      const filters = rules.filter((r) => r.selectors.includes(selector)).flatMap((r) => r.declarations).filter((d) => /backdrop-filter: blur/.test(d));
      expect(filters, selector).toHaveLength(2);
      for (const d of filters) expect(Number(/brightness\((0\.\d+)\)/.exec(d)?.[1]), selector).toBeLessThanOrEqual(0.75);
    }
  });

  it('turns solid for people who ask for less transparency', () => {
    const solid = rules.filter((r) => r.inside.includes('@media (prefers-reduced-transparency: reduce)'));
    expect(names(solid)).toEqual(['.floating', '.panel[open]', '.top::before', ':root', 'dialog::backdrop']);
    const shades = solid.flatMap((r) => r.declarations).filter((d) => /^--(float|sheet): #[0-9a-f]{6}$/.test(d));
    expect(shades).toHaveLength(2);
  });

  it('stays still for people who ask for less motion', () => {
    const still = rules.filter((r) => r.inside.includes('@media (prefers-reduced-motion: reduce)'));
    expect(names(still)).toEqual(expect.arrayContaining(['*', '*::before', '*::after', '::view-transition-group(*)']));
    expect(still[0].declarations).toEqual(['animation: none !important', 'transition: none !important']);
    // A stylesheet can't stop motion that code starts, so the code has to ask first.
    for (const f of matching(code, /\.animate\(|startViewTransition\(/)) expect(read(f), f).toContain('isCalm()');
  });

  it('gives Safari a flat page colour, which is all it paints beyond the page', () => {
    const page = rules.find((r) => r.selectors.includes('html') && r.declarations.some((d) => d.startsWith('background')));
    expect(page?.declarations).toContain('background: var(--color-edge)');
  });
});

describe('graphs', () => {
  it('never colours a line with a gradient', () => {
    // Safari misplaces it once the page has scrolled, which drew the score's line
    // in red. BandedLine draws the line once for each colour instead.
    expect(matching(screens, /stroke(=|:)\s*\{?\s*[`'"]url\(/)).toEqual([]);
  });

  it('uses no chart library, and the browser’s own dialog for panels', () => {
    // Recharts and Base UI went in December 2026, and with them half the script
    // each page sends: about 250 kB to 120.
    const { dependencies, devDependencies } = JSON.parse(fs.readFileSync(path.join(web, 'package.json'), 'utf8'));
    expect(Object.keys({ ...dependencies, ...devDependencies }).filter((name) => /chart|d3|visx|base-ui|radix/.test(name))).toEqual([]);
  });
});

describe('the "AI look" stays out', () => {
  it('outlines nothing but the keyboard’s focus, and rules only graphs', () => {
    const edged = having((d) => /^(border|outline)(-(top|right|bottom|left|width|style|color))?: (?!0$|none$)/.test(d));
    expect(names(edged)).toEqual([
      '.fold > summary::before', // the chevron: two sides of a small square
      '.plot .base',
      '.plot .gridline',
      '.plot .mark',
      '.plot .rule',
      '.plot .spot',
      '.spark .rule',
      '.spark .warn',
      ':focus-visible',
    ]);
  });

  it('draws no hairline round a card, only round what floats', () => {
    const ringed = names(having((d) => /inset 0 0 0 /.test(d)));
    expect(ringed).toEqual(['.floating', '.panel[open]']);
  });

  it('never writes in capitals or spaces letters out', () => {
    expect(css).not.toMatch(/text-transform: *uppercase|letter-spacing: *(?!0[;\s])[\d.]/);
  });

  // Inside class strings only, so ordinary words in comments and copy pass.
  const classes = (file: string) =>
    [...read(file).matchAll(/className=(?:"([^"]*)"|\{`([^`]*)`\}|\{'([^']*)'\})/g)].map((m) => m[1] ?? m[2] ?? m[3]).join(' ');
  const banned: Array<[string, RegExp]> = [
    ['an outline or a rule between rows', /(^|\s)(border|ring|outline|divide)(-|\s|$)/],
    ['a shadow or a gradient of its own', /(^|\s)(shadow|bg-gradient|bg-linear)(-|\s|$)/],
    ['a tinted wash', /(^|\s)bg-[a-z-]+\/\d/],
    ['a raw palette colour instead of a token', /(^|\s)(bg|text)-(slate|gray|zinc|red|orange|amber|yellow|lime|green|emerald|teal|sky|blue|violet|pink|white|black)(-|\/|\s|$)/],
    ['capitals or spaced-out letters', /(^|\s)(uppercase|tracking-wid)/],
  ];
  for (const [what, pattern] of banned) {
    it(`has no element with ${what}`, () => {
      expect(screens.filter((f) => pattern.test(classes(f)))).toEqual([]);
    });
  }
});

describe('phones', () => {
  it('has no hover-only hints, which never show on a phone', () => {
    // A title on an HTML element (a lowercase tag). A component's own `title` is fine.
    expect(matching(screens, /<[a-z][\w-]*\b[^<>]*\stitle=/)).toEqual([]);
  });

  it('makes everything you press at least 44 pixels tall', () => {
    for (const target of ['.brand', '.tabs a', '.health', '.push', '.segments button', '.chips button', '.fold > summary', '.round']) {
      const heights = rules
        .filter((r) => r.selectors.includes(target))
        .flatMap((r) => r.declarations)
        .flatMap((d) => d.match(/^(?:min-)?height: (\d+)px$/)?.[1] ?? [])
        .map(Number);
      expect(heights.length, `${target} has a height`).toBeGreaterThan(0);
      expect(Math.min(...heights), target).toBeGreaterThanOrEqual(44);
    }
  });
});
