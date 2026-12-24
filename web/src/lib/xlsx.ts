// A small reader for .xlsx spreadsheets: enough for the official files behind
// the late-cycle signs on /cycle (ABS, World Bank, State Street). An .xlsx is a
// zip of XML files, so this unzips with Node's built-in zlib and reads cells
// with regular expressions, rather than adding a library for a few layouts.
// Server only (node:zlib); the late-cycle loader is its only user.

import { inflateRawSync } from 'node:zlib';

export type Cell = string | number | null;

export interface Workbook {
  sheetNames: string[];
  /** Every row of a sheet, as cell values. Blank rows and cells are empty and null. */
  rows(sheet: string): Cell[][];
}

/** The files inside a zip, each unpacked only when asked for. Handles the two
 *  methods an .xlsx uses: stored and deflated. */
export function unzip(buf: Uint8Array): Map<string, () => Uint8Array> {
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  // The end-of-directory record sits in the last 22 bytes, plus up to 64 KB of comment
  let end = -1;
  for (let i = buf.length - 22; i >= Math.max(0, buf.length - 65_557); i--) {
    if (view.getUint32(i, true) === 0x06054b50) {
      end = i;
      break;
    }
  }
  if (end < 0) throw new Error('not a zip file');
  const count = view.getUint16(end + 10, true);
  let p = view.getUint32(end + 16, true);
  const names = new TextDecoder();
  const files = new Map<string, () => Uint8Array>();
  for (let n = 0; n < count; n++) {
    if (view.getUint32(p, true) !== 0x02014b50) throw new Error('bad zip directory');
    const method = view.getUint16(p + 10, true);
    const size = view.getUint32(p + 20, true);
    const nameLen = view.getUint16(p + 28, true);
    const skip = nameLen + view.getUint16(p + 30, true) + view.getUint16(p + 32, true);
    const local = view.getUint32(p + 42, true);
    const name = names.decode(buf.subarray(p + 46, p + 46 + nameLen));
    // The local header repeats the name and has an extra field of its own length
    const start = local + 30 + view.getUint16(local + 26, true) + view.getUint16(local + 28, true);
    const data = buf.subarray(start, start + size);
    if (method === 0) files.set(name, () => data);
    else if (method === 8) files.set(name, () => new Uint8Array(inflateRawSync(data)));
    p += 46 + skip;
  }
  return files;
}

const ENTITIES: Record<string, string> = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'" };

export function decodeXml(text: string): string {
  return text.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (whole, e: string) => {
    if (e[0] !== '#') return ENTITIES[e] ?? whole;
    return String.fromCodePoint(e[1] === 'x' || e[1] === 'X' ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10));
  });
}

function attr(tag: string, name: string): string | undefined {
  return new RegExp(`\\s${name}="([^"]*)"`).exec(tag)?.[1];
}

/** The text of every <t> in a fragment: a string's rich-text runs join up. */
function texts(xml: string): string {
  return decodeXml([...xml.matchAll(/<t(?:\s[^>]*)?>([\s\S]*?)<\/t>/g)].map((m) => m[1]).join(''));
}

/** 'C12' → 2 */
export function columnIndex(ref: string): number {
  let n = 0;
  for (const ch of ref) {
    if (ch < 'A' || ch > 'Z') break;
    n = n * 26 + (ch.charCodeAt(0) - 64);
  }
  return n - 1;
}

function sheetRows(xml: string, strings: string[]): Cell[][] {
  const rows: Cell[][] = [];
  for (const row of xml.matchAll(/<row\b([^>]*?)(?:\/>|>([\s\S]*?)<\/row>)/g)) {
    const at = Number(attr(row[1], 'r')) - 1;
    const cells: Cell[] = [];
    for (const c of (row[2] ?? '').matchAll(/<c\b([^>]*?)(?:\/>|>([\s\S]*?)<\/c>)/g)) {
      const ref = attr(c[1], 'r');
      const col = ref ? columnIndex(ref) : cells.length;
      const type = attr(c[1], 't');
      const body = c[2] ?? '';
      let value: Cell = null;
      if (type === 'inlineStr') {
        value = texts(body);
      } else {
        const v = /<v>([\s\S]*?)<\/v>/.exec(body)?.[1];
        if (v !== undefined) {
          if (type === 's') value = strings[Number(v)] ?? null;
          else if (type === 'str' || type === 'e') value = decodeXml(v);
          else value = Number.isFinite(Number(v)) ? Number(v) : decodeXml(v);
        }
      }
      cells[col] = value;
    }
    rows[Number.isInteger(at) && at >= 0 ? at : rows.length] = Array.from(cells, (c) => c ?? null);
  }
  return Array.from(rows, (r) => r ?? []);
}

export function readXlsx(buf: Uint8Array): Workbook {
  const zip = unzip(buf);
  const decoder = new TextDecoder();
  const text = (name: string) => {
    const file = zip.get(name);
    return file ? decoder.decode(file()) : null;
  };
  const book = text('xl/workbook.xml');
  if (!book) throw new Error('no workbook in the file');
  const targets = new Map<string, string>();
  for (const [tag] of (text('xl/_rels/workbook.xml.rels') ?? '').matchAll(/<Relationship\b[^>]*>/g)) {
    const id = attr(tag, 'Id');
    const target = attr(tag, 'Target');
    if (id && target) targets.set(id, target.startsWith('/') ? target.slice(1) : `xl/${target}`);
  }
  const sheets = new Map<string, string>();
  for (const [tag] of book.matchAll(/<sheet\b[^>]*>/g)) {
    const name = attr(tag, 'name');
    const path = targets.get(attr(tag, 'r:id') ?? '');
    if (name && path) sheets.set(decodeXml(name), path);
  }
  let strings: string[] | null = null;
  return {
    sheetNames: [...sheets.keys()],
    rows(sheet) {
      const path = sheets.get(sheet);
      const xml = path ? text(path) : null;
      if (!xml) return [];
      strings ??= [...(text('xl/sharedStrings.xml') ?? '').matchAll(/<si>([\s\S]*?)<\/si>/g)].map((m) => texts(m[1]));
      return sheetRows(xml, strings);
    },
  };
}

/** An Excel day number → 'YYYY-MM-DD'. Day 1 is 1 Jan 1900, counting Excel's phantom 29 Feb 1900. */
export function excelDate(serial: number): string {
  return new Date(Date.UTC(1899, 11, 30) + Math.round(serial) * 86_400_000).toISOString().slice(0, 10);
}
