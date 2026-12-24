import { describe, expect, it } from 'vitest';
import { deflateRawSync } from 'node:zlib';
import { columnIndex, decodeXml, excelDate, readXlsx, unzip } from '../src/lib/xlsx';

// A minimal zip writer: local headers, the central directory and its end
// record, which is all the reader looks at. CRCs are left at zero; the
// reader doesn't check them.
function zip(files: Array<{ name: string; text: string; deflate?: boolean }>): Uint8Array {
  const parts: Uint8Array[] = [];
  const central: Uint8Array[] = [];
  let offset = 0;
  for (const f of files) {
    const name = new TextEncoder().encode(f.name);
    const raw = new TextEncoder().encode(f.text);
    const data = f.deflate ? new Uint8Array(deflateRawSync(raw)) : raw;
    const local = new DataView(new ArrayBuffer(30));
    local.setUint32(0, 0x04034b50, true);
    local.setUint16(8, f.deflate ? 8 : 0, true);
    local.setUint32(18, data.length, true);
    local.setUint32(22, raw.length, true);
    local.setUint16(26, name.length, true);
    parts.push(new Uint8Array(local.buffer), name, data);
    const dir = new DataView(new ArrayBuffer(46));
    dir.setUint32(0, 0x02014b50, true);
    dir.setUint16(10, f.deflate ? 8 : 0, true);
    dir.setUint32(20, data.length, true);
    dir.setUint32(24, raw.length, true);
    dir.setUint16(28, name.length, true);
    dir.setUint32(42, offset, true);
    central.push(new Uint8Array(dir.buffer), name);
    offset += 30 + name.length + data.length;
  }
  const dirSize = central.reduce((n, c) => n + c.length, 0);
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true);
  end.setUint16(8, files.length, true);
  end.setUint16(10, files.length, true);
  end.setUint32(12, dirSize, true);
  end.setUint32(16, offset, true);
  const all = [...parts, ...central, new Uint8Array(end.buffer)];
  const out = new Uint8Array(all.reduce((n, a) => n + a.length, 0));
  let at = 0;
  for (const a of all) {
    out.set(a, at);
    at += a.length;
  }
  return out;
}

const WORKBOOK = `<?xml version="1.0"?>
<workbook xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets><sheet name="Index" sheetId="1" r:id="rId1"/><sheet name="Data &amp; notes" sheetId="2" r:id="rId2"/></sheets>
</workbook>`;

// One target relative to xl/, one absolute, as different publishers write them
const RELS = `<Relationships>
  <Relationship Id="rId1" Type="worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="worksheet" Target="/xl/worksheets/sheet2.xml"/>
</Relationships>`;

const STRINGS = `<sst><si><t>Series ID</t></si><si><r><t>Rich </t></r><r><t xml:space="preserve">text &amp; more</t></r></si></sst>`;

const SHEET2 = `<worksheet><sheetData>
  <row r="1" spans="1:3"><c r="A1" t="s"><v>0</v></c><c r="B1" t="inlineStr"><is><t>A422070J</t></is></c><c r="C1" t="s"><v>1</v></c></row>
  <row r="3"><c r="A3" s="2"><v>25415</v></c><c r="C3"><v>1.5</v></c></row>
  <row r="4"/>
  <row r="5"><c r="A5" t="str"><v>a &lt; b</v></c><c r="B5" t="e"><v>#N/A</v></c><c r="D5"/></row>
</sheetData></worksheet>`;

describe('readXlsx', () => {
  const file = zip([
    { name: 'xl/workbook.xml', text: WORKBOOK, deflate: true },
    { name: 'xl/_rels/workbook.xml.rels', text: RELS },
    { name: 'xl/sharedStrings.xml', text: STRINGS, deflate: true },
    { name: 'xl/worksheets/sheet1.xml', text: '<worksheet><sheetData/></worksheet>' },
    { name: 'xl/worksheets/sheet2.xml', text: SHEET2, deflate: true },
  ]);

  it('unpacks stored and deflated files', () => {
    const files = unzip(file);
    expect([...files.keys()]).toContain('xl/worksheets/sheet2.xml');
    expect(new TextDecoder().decode(files.get('xl/_rels/workbook.xml.rels')!())).toBe(RELS);
    expect(new TextDecoder().decode(files.get('xl/worksheets/sheet2.xml')!())).toBe(SHEET2);
  });

  it('reads sheet names, shared and inline strings, numbers and gaps', () => {
    const book = readXlsx(file);
    expect(book.sheetNames).toEqual(['Index', 'Data & notes']);
    expect(book.rows('Index')).toEqual([]);
    expect(book.rows('Data & notes')).toEqual([
      ['Series ID', 'A422070J', 'Rich text & more'],
      [],
      [25415, null, 1.5],
      [],
      ['a < b', '#N/A', null, null],
    ]);
    expect(book.rows('No such sheet')).toEqual([]);
  });

  it('refuses a file that is not a zip', () => {
    expect(() => readXlsx(new TextEncoder().encode('<html>Not found</html>'))).toThrow('not a zip file');
  });
});

describe('cell helpers', () => {
  it('turns a cell reference into a column number', () => {
    expect(columnIndex('A1')).toBe(0);
    expect(columnIndex('C12')).toBe(2);
    expect(columnIndex('AA3')).toBe(26);
  });

  it('decodes XML entities', () => {
    expect(decodeXml('&lt;a&gt; &amp; &#38; &#x41; &quot;q&quot; &unknown;')).toBe('<a> & & A "q" &unknown;');
  });

  it('turns Excel day numbers into dates', () => {
    expect(excelDate(25415)).toBe('1969-07-31');
    expect(excelDate(41425)).toBe('2013-05-31');
    expect(excelDate(46327)).toBe('2026-11-01');
  });
});
