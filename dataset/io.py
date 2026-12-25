"""Streaming XLSX/CSV readers. Read populated XML rows, not Excel's formatting extent."""
import csv
import datetime as dt
import re
import posixpath
import xml.etree.ElementTree as ET
from zipfile import ZipFile
from openpyxl.styles.numbers import BUILTIN_FORMATS, is_date_format
from openpyxl.utils.datetime import from_excel, WINDOWS_EPOCH, MAC_EPOCH

NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'


def clean_header(value, index):
    text = re.sub(r'[^\w]+', '_', str(value or '').strip().lower()).strip('_')
    return text or f'unnamed_{index + 1}'


def headers(values):
    seen = {}
    out = []
    for i, v in enumerate(values):
        h = clean_header(v, i)
        seen[h] = seen.get(h, 0) + 1
        out.append(h if seen[h] == 1 else f'{h}__{seen[h]}')
    return out


def scalar(v):
    if isinstance(v, (dt.datetime, dt.date, dt.time)):
        return v.isoformat()
    if v is None:
        return ''
    return str(v)


def col_index(ref):
    n = 0
    for c in re.match(r'[A-Z]+', ref).group():
        n = n * 26 + ord(c) - 64
    return n - 1


def xlsx_sheets(path):
    """Yield (sheet name, original headers, normalized headers, row iterator).

    Data values follow cached Excel results. Original workbooks remain authoritative
    for formulas, display formats, annotations, and merged-cell presentation.
    """
    with ZipFile(path) as z:
        shared = []
        if 'xl/sharedStrings.xml' in z.namelist():
            with z.open('xl/sharedStrings.xml') as f:
                for _, el in ET.iterparse(f, events=('end',)):
                    if el.tag == NS + 'si':
                        shared.append(''.join(t.text or '' for t in el.iter(NS + 't')))
                        el.clear()
        styles = ET.fromstring(z.read('xl/styles.xml')) if 'xl/styles.xml' in z.namelist() else None
        custom = {} if styles is None else {int(e.attrib['numFmtId']): e.attrib['formatCode'] for e in styles.findall(f'{NS}numFmts/{NS}numFmt')}
        date_styles = set()
        if styles is not None:
            for i, e in enumerate(styles.findall(f'{NS}cellXfs/{NS}xf')):
                fid = int(e.attrib.get('numFmtId', 0))
                if is_date_format(custom.get(fid, BUILTIN_FORMATS.get(fid, ''))):
                    date_styles.add(i)
        workbook = ET.fromstring(z.read('xl/workbook.xml'))
        prop = workbook.find(NS + 'workbookPr')
        epoch = MAC_EPOCH if prop is not None and prop.attrib.get('date1904') in ('1', 'true') else WINDOWS_EPOCH
        rels = ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        lookup = {r.attrib['Id']: r.attrib['Target'] for r in rels}
        for sheet in workbook.findall(f'{NS}sheets/{NS}sheet'):
            rid = sheet.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']
            target = lookup[rid]
            target = target.lstrip('/') if target.startswith('/') else posixpath.normpath('xl/' + target)
            def rows(target=target):
                with z.open(target) as f:
                    parent = None
                    for event, el in ET.iterparse(f, events=('start','end')):
                        if event == 'start':
                            if el.tag == NS + 'sheetData': parent = el
                            continue
                        if el.tag != NS + 'row':
                            continue
                        cells = {}
                        for c in el.findall(NS + 'c'):
                            idx = col_index(c.attrib['r'])
                            typ = c.attrib.get('t')
                            v = c.find(NS + 'v')
                            value = None if v is None else v.text
                            if typ == 'inlineStr':
                                value = ''.join(t.text or '' for t in c.iter(NS + 't'))
                            elif typ == 's' and value is not None:
                                value = shared[int(value)]
                            elif typ == 'b' and value is not None:
                                value = int(value)
                            elif typ not in ('str', 'e', 'd') and value is not None:
                                number = float(value)
                                if int(c.attrib.get('s', 0)) in date_styles:
                                    try:
                                        value = from_excel(number, epoch)
                                    except (ValueError, OverflowError):
                                        value = number
                                else:
                                    value = int(number) if number.is_integer() else number
                            cells[idx] = value
                        number = int(el.attrib.get('r', 0))
                        if any(v is not None and str(v).strip() != '' for v in cells.values()):
                            yield number, [cells.get(i) for i in range(max(cells, default=-1) + 1)]
                        el.clear()
                        if parent is not None: parent.clear()
            it = rows()
            first = next(it, None)
            if first is not None:
                original = first[1]
                yield sheet.attrib['name'], original, headers(original), it


def csv_sheets(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        sample = f.read(16384)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=',\t;')
        except csv.Error:
            dialect = csv.excel
        reader = csv.reader(f, dialect)
        original = next(reader, [])
        yield 'csv', original, headers(original), enumerate(reader, 2)
