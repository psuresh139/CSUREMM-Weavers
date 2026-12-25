"""Build the complete study dataset. Usage: python -m dataset.build."""
import argparse
import collections
import csv
import datetime as dt
import gzip
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import sqlite3
import sys
import time

from .io import xlsx_sheets, csv_sheets, scalar
from .normalize import (text, identifier, colony, nest, integer, number, stable_id,
                        date, timestamp, domain, TEST_IDS)

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("WEAVER_INPUT", ROOT / "inputs"))
OUT = ROOT / 'workspace' / 'dataset'
VERSION = 1
EXCLUDE_DIRS = {'.git', '.venv', 'venv', 'env', '__pycache__'}

DDL = '''
CREATE TABLE sources(source_id TEXT PRIMARY KEY,path TEXT UNIQUE,sha256 TEXT,bytes INTEGER,kind TEXT,status TEXT);
CREATE TABLE source_tables(source_id TEXT,sheet TEXT,domain TEXT,archive_path TEXT,rows INTEGER,headers_json TEXT,profile_json TEXT,PRIMARY KEY(source_id,sheet));
CREATE TABLE issues(source_id TEXT,sheet TEXT,source_row INTEGER,code TEXT,detail TEXT);
CREATE TABLE readings(source_id TEXT,sheet TEXT,source_row INTEGER,bird_id TEXT,location_id TEXT,timestamp TEXT,minute TEXT,resolution_s INTEGER,color_alias TEXT,PRIMARY KEY(source_id,sheet,source_row));
CREATE TABLE locations(location_id TEXT PRIMARY KEY,plot TEXT,colony TEXT,nest TEXT,UNIQUE(plot,colony,nest));
CREATE TABLE alias_evidence(source_id TEXT,sheet TEXT,source_row INTEGER,alias_type TEXT,alias TEXT,uid TEXT,bird_id TEXT);
CREATE TABLE records(record_id TEXT PRIMARY KEY,domain TEXT,source_id TEXT,sheet TEXT,source_row INTEGER,year INTEGER,date TEXT,plot TEXT,colony TEXT,nest TEXT,location_id TEXT,bird_id TEXT,alias_a TEXT,alias_b TEXT,nest_attempt_id TEXT,value REAL,attributes_json TEXT);
CREATE TABLE sex_evidence(bird_id TEXT,sex TEXT,source_id TEXT,sheet TEXT,source_row INTEGER);
'''


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def inventory(root, output):
    entries = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDE_DIRS and Path(folder)/d != output and not d.startswith('dataset.building'))
        for name in sorted(files):
            p = Path(folder)/name
            if p.is_symlink():
                continue
            rel = p.relative_to(root).as_posix()
            status = 'available'
            if name.startswith('~$'):
                category, status = 'office_lock', 'excluded'
            elif name.startswith('.'):
                category, status = 'system_or_session', 'excluded'
            else:
                category = 'study_source' if p.suffix.lower() in ('.csv','.xlsx','.rdata','.rds') else 'reference_or_binary'
            entries.append((rel,p.stat().st_size,category,status))
    with (output/'project_inventory.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['path','bytes','category','status']);w.writerows(entries)
    return entries


def add_identity(db, source, sheet, row, rec):
    bid = identifier(rec.get('metal') or rec.get('kring'))
    uid = identifier(rec.get('uid'))
    # Metal-ring namespaces include K, L and XL; temporary nestling IDs remain aliases.
    if bid and not re.fullmatch(r'[A-Z]{1,3}\d+',bid):
        bid = None
    for typ, key in [('metal','metal'),('metal','kring'),('combo','combo'),('combo','color'),
                     ('uid','uid'),('transponder','trans_no'),('transponder','transponder')]:
        a = identifier(rec.get(key))
        if a:
            db.execute('INSERT INTO alias_evidence VALUES(?,?,?,?,?,?,?)',(source,sheet,row,typ,a,uid,bid))
    sex = identifier(rec.get('sex'))
    if bid and sex in ('M','F'):
        db.execute('INSERT INTO sex_evidence VALUES(?,?,?,?,?)',(bid,sex,source,sheet,row))
    return bid


def location(db, plot, col, nst):
    if not (plot and col and nst) or not re.fullmatch(re.escape(plot)+r'\d+',col):
        return None
    lid=stable_id(plot,col,nst)
    db.execute('INSERT OR IGNORE INTO locations VALUES(?,?,?,?)',(lid,plot,col,nst))
    return lid


def ingest_table(db, source, path, sheet, original, names, rows, output):
    kind = 'documentation' if sheet.strip().lower() in {'read me','readme'} else domain(path,names)
    arc = f'staging/{source}/{stable_id(sheet)[:16]}.csv.gz'
    ap=output/arc;ap.parent.mkdir(parents=True,exist_ok=True)
    counts=collections.Counter(); types={n:collections.Counter() for n in names}; missing=collections.Counter()
    batch=[]; issues=[]; count=0
    resolution=1 if '1sec' in path.parts or path.name=='observations_seconds.csv' else 60
    with gzip.open(ap,'wt',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['source_row']+names+['overflow_json'])
        for row, values in rows:
            if not any(text(scalar(v)) for v in values):
                continue
            vals=[scalar(v) for v in values]
            padded=vals[:len(names)]+['']*max(0,len(names)-len(vals))
            extra=vals[len(names):]
            w.writerow([row]+padded+[json.dumps(extra,ensure_ascii=False) if extra else ''])
            rec=dict(zip(names,padded)); count+=1
            for n,v in zip(names,padded):
                if text(v) is None: missing[n]+=1
                else: types[n]['integer' if integer(v) is not None else 'number' if number(v) is not None else 'string']+=1
            if kind=='detections':
                bid=identifier(rec.get('kring'));plot=identifier(rec.get('plot'));col=colony(rec.get('colony'));nst=nest(rec.get('nest'));ts=timestamp(rec)
                reason='test_tag' if bid in TEST_IDS else 'missing_bird_id' if not bid else 'invalid_timestamp' if not ts else 'missing_location' if not all([plot,col,nst]) else None
                if reason:
                    counts[reason]+=1
                    issues.append((source,sheet,row,reason,json.dumps(rec,ensure_ascii=False)))
                else:
                    lid=stable_id(plot,col,nst)
                    # Buffered location and reading inserts keep large streams efficient.
                    batch.append((source,sheet,row,bid,lid,ts,ts[:16],resolution,identifier(rec.get('color'))))
                    counts['accepted']+=1
                    counts['nonzero_seconds']+=ts[-2:]!='00'
                    counts['year_'+ts[:4]]+=1
                    db.execute('INSERT OR IGNORE INTO locations VALUES(?,?,?,?)',(lid,plot,col,nst))
                if len(batch)>=10000:
                    db.executemany('INSERT INTO readings VALUES(?,?,?,?,?,?,?,?,?)',batch);batch.clear()
            else:
                bid=add_identity(db,source,sheet,row,rec)
                plot=identifier(rec.get('plot'));col=colony(rec.get('colony'));nst=nest(rec.get('nest'))
                if col and not plot:
                    match=re.match(r'^([A-Z]+)\d+$',col)
                    if match:plot=match.group(1)
                if kind=='nest_distances':
                    match=re.search(r'(20\d{2})([A-Z]+)(\d+)$',rec.get('matrix_context',''))
                    if match:
                        rec['year']=match.group(1);plot=match.group(2);col=plot+match.group(3)
                lid=location(db,plot,col,nst)
                day=date(rec.get('date') or rec.get('disturbance_date'))
                yr=integer(rec.get('year') or rec.get('year_nstl') or rec.get('period_year')) or (integer(day[:4]) if day else None)
                a=identifier(rec.get('ind1_id') or rec.get('id1') or rec.get('bird1') or rec.get('m'))
                b=identifier(rec.get('ind2_id') or rec.get('id2') or rec.get('bird2') or rec.get('f'))
                db.execute('INSERT INTO records VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (stable_id(source,sheet,row),kind,source,sheet,row,yr,day,plot,col,nst,lid,bid,a,b,text(rec.get('nestid')),number(rec.get('wang') or rec.get('dist_m') or rec.get('rainfall') or rec.get('value')),json.dumps(rec,ensure_ascii=False,separators=(',',':'))))
            if count%100000==0:
                db.commit();print(f'  {sheet}: {count:,} rows',flush=True)
    if batch:db.executemany('INSERT INTO readings VALUES(?,?,?,?,?,?,?,?,?)',batch)
    if issues:db.executemany('INSERT INTO issues VALUES(?,?,?,?,?)',issues)
    profile={'missing':dict(missing),'types':{k:dict(v) for k,v in types.items()},'accounting':dict(counts)}
    db.execute('INSERT INTO source_tables VALUES(?,?,?,?,?,?,?)',(source,sheet,kind,arc,count,json.dumps({'original':[scalar(v) for v in original],'normalized':names}),json.dumps(profile)))
    db.commit();print(f'  {sheet}: {count:,} rows → {kind}',flush=True)


def finalize(db):
    print('Reconciling identities and duplicate observations…',flush=True)
    db.executescript('''
    CREATE INDEX IF NOT EXISTS reading_key ON readings(bird_id,location_id,timestamp);
    CREATE INDEX IF NOT EXISTS reading_minute ON readings(bird_id,location_id,minute,resolution_s);
    CREATE INDEX IF NOT EXISTS alias_uid ON alias_evidence(uid);
    INSERT INTO alias_evidence SELECT source_id,sheet,MIN(source_row),'combo',color_alias,NULL,bird_id
      FROM readings WHERE color_alias IS NOT NULL GROUP BY source_id,sheet,color_alias,bird_id
      HAVING NOT EXISTS (SELECT 1 FROM alias_evidence a WHERE a.source_id=readings.source_id AND a.sheet=readings.sheet AND a.alias_type='combo' AND a.alias=readings.color_alias AND a.bird_id=readings.bird_id);
    INSERT INTO alias_evidence SELECT source_id,sheet,MIN(source_row),'metal',bird_id,NULL,bird_id
      FROM readings GROUP BY source_id,sheet,bird_id
      HAVING NOT EXISTS (SELECT 1 FROM alias_evidence a WHERE a.source_id=readings.source_id AND a.sheet=readings.sheet AND a.alias_type='metal' AND a.alias=readings.bird_id AND a.bird_id=readings.bird_id);
    CREATE INDEX IF NOT EXISTS record_domain ON records(domain);
    CREATE INDEX IF NOT EXISTS record_source ON records(source_id,sheet);
    CREATE INDEX IF NOT EXISTS issue_source ON issues(source_id,sheet);
    CREATE TABLE uid_birds AS SELECT DISTINCT uid,bird_id FROM alias_evidence WHERE uid IS NOT NULL AND bird_id IS NOT NULL;
    CREATE TABLE alias_candidates AS
      SELECT DISTINCT alias_type,alias,bird_id FROM alias_evidence WHERE bird_id IS NOT NULL
      UNION SELECT DISTINCT a.alias_type,a.alias,u.bird_id FROM alias_evidence a JOIN uid_birds u USING(uid);
    CREATE INDEX IF NOT EXISTS candidate_alias ON alias_candidates(alias);
    CREATE TABLE aliases AS SELECT alias_type,alias,COUNT(DISTINCT bird_id) AS candidate_count,
      CASE WHEN COUNT(DISTINCT bird_id)=1 THEN MIN(bird_id) END AS bird_id,
      CASE WHEN COUNT(DISTINCT bird_id)=1 THEN 'resolved' ELSE 'ambiguous' END AS status
      FROM alias_candidates GROUP BY alias_type,alias;
    CREATE TABLE alias_lookup AS SELECT alias,CASE WHEN COUNT(DISTINCT bird_id)=1 THEN MIN(bird_id) END AS bird_id,
      COUNT(DISTINCT bird_id) AS candidate_count FROM alias_candidates GROUP BY alias;
    CREATE UNIQUE INDEX IF NOT EXISTS alias_lookup_key ON alias_lookup(alias);
    CREATE TABLE fine_minutes AS SELECT DISTINCT bird_id,location_id,minute FROM readings WHERE resolution_s=1;
    CREATE UNIQUE INDEX IF NOT EXISTS fine_key ON fine_minutes(bird_id,location_id,minute);
    CREATE TABLE detections AS
      SELECT bird_id,location_id,timestamp,minute,MIN(resolution_s) AS resolution_s,COUNT(*) AS source_row_count,
      COUNT(DISTINCT source_id) AS source_count
      FROM readings r WHERE resolution_s=1 OR NOT EXISTS
      (SELECT 1 FROM fine_minutes f WHERE f.bird_id=r.bird_id AND f.location_id=r.location_id AND f.minute=r.minute)
      GROUP BY bird_id,location_id,timestamp,minute;
    CREATE UNIQUE INDEX IF NOT EXISTS detection_key ON detections(bird_id,location_id,timestamp);
    CREATE INDEX IF NOT EXISTS detection_time ON detections(timestamp,bird_id,location_id);
    CREATE TABLE bird_uid_links AS SELECT bird_id,COUNT(DISTINCT uid) AS uid_count,
      CASE WHEN COUNT(DISTINCT uid)=1 THEN MIN(uid) END AS canonical_uid
      FROM uid_birds GROUP BY bird_id;
    CREATE TABLE individuals AS SELECT uid,COUNT(DISTINCT bird_id) AS ring_count FROM uid_birds GROUP BY uid;
    CREATE UNIQUE INDEX IF NOT EXISTS individual_key ON individuals(uid);
    CREATE TABLE birds AS SELECT b.bird_id,u.canonical_uid,
      CASE WHEN u.uid_count=1 THEN 'resolved' WHEN u.uid_count>1 THEN 'ambiguous' ELSE 'unknown' END AS uid_status,
      CASE WHEN COUNT(DISTINCT s.sex)=1 THEN MIN(s.sex) END AS sex,
      CASE WHEN COUNT(DISTINCT s.sex)>1 THEN 'conflict' WHEN COUNT(s.sex)>0 THEN 'resolved' ELSE 'unknown' END AS sex_status,
      CASE WHEN b.bird_id='TEST_TAG' THEN 1 ELSE 0 END AS is_test_tag
      FROM (SELECT bird_id FROM readings UNION SELECT bird_id FROM alias_candidates) b
      LEFT JOIN sex_evidence s USING(bird_id) LEFT JOIN bird_uid_links u USING(bird_id) GROUP BY b.bird_id;
    CREATE UNIQUE INDEX IF NOT EXISTS bird_key ON birds(bird_id);
    CREATE TABLE bird_day AS SELECT d.bird_id,l.plot,substr(d.timestamp,1,10) AS date,
      MIN(d.timestamp) AS first_detection,MAX(d.timestamp) AS last_detection,
      COUNT(*) AS n_detections,COUNT(DISTINCT d.location_id) AS n_locations,
      SUM(d.resolution_s=1) AS n_second_resolution,SUM(d.resolution_s=60) AS n_minute_resolution
      FROM detections d JOIN locations l USING(location_id) GROUP BY d.bird_id,l.plot,substr(d.timestamp,1,10);
    CREATE TABLE location_day AS SELECT d.location_id,substr(d.timestamp,1,10) AS date,
      COUNT(*) AS n_detections,COUNT(DISTINCT d.bird_id) AS n_birds,MIN(d.timestamp) AS first_detection,
      MAX(d.timestamp) AS last_detection FROM detections d GROUP BY d.location_id,substr(d.timestamp,1,10);
    CREATE VIEW detection_provenance AS SELECT r.*,
      CASE WHEN r.resolution_s=60 AND EXISTS (SELECT 1 FROM fine_minutes f WHERE f.bird_id=r.bird_id AND f.location_id=r.location_id AND f.minute=r.minute)
        THEN 'superseded_by_second_resolution' ELSE 'canonical_support' END AS disposition FROM readings r;
    CREATE VIEW canonical_detections AS SELECT d.*,l.plot,l.colony,l.nest,CAST(substr(d.timestamp,1,4) AS INTEGER) AS year,
      substr(d.timestamp,1,10) AS date,substr(d.timestamp,12) AS time,
      CASE WHEN substr(d.timestamp,12)>='06:30:00' AND substr(d.timestamp,12)<'18:00:00' THEN 'daytime' ELSE 'nighttime' END AS period,
      CASE WHEN substr(d.timestamp,12)<'06:30:00' THEN date(substr(d.timestamp,1,10),'-1 day') ELSE substr(d.timestamp,1,10) END AS behavioral_date
      FROM detections d JOIN locations l USING(location_id);
    CREATE VIEW resolved_records AS SELECT r.*,a.bird_id AS bird_a,b.bird_id AS bird_b,
      CASE WHEN r.alias_a IS NULL THEN 'not_applicable' WHEN a.bird_id IS NOT NULL THEN 'resolved' WHEN a.candidate_count>1 THEN 'ambiguous' ELSE 'unmapped' END AS alias_a_status,
      CASE WHEN r.alias_b IS NULL THEN 'not_applicable' WHEN b.bird_id IS NOT NULL THEN 'resolved' WHEN b.candidate_count>1 THEN 'ambiguous' ELSE 'unmapped' END AS alias_b_status
      FROM records r LEFT JOIN alias_lookup a ON a.alias=CASE WHEN r.domain='genetic_relatedness' AND instr(r.alias_a,'_')>0 THEN substr(r.alias_a,instr(r.alias_a,'_')+1) ELSE r.alias_a END
      LEFT JOIN alias_lookup b ON b.alias=CASE WHEN r.domain='genetic_relatedness' AND instr(r.alias_b,'_')>0 THEN substr(r.alias_b,instr(r.alias_b,'_')+1) ELSE r.alias_b END;
    ''')
    for kind, in db.execute('SELECT DISTINCT domain FROM records').fetchall():
        db.execute(f'CREATE VIEW "{kind}" AS SELECT * FROM resolved_records WHERE domain=?'.replace('domain=?',"domain='"+kind+"'"))
    db.commit()


def export_query(db, query, path, params=()):
    path.parent.mkdir(parents=True,exist_ok=True)
    cursor=db.execute(query,params)
    with gzip.open(path,'wt',encoding='utf-8',newline='') if path.suffix=='.gz' else path.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow([c[0] for c in cursor.description]);w.writerows(cursor)


def export(db, output):
    print('Exporting machine-readable tables and annual detection partitions…',flush=True)
    schemas={}
    names=[r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view') ORDER BY name")]
    for name in names:
        schemas[name]=[{'name':r[1],'sqlite_type':r[2],'not_null':bool(r[3]),'primary_key_order':r[5]} for r in db.execute(f'PRAGMA table_info("{name}")')]
        if name not in {'readings','detections','fine_minutes','detection_provenance','canonical_detections','records','resolved_records','alias_evidence'}:
            export_query(db,f'SELECT * FROM "{name}"',output/'tables'/f'{name}.csv.gz')
    partitions=db.execute('SELECT DISTINCT year,plot FROM canonical_detections ORDER BY year,plot').fetchall()
    for year,plot in partitions:
        export_query(db,'SELECT * FROM canonical_detections WHERE timestamp>=? AND timestamp<? AND plot=? ORDER BY timestamp,bird_id,location_id',output/'detections'/f'year={year}'/f'plot={plot}'/'detections.csv.gz',(f'{year}-01-01',f'{year+1}-01-01',plot))
    (output/'schemas.json').write_text(json.dumps(schemas,indent=2))


def validate(db, output):
    print('Validating source accounting, canonical uniqueness, and references…',flush=True)
    checks={}
    def check(name,query,expected=0):
        value=db.execute(query).fetchone()[0];print(f'  {name}: {value}',flush=True);checks[name]={'actual':value,'expected':expected,'passed':value==expected}
    check('sqlite_integrity', 'PRAGMA integrity_check','ok')
    check('reading_location_orphans','SELECT count(*) FROM readings r LEFT JOIN locations l USING(location_id) WHERE l.location_id IS NULL')
    check('detection_bird_orphans','SELECT count(*) FROM detections d LEFT JOIN birds b USING(bird_id) WHERE b.bird_id IS NULL')
    check('duplicate_canonical_keys','SELECT count(*) FROM (SELECT bird_id,location_id,timestamp,count(*) n FROM detections GROUP BY 1,2,3 HAVING n>1)')
    check('test_tags_in_canonical','SELECT count(*) FROM detections WHERE bird_id="TEST_TAG"')
    check('minute_second_overlap','SELECT count(*) FROM detections d JOIN fine_minutes f USING(bird_id,location_id,minute) WHERE d.resolution_s=60')
    check('unaccounted_logger_rows', '''SELECT count(*) FROM source_tables st WHERE domain='detections' AND rows !=
      (SELECT count(*) FROM readings r WHERE r.source_id=st.source_id AND r.sheet=st.sheet)+
      (SELECT count(*) FROM issues i WHERE i.source_id=st.source_id AND i.sheet=st.sheet)''')
    check('unaccounted_metadata_rows', '''SELECT count(*) FROM source_tables st WHERE domain!='detections' AND rows !=
      (SELECT count(*) FROM records r WHERE r.source_id=st.source_id AND r.sheet=st.sheet)''')
    check('ambiguous_aliases_assigned','SELECT count(*) FROM aliases WHERE candidate_count>1 AND bird_id IS NOT NULL')
    counts={name:db.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0] for name in ['sources','source_tables','readings','detections','birds','locations','records','issues','bird_day','location_day']}
    counts['superseded_minute_rows']=db.execute('SELECT count(*) FROM detection_provenance WHERE disposition="superseded_by_second_resolution"').fetchone()[0]
    counts['ambiguous_aliases']=db.execute('SELECT count(*) FROM aliases WHERE status="ambiguous"').fetchone()[0]
    counts['sex_conflicts']=db.execute('SELECT count(*) FROM birds WHERE sex_status="conflict"').fetchone()[0]
    report={'schema_version':VERSION,'checks':checks,'counts':counts,'passed':all(c['passed'] for c in checks.values()),'time_basis':'Local source wall-clock; timezone not established. No UTC conversion.', 'canonical_policy':'Deduplicate exact bird/location/timestamp readings; prefer second-resolution records over minute records in the same bird/location/minute; retain uncovered minute records.'}
    (output/'validation.json').write_text(json.dumps(report,indent=2))
    if not report['passed']:
        raise RuntimeError('Validation failed: '+json.dumps(checks))
    return report


def build(data=DATA, output=OUT, resume=False):
    data=Path(data).resolve();output=Path(output).resolve()
    if not data.is_dir():
        raise FileNotFoundError(data)
    if output.is_relative_to(data):
        raise ValueError("Choose an output directory outside the input tree")
    tmp=output.with_name(output.name+'.building')
    if output.exists():
        raise FileExistsError(f'{output} already exists. Validate it with --validate; choose another --output for a rebuild.')
    if tmp.exists() and not resume:
        raise FileExistsError(f'{tmp} exists; use --resume to continue or choose another --output.')
    tmp.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(tmp/'study.sqlite')
    db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=NORMAL');db.execute('PRAGMA cache_size=-64000')
    if not resume:
        db.executescript(DDL)
    inventory(data,tmp)
    files=sorted(p for p in data.rglob('*') if p.is_file() and not p.is_symlink() and not any(part.startswith('.') for part in p.relative_to(data).parts) and not p.name.startswith('~$'))
    for p in files:
        rel=p.relative_to(data).as_posix()
        sid=stable_id(rel)
        done=db.execute('SELECT status FROM sources WHERE source_id=?',(sid,)).fetchone()
        sha=digest(p)
        if done and done[0] in ('complete','preserved_original'):
            old=db.execute('SELECT sha256 FROM sources WHERE source_id=?',(sid,)).fetchone()[0]
            if sha!=old:raise RuntimeError(f'Source changed during resume: {p}')
            continue
        if done:
            old=db.execute('SELECT sha256 FROM sources WHERE source_id=?',(sid,)).fetchone()[0]
            if sha!=old:raise RuntimeError(f'Source changed during resume: {p}')
            for table in ['source_tables','issues','readings','alias_evidence','records','sex_evidence']:
                db.execute(f'DELETE FROM {table} WHERE source_id=?',(sid,))
            db.execute('DELETE FROM sources WHERE source_id=?',(sid,));db.commit()
        if p.suffix.lower() not in ('.xlsx','.csv','.rdata','.rds'):
            db.execute('INSERT INTO sources VALUES(?,?,?,?,?,?)',(sid,rel,sha,p.stat().st_size,'reference_or_binary','preserved_original'));db.commit();continue
        print(f'Ingesting {rel}',flush=True)
        db.execute('INSERT INTO sources VALUES(?,?,?,?,?,?)',(sid,rel,sha,p.stat().st_size,'tabular','in_progress'));db.commit()
        if p.suffix.lower() in ('.rdata','.rds'):
            from .r_sources import r_sheets
            sheets=r_sheets(p,tmp/'r_intermediate'/sid)
        else:
            sheets=xlsx_sheets(p) if p.suffix.lower()=='.xlsx' else csv_sheets(p)
        for sheet,original,names,rows in sheets:
            ingest_table(db,sid,p,sheet,original,names,rows,tmp)
        db.execute('UPDATE sources SET status="complete" WHERE source_id=?',(sid,));db.commit()
    base={'sources','source_tables','issues','readings','locations','alias_evidence','records','sex_evidence'}
    objects=db.execute("SELECT name,type FROM sqlite_master WHERE type IN ('table','view')").fetchall()
    for name,typ in sorted(objects,key=lambda x:x[1]!='view'):
        if name not in base and not name.startswith('sqlite_'):
            db.execute(f'DROP {typ.upper()} \"{name}\"')
    db.commit()
    finalize(db)
    from .record_quality import normalize_records
    normalize_records(db)
    from .curate import curate
    curate(db)
    report=validate(db,tmp)
    export(db,tmp)
    source_manifest=[dict(zip(['source_id','path','sha256','bytes','kind','status'],r)) for r in db.execute('SELECT * FROM sources ORDER BY path')]
    (tmp/'manifest.json').write_text(json.dumps({'schema_version':VERSION,'built_at_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'sources':source_manifest,'validation':'validation.json','database':'study.sqlite','schemas':'schemas.json','data_package':'data_package.json','artifact_manifest':'artifact_manifest.json'},indent=2))
    from .accounting import accounting, artifacts
    accounting(db,tmp)
    from .descriptor import describe
    describe(db,tmp)
    db.execute('PRAGMA wal_checkpoint(TRUNCATE)');db.close()
    artifacts(tmp)
    tmp.rename(output)
    print(json.dumps(report['counts'],indent=2),flush=True)
    print(f'COMPLETE: {output}',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=DATA);ap.add_argument('--output',type=Path,default=OUT)
    ap.add_argument('--resume',action='store_true');ap.add_argument('--validate',action='store_true')
    args=ap.parse_args()
    if args.validate:
        db=sqlite3.connect(f'file:{args.output}/study.sqlite?mode=ro',uri=True)
        print(json.dumps(validate(db,args.output),indent=2));db.close()
    else:build(args.data,args.output,args.resume)

if __name__=='__main__':main()
