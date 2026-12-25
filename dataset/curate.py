"""Materialize wide, typed domain tables while retaining unmodified source attributes."""
import collections
import json
import sqlite3
from .normalize import text, integer, number

COMMON = ['record_id','source_id','sheet','source_row','year','date','plot','colony','nest','location_id','bird_id','alias_a','alias_b','nest_attempt_id','value','bird_a','bird_b','alias_a_status','alias_b_status']


def curate(db, domains=None):
    domains=domains if domains is not None else [r[0] for r in db.execute('SELECT DISTINCT domain FROM records ORDER BY domain')]
    for domain in domains:
        print(f'Curating typed domain table: {domain}',flush=True)
        profiles=db.execute('SELECT headers_json,profile_json FROM source_tables WHERE domain=?',(domain,)).fetchall()
        columns=[];types=collections.defaultdict(set)
        for headers,profile in profiles:
            for key in json.loads(headers)['normalized']:
                if key not in columns:columns.append(key)
            for key,counts in json.loads(profile)['types'].items():
                types[key].update(k for k,v in counts.items() if v)
        # Observed numeric fields become numeric; mixed or identifier-like columns
        # retain strings. Always retain the staging archive for exact original values.
        datatype={}
        for key in columns:
            identifier_like=any(part in key for part in ('id','ring','combo','metal','nest','colony','trans','year','month','date','time','no_'))
            datatype[key]='TEXT' if identifier_like or not types[key] or 'string' in types[key] else 'REAL' if 'number' in types[key] else 'INTEGER'
        destination={k:'source_'+k if k in COMMON else k for k in columns}
        # Make a rare source_-prefixed input collision explicit as well.
        used=set(COMMON)
        for key in columns:
            name=destination[key]
            while name in used:name='source_'+name
            destination[key]=name;used.add(name)
        temp='curated_'+domain
        db.execute(f'DROP TABLE IF EXISTS "{temp}"')
        common_types={'source_row':'INTEGER','year':'INTEGER','value':'REAL'}
        defs=[f'"{c}" {common_types.get(c,"TEXT")}' + (' PRIMARY KEY' if c=='record_id' else '') for c in COMMON]
        defs += [f'"{destination[c]}" {datatype[c]}' for c in columns]
        db.execute(f'CREATE TABLE "{temp}" ({",".join(defs)})')
        cur=db.execute('SELECT '+','.join(COMMON)+',attributes_json FROM resolved_records WHERE domain=?',(domain,))
        batch=[]
        for row in cur:
            attrs=json.loads(row[-1]);values=[]
            for key in columns:
                raw=attrs.get(key)
                values.append(integer(raw) if datatype[key]=='INTEGER' else number(raw) if datatype[key]=='REAL' else text(raw))
            batch.append(tuple(row[:-1])+tuple(values))
            if len(batch)>=10000:
                db.executemany(f'INSERT INTO "{temp}" VALUES({",".join("?" for _ in batch[0])})',batch);batch.clear()
        if batch:db.executemany(f'INSERT INTO "{temp}" VALUES({",".join("?" for _ in batch[0])})',batch)
        obj=db.execute('SELECT type FROM sqlite_master WHERE name=?',(domain,)).fetchone()
        if obj:db.execute(f'DROP {obj[0].upper()} "{domain}"')
        db.execute(f'ALTER TABLE "{temp}" RENAME TO "{domain}"')
        db.execute(f'CREATE INDEX "{domain}_source" ON "{domain}"(source_id,sheet,source_row)')
        db.commit()
    return domains
