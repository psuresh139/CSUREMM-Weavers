"""Release-level accounting, duplicate summaries, and artifact integrity manifest."""
import csv
import json
from pathlib import Path
from .build import digest, export_query


def accounting(db, output):
    output=Path(output)
    export_query(db,'''SELECT s.path,t.sheet,t.domain,t.rows,
      CASE WHEN t.domain='detections' THEN (SELECT count(*) FROM readings r WHERE r.source_id=t.source_id AND r.sheet=t.sheet) ELSE t.rows END AS accepted_rows,
      (SELECT count(*) FROM issues i WHERE i.source_id=t.source_id AND i.sheet=t.sheet) AS excluded_rows,
      t.archive_path FROM source_tables t JOIN sources s USING(source_id) ORDER BY s.path,t.sheet''',output/'source_accounting.csv')
    export_query(db,'''SELECT year,plot,resolution_s,COUNT(*) AS canonical_detections,COUNT(DISTINCT bird_id) AS bird_ids,
      COUNT(DISTINCT location_id) AS locations FROM canonical_detections GROUP BY year,plot,resolution_s ORDER BY year,plot,resolution_s''',output/'detection_coverage.csv')
    export_query(db,'''SELECT s.path,i.code,count(*) AS n_rows FROM issues i JOIN sources s USING(source_id)
      GROUP BY s.path,i.code ORDER BY s.path,i.code''',output/'exclusion_summary.csv')
    export_query(db,'''SELECT d.year,d.plot,count(*) AS unique_observations,sum(d.source_row_count) AS supporting_rows,
      sum(d.source_row_count)-count(*) AS exact_duplicate_supporting_rows FROM canonical_detections d GROUP BY d.year,d.plot ORDER BY d.year,d.plot''',output/'duplicate_summary.csv')
    source_count=db.execute('SELECT count(*) FROM sources').fetchone()[0]
    counts={r[0]:r[1] for r in db.execute('SELECT domain,sum(rows) FROM source_tables GROUP BY domain')}
    report={'sources':source_count,'domains_source_rows':counts,
      'alias_status_counts':dict(db.execute('SELECT status,count(*) FROM aliases GROUP BY status').fetchall()),
      'sex_status_counts':dict(db.execute('SELECT sex_status,count(*) FROM birds GROUP BY sex_status').fetchall()),
      'record_alias_status_counts':[{'domain':r[0],'alias_a_status':r[1],'alias_b_status':r[2],'rows':r[3]} for r in db.execute('SELECT domain,alias_a_status,alias_b_status,count(*) FROM resolved_records GROUP BY 1,2,3')],
      'important_limits':['Local timezone remains unspecified in source data.','Detection absence is not sensor uptime or bird absence.','Ambiguous ring/color/UID links remain unresolved.','Parent records are not automatically certified individual breeding outcomes.','Legacy graph/ML outputs have not been rebuilt.']}
    (output/'quality_report.json').write_text(json.dumps(report,indent=2))


def artifacts(output):
    output=Path(output)
    entries=[]
    for p in sorted(output.rglob('*')):
        if p.is_file() and p.name not in {'artifact_manifest.json','study.sqlite-wal','study.sqlite-shm'}:
            entries.append({'path':p.relative_to(output).as_posix(),'bytes':p.stat().st_size,'sha256':digest(p)})
    (output/'artifact_manifest.json').write_text(json.dumps({'artifacts':entries},indent=2))
    return len(entries)


def verify_artifacts(output):
    output=Path(output);manifest=json.loads((output/'artifact_manifest.json').read_text())
    for item in manifest['artifacts']:
        p=output/item['path']
        if not p.is_file() or p.stat().st_size!=item['bytes'] or digest(p)!=item['sha256']:
            raise RuntimeError(f'Artifact integrity failure: {p}')
    return len(manifest['artifacts'])
