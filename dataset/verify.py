"""Verify source hashes, CSV row accounting/CRC, partitions, and release checksums.

Usage: python -m dataset.verify [--output workspace/dataset]
"""
import argparse
import csv
import gzip
import json
import sqlite3
from pathlib import Path
from .build import DATA, OUT, digest
from .accounting import verify_artifacts


def verify_exports(db, output):
    output=Path(output)
    archive_rows=0
    for arc,expected in db.execute('SELECT archive_path,rows FROM source_tables').fetchall():
        with gzip.open(output/arc,'rt',encoding='utf-8',newline='') as f:
            reader=csv.reader(f);header=next(reader);actual=0
            for row in reader:
                if len(row)!=len(header):raise RuntimeError(f'CSV width mismatch: {arc}')
                actual+=1
        if actual!=expected:raise RuntimeError(f'Archive row mismatch: {arc}: {actual} != {expected}')
        archive_rows+=actual
    exported=0
    for p in sorted((output/'detections').glob('year=*/plot=*/*.csv.gz')):
        year=p.parent.parent.name.split('=')[1];plot=p.parent.name.split('=')[1]
        with gzip.open(p,'rt',encoding='utf-8',newline='') as f:
            reader=csv.DictReader(f)
            for row in reader:
                if row['year']!=year or row['plot']!=plot:raise RuntimeError(f'Partition scope mismatch: {p}')
                exported+=1
    expected=db.execute('SELECT count(*) FROM detections').fetchone()[0]
    if exported!=expected:raise RuntimeError(f'Detection export mismatch: {exported} != {expected}')
    for kind,n in db.execute('SELECT domain,count(*) FROM records GROUP BY domain').fetchall():
        actual=db.execute(f'SELECT count(*) FROM "{kind}"').fetchone()[0]
        if actual!=n:raise RuntimeError(f'Typed row mismatch: {kind}: {actual} != {n}')
    return {'source_archive_rows':archive_rows,'exported_detections':exported}


def verify(output=OUT, data=DATA):
    output=Path(output).resolve()
    n=verify_artifacts(output)
    manifest=json.loads((output/'manifest.json').read_text())
    for source in manifest['sources']:
        source_path=(Path(data)/source['path']).resolve()
        if not source_path.is_relative_to(Path(data).resolve()):
            raise ValueError('Invalid source path')
        if digest(source_path)!=source['sha256']:
            raise RuntimeError(f'Original source changed: {source["path"]}')
    db=sqlite3.connect((output/'study.sqlite').as_uri()+'?mode=ro',uri=True)
    try:report=verify_exports(db,output)
    finally:db.close()
    report['verified_artifacts']=n;report['verified_sources']=len(manifest['sources'])
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,default=OUT)
    ap.add_argument('--data', type=Path, default=DATA)
    args=ap.parse_args()
    print(json.dumps(verify(args.output, args.data),indent=2))

if __name__=='__main__':main()
