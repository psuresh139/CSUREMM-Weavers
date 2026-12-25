"""Read canonical tables without materializing the entire study in RAM."""
from contextlib import contextmanager
from pathlib import Path
import sqlite3

DEFAULT_DATABASE=Path(__file__).resolve().parents[1]/'workspace'/'dataset'/'study.sqlite'

@contextmanager
def connect(path=DEFAULT_DATABASE):
    path=Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Build the canonical dataset first: {path}')
    db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)
    try:
        yield db
    finally:
        db.close()


def detections(year=None, plot=None, period=None, chunksize=100000, database=DEFAULT_DATABASE):
    """Yield pandas chunks. Dates/times are local source values, not assumed UTC."""
    import pandas as pd
    clauses=[];params=[]
    if year is not None:
        year=int(year);clauses.extend(['timestamp>=?','timestamp<?']);params.extend([f'{year}-01-01',f'{year+1}-01-01'])
    for col,val in [('plot',plot),('period',period)]:
        if val is not None:
            if col=='period' and val not in ('daytime','nighttime'):
                raise ValueError('period must be daytime or nighttime')
            clauses.append(f'{col}=?');params.append(val)
    query='SELECT * FROM canonical_detections'
    if clauses:query+=' WHERE '+' AND '.join(clauses)
    query+=' ORDER BY timestamp,bird_id,location_id'
    with connect(database) as db:
        yield from pd.read_sql_query(query,db,params=params,chunksize=chunksize)


def logger_frame(year=None, plot=None, period=None, database=DEFAULT_DATABASE):
    """Explicit adapter to the current graph pipeline's internal logger schema.

    Prefer a scoped call; loading the whole second-resolution study is expensive.
    This does not rebuild or validate legacy social graphs.
    """
    import pandas as pd
    parts=[]
    for chunk in detections(year,plot,period,database=database):
        chunk=chunk.rename(columns={'nest':'nest_id'})
        sec=pd.to_timedelta(chunk['time']).dt.total_seconds().astype(int)
        chunk['_sec']=sec
        parts.append(chunk[['plot','colony','date','nest_id','bird_id','_sec','timestamp','resolution_s','location_id','behavioral_date']])
    return pd.concat(parts,ignore_index=True) if parts else pd.DataFrame(columns=['plot','colony','date','nest_id','bird_id','_sec','timestamp','resolution_s','location_id','behavioral_date'])


def table(name, chunksize=100000, database=DEFAULT_DATABASE):
    """Yield any documented domain/dimension table as pandas chunks."""
    import pandas as pd
    with connect(database) as db:
        available={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")}
        if name not in available:
            raise ValueError(f'Unknown dataset table: {name}')
        yield from pd.read_sql_query('SELECT * FROM "'+name.replace('"','""')+'"',db,chunksize=chunksize)


def source_table(source_id, sheet, chunksize=100000, database=DEFAULT_DATABASE):
    """Read a complete source sheet, including extra fields not in canonical readings.

    Values are strings so source identifiers/zero-padding survive. source_row joins
    directly to readings or records; canonical normalized fields live in those tables.
    """
    import pandas as pd
    database=Path(database).resolve()
    with connect(database) as db:
        row=db.execute('SELECT archive_path FROM source_tables WHERE source_id=? AND sheet=?',(source_id,sheet)).fetchone()
    if row is None:
        raise ValueError('Unknown source/sheet pair')
    archive=(database.parent/row[0]).resolve()
    if not archive.is_relative_to(database.parent):
        raise ValueError('Invalid source archive path')
    yield from pd.read_csv(archive,dtype=str,keep_default_na=False,chunksize=chunksize)
