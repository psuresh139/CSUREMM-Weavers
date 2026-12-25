"""Conservative normalization: missing, ambiguous, and excluded values stay explicit."""
import datetime as dt
import hashlib
import re

MISSING = {'', 'nan', 'none', 'null', 'na', 'n/a'}
TEST_IDS = {'TEST_TAG'}


def text(value):
    s = str(value if value is not None else '').strip()
    return None if s.lower() in MISSING else s


def identifier(value):
    v = text(value)
    return v.upper() if v else None


def colony(value):
    v = identifier(value)
    if not v: return None
    v=re.sub(r'[\s_-]', '', v)
    match=re.fullmatch(r'([A-Z]+)(\d+)',v)
    return match.group(1)+match.group(2).zfill(2) if match else v


def nest(value):
    v = identifier(value)
    if v and re.fullmatch(r'\d+(\.0+)?', v):
        return str(int(float(v)))
    return v


def integer(value):
    try:
        f = float(value)
        return int(f) if f.is_integer() else None
    except (TypeError, ValueError):
        return None


def number(value):
    try:
        f = float(value)
        return f if abs(f) != float('inf') and f == f else None
    except (ValueError, TypeError):
        return None


def stable_id(*parts):
    return hashlib.sha256('\x1f'.join(str(p or '') for p in parts).encode()).hexdigest()


def date(value):
    v = text(value)
    if not v:
        return None
    for fmt in ('%Y-%m-%d', '%Y/%m/%d'):
        try:
            return dt.datetime.strptime(v[:10],fmt).date().isoformat()
        except ValueError:
            continue
    candidates=[]
    for fmt in ('%m/%d/%Y', '%d/%m/%Y'):
        try:
            candidates.append(dt.datetime.strptime(v[:10], fmt).date().isoformat())
        except ValueError:
            continue
    unique=set(candidates)
    return next(iter(unique)) if len(unique)==1 else None



def timestamp(record):
    """Return local ISO timestamp from Date + Time, without invented timezone."""
    day = date(record.get('date'))
    tm = text(record.get('time'))
    if day and tm:
        tm = tm.rsplit('T', 1)[-1].rsplit(' ', 1)[-1]
        try:
            value = dt.datetime.fromisoformat(day + 'T' + tm)
            if value.tzinfo is None:
                return value.isoformat(timespec='seconds')
        except ValueError:
            pass
    for name in ('timestamp', 'timestamp_1m'):
        raw = text(record.get(name))
        if raw:
            try:
                value = dt.datetime.fromisoformat(raw.replace(' ', 'T'))
                if value.tzinfo is None:
                    return value.isoformat(timespec='seconds')
            except ValueError:
                pass
    return None


def domain(path, columns):
    name = path.name.lower()
    cols = set(columns)
    if {'date', 'time', 'kring', 'plot', 'colony', 'nest'} <= cols:
        return 'detections'
    if 'nest_a' in cols and 'matrix_context' in cols:
        return 'nest_distances'
    if 'sampling_duration' in name:
        return 'sampling_effort'
    if 'breeding' in name and 'fledge' in cols:
        return 'breeding_observations'
    if 'pairs_nest' in name and 'm' in cols:
        return 'nest_parent_records'
    if 'nestling list' in name:
        return 'nestlings'
    if 'banding' in name:
        return 'banding_records'
    if 'sex_labels' in name:
        return 'sex_records'
    if 'relatedness' in name:
        return 'genetic_relatedness'
    if {'colony1', 'colony2', 'dist_m'} <= cols:
        return 'colony_distances'
    if 'rainfall' in name:
        return 'rainfall_records'
    if 'measurement' in name:
        return 'colony_measurements'
    if 'disturbance' in name:
        return 'disturbances'
    if 'Index' in path.parts:
        return 'identity_records'
    if 'metadata' in path.parts:
        return 'documentation'
    return 'legacy_derived_records'
