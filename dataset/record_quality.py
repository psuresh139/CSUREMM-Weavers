"""Conservative normalization and explicit metadata exceptions."""
from .normalize import colony


def normalize_records(db):
    affected=set()
    for raw, in db.execute('SELECT DISTINCT colony FROM records WHERE colony IS NOT NULL').fetchall():
        clean=colony(raw)
        if clean!=raw:
            affected.update(r[0] for r in db.execute('SELECT DISTINCT domain FROM records WHERE colony=?',(raw,)))
            db.execute('UPDATE records SET colony=? WHERE colony=?',(clean,raw))
    affected.update(r[0] for r in db.execute("SELECT DISTINCT domain FROM records WHERE domain='colony_distances' AND (alias_a IS NOT NULL OR alias_b IS NOT NULL)"))
    db.execute("UPDATE records SET alias_a=NULL,alias_b=NULL WHERE domain='colony_distances'")
    # A compound field value is preserved, never split into invented assignments.
    db.execute('DROP TABLE IF EXISTS record_quality')
    db.execute('''CREATE TABLE record_quality AS
      SELECT record_id,'compound_colony_label' AS code,colony AS detail
      FROM records WHERE colony GLOB '*.*'
      UNION ALL SELECT record_id,'unmapped_colony_label',colony FROM records
      WHERE colony IS NOT NULL AND colony NOT GLOB '[A-Z]*[0-9]'
    ''')
    db.execute('CREATE UNIQUE INDEX record_quality_key ON record_quality(record_id,code)')
    db.commit()
    return sorted(affected)
