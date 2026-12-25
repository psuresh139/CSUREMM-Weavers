"""Machine-readable dataset contract: keys, relations, types, time semantics, resources."""
import json

KEYS={
    'sources':['source_id'],'source_tables':['source_id','sheet'],
    'readings':['source_id','sheet','source_row'],
    'detections':['bird_id','location_id','timestamp'],
    'canonical_detections':['bird_id','location_id','timestamp'],
    'birds':['bird_id'],'locations':['location_id'],'individuals':['uid'],
    'record_quality':['record_id','code'],'records':['record_id'],'aliases':['alias_type','alias'],
    'alias_lookup':['alias'],'bird_day':['bird_id','plot','date'],
    'location_day':['location_id','date']}
RELATIONS=[
    {'table':'readings','fields':['source_id'],'references':{'table':'sources','fields':['source_id']}},
    {'table':'readings','fields':['location_id'],'references':{'table':'locations','fields':['location_id']}},
    {'table':'detections','fields':['bird_id'],'references':{'table':'birds','fields':['bird_id']}},
    {'table':'detections','fields':['location_id'],'references':{'table':'locations','fields':['location_id']}},
    {'table':'records','fields':['source_id'],'references':{'table':'sources','fields':['source_id']}}]


def describe(db,output):
    schema=json.loads((output/'schemas.json').read_text())
    resources=[]
    for name,cols in schema.items():
        arc=output/'tables'/f'{name}.csv.gz'
        resource={'name':name,'database':'study.sqlite','table':name,'columns':cols}
        if name in KEYS:resource['primary_key']=KEYS[name]
        if arc.exists():resource['csv']=arc.relative_to(output).as_posix()
        if name=='canonical_detections':resource['csv_partition_pattern']='detections/year={year}/plot={plot}/detections.csv.gz'
        resources.append(resource)
    descriptor={
        'name':'weaver-bird-study','schema_version':1,'database_format':'SQLite 3',
        'csv_encoding':'UTF-8','csv_compression':'gzip','csv_null':'empty field',
        'time':{'timestamp_format':'YYYY-MM-DDTHH:MM:SS','timezone':None,
                'timezone_status':'unspecified source local wall-clock','precision_column':'resolution_s',
                'precision_values_seconds':[1,60],
                'daytime_interval':'[06:30:00,18:00:00)',
                'behavioral_date':'Early-morning readings before 06:30 belong to previous night'},
        'locations':{'key_scope':'source plot/colony/nest label; physical continuity across years unverified','nest_season_key':['year','location_id']},
        'identity':{'canonical_observation_id':['bird_id','location_id','timestamp'],
                    'bird_id_namespace':'source metal-ring ID; K, L and XL namespaces retained','individual_uid':'source-backed only; unresolved links remain null',
                    'excluded_test_tags':['TEST_TAG']},
        'resources':resources,'relationships':RELATIONS,
        'source_rows':'See source_accounting.csv, sources, source_tables, readings, records and staging archives.',
        'validation':'validation.json','quality':'quality_report.json','integrity':'artifact_manifest.json',
        'scope':'Only the supplied input directory.'}
    (output/'data_package.json').write_text(json.dumps(descriptor,indent=2))
