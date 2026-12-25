import datetime as dt
import csv
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from openpyxl import Workbook
from dataset.build import DDL, ingest_table, finalize, validate, build
from dataset.curate import curate
from dataset.accounting import verify_artifacts
from dataset.verify import verify_exports
from dataset.record_quality import normalize_records
from dataset.io import xlsx_sheets, headers
from dataset.normalize import nest, colony, timestamp, date

class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.out=Path(self.temp.name)
        self.db=sqlite3.connect(':memory:');self.db.executescript(DDL)
    def tearDown(self):
        self.db.close();self.temp.cleanup()
    def ingest(self,name,cols,rows):
        self.db.execute('INSERT INTO sources VALUES(?,?,?,?,?,?)',(name,name,'fixture',0,'tabular','complete'))
        ingest_table(self.db,name,Path(name),'s',cols,headers(cols),enumerate(rows,2),self.out)
    def test_resolution_duplicates_exclusions_and_accounting(self):
        cols=['Date','Time','Kring','Color','plot','colony','nest']
        self.ingest('1sec/fine.csv',cols,[['2020-04-01','07:00:03','XX77','ABC','DEMO','DEMO_99','003'],['2020-04-01','07:00:03','XX77','ABC','DEMO','DEMO99',3],['2020-04-01','07:01:00','TEST_TAG','TEST','DEMO','DEMO99',3],['bad','bad','XX77','ABC','DEMO','DEMO99',3]])
        self.ingest('observations_minutes.csv',cols,[['2020-04-01','07:00:00','XX77','ABC','DEMO','DEMO99',3],['2020-04-01','07:02:00','XX77','ABC','DEMO','DEMO99',3]])
        finalize(self.db);report=validate(self.db,self.out)
        self.assertTrue(report['passed']);self.assertEqual(report['counts']['detections'],2)
        self.assertEqual(report['counts']['readings'],4);self.assertEqual(report['counts']['issues'],2)
        self.assertEqual(report['counts']['superseded_minute_rows'],1)
        self.assertEqual(self.db.execute('SELECT source_row_count FROM detections WHERE resolution_s=1').fetchone()[0],2)
    def test_ambiguous_aliases_never_resolve(self):
        self.ingest('Index/identity.csv',['metal','combo','uid'],[['K1','ABCD','U1'],['K2','ABCD','U2'],['K1','EFGH','U1']])
        self.ingest('relatedness.csv',['ind1.id','ind2.id','wang'],[['DEMO_EFGH','DEMO_ABCD',.2]])
        finalize(self.db)
        self.assertEqual(self.db.execute('SELECT bird_a,bird_b,alias_b_status FROM genetic_relatedness').fetchone(),('K1',None,'ambiguous'))
    def test_sparse_excel_and_duplicate_columns(self):
        path=self.out/'sparse.xlsx';w=Workbook();s=w.active;s.append(['Date','x','x']);s.append([dt.datetime(2020,4,1),1,2]);s['Z100000']='';w.save(path)
        actual=[]
        for sheet,orig,names,rows in xlsx_sheets(path):actual.append((names,list(rows)))
        self.assertEqual(actual[0][0],['date','x','x__2']);self.assertEqual(len(actual[0][1]),1)
        self.assertEqual(actual[0][1][0][1][0],dt.datetime(2020,4,1))
    def test_curated_numeric_and_source_fields(self):
        self.ingest('breeding.csv',['year','date','plot','colony','nest','fledge','hatch'],[[2020,'2020-04-01','DEMO','DEMO_99','003',2,''],[2020,'2020-04-02','DEMO','DEMO_99','003','','']])
        finalize(self.db);curate(self.db)
        rows=self.db.execute('SELECT colony,nest,source_colony,source_nest,fledge,hatch FROM breeding_observations ORDER BY source_row').fetchall()
        self.assertEqual(rows,[('DEMO99','3','DEMO_99','003',2,None),('DEMO99','3','DEMO_99','003',None,None)])
        self.assertEqual(dict((r[1],r[2]) for r in self.db.execute('PRAGMA table_info(breeding_observations)'))['fledge'],'INTEGER')
    def test_end_to_end_publication_and_artifacts(self):
        data=self.out/'inputs';data.mkdir();output=self.out/'release'
        with (data/'observations.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['Date','Time','Kring','Color','plot','colony','nest']);writer.writerow(['2020-04-01','01:00:00','K1','ABCD','DEMO','DEMO_99','003'])
        build(data,output)
        self.assertTrue((output/'study.sqlite').is_file());self.assertFalse(output.with_name('release.building').exists())
        self.assertTrue(json.loads((output/'validation.json').read_text())['passed'])
        self.assertGreater(verify_artifacts(output),5)
        d=sqlite3.connect(output/'study.sqlite')
        self.assertEqual(d.execute('SELECT behavioral_date FROM canonical_detections').fetchone()[0],'2020-03-31')
        self.assertEqual(verify_exports(d,output)['exported_detections'],1);d.close()
        with self.assertRaises(FileExistsError):build(data,output)
    def test_metadata_exceptions_are_preserved(self):
        self.ingest('banding.csv',['metal','colony'],[['K1','EAST99'],['K2','EAST97.98']])
        normalize_records(self.db)
        rows=self.db.execute('SELECT colony,attributes_json FROM records ORDER BY source_row').fetchall()
        self.assertEqual(rows[0][0],'EAST99');self.assertEqual(json.loads(rows[0][1])['colony'],'EAST99')
        self.assertEqual(self.db.execute('SELECT code,detail FROM record_quality').fetchone(),('compound_colony_label','EAST97.98'))
    def test_all_metal_ring_namespaces(self):
        self.ingest('sex_labels.csv',['metal','combo','uid','sex'],[['YX88','ABCD','U1','F'],['ZZ99','EFGH','U2','M']])
        finalize(self.db)
        self.assertEqual(self.db.execute('SELECT bird_id,canonical_uid,sex FROM birds ORDER BY bird_id').fetchall(),[('YX88','U1','F'),('ZZ99','U2','M')])
        self.assertEqual(self.db.execute("SELECT bird_id FROM aliases WHERE alias='EFGH'").fetchone()[0],'ZZ99')
    def test_normalization(self):
        self.assertEqual(nest('003.0'),'3');self.assertEqual(nest('F03'),'F03');self.assertEqual(colony('demo_99'),'DEMO99');self.assertEqual(colony('EAST99'),'EAST99');self.assertEqual(colony('EAST97.98'),'EAST97.98')
        self.assertEqual(timestamp({'date':'2020-04-01','time':'07:01:03'}),'2020-04-01T07:01:03')
        self.assertIsNone(timestamp({'date':'bad','time':'bad'}))
        self.assertIsNone(date('04/05/2020'));self.assertEqual(date('13/04/2020'),'2020-04-13')
if __name__=='__main__':unittest.main()
