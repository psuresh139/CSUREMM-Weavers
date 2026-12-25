# From synthetic records to network edges

From the repository root, run `python -m dataset.demo` with the demo dependencies installed. It creates two CSVs in a temporary directory, builds a SQLite database and checks source hashes and record totals. Both the fixed five-minute and Gaussian mixture estimators then recover two weighted edges. The demo discards all temporary files on exit.

## Input contract

- Detection tables use Date, Time, Kring (tag), plot, colony and nest. Use ISO dates and local HH:MM:SS times. Colony codes consist of letters and digits, e.g. DEMO_01. The generated tester tag TEST_TAG is excluded.
- Input files named observations_seconds.csv or under a 1sec folder have one-second precision. Other detection tables are treated as minute resolution. Repeated rows retain provenance. Fine records take precedence over coarse ones in the same bird, location and minute.
- The optional sex_labels.csv and banding.csv tables can contain metal (tag), uid (individual), combo (alias) and sex. Only unique aliases are usable. Cross-tag identity continuity requires separate checks.
- Use an isolated input directory. Only use trusted local inputs, particularly for optional R serialization. Keep inputs, the generated database and all record-level outputs outside version control.

## Custom run

Run `python -m dataset.build --data inputs --output workspace/dataset` and then `python -m dataset.verify --data inputs --output workspace/dataset`. The reader module provides read-only access. Custom CSV and workbook inputs must match the schemas in normalize.py and build.py. The optional R reader needs Rscript.

The separate historical ML scripts use configurable example filenames in config.py. The environment variable WEAVER_INPUT selects the input root. Those scripts require richer feature and label tables than the four-visitor demonstration. The canonical reconstruction in rebuild/ is the preferred route for new analyses.
