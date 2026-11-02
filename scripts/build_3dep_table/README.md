# Rebuilding the 3DEP EPT provenance table

These scripts built `src/lidar_tools/data/3dep_ept_provenance.csv`. They are the exact research scripts, kept so the table can be reproduced and refreshed when USGS changes its inventory. A run is read-only against USGS and AWS, resumable, and takes hours at the inventory scale.

Run them in order with `pixi run -e dev python`, from one empty working directory, which collects every intermediate file:

1. `lidar-tools census 3dep_crs_census.csv`: labels per workunit.
2. `buildrec.py build.jsonl WORKERS`: each EPT's build record, with the source CRS and what the build did to the bounds.
3. `probe13.py WORKERS probe13.jsonl`: EPT ground points against the USGS 1/3 arc-second DEM.
4. `probe_all.py WORKERS`: EPT ground points against the USGS 1 m tile, writing `probe_all.jsonl`.
5. `pass3.py WORKUNIT_LIST pass3.jsonl WORKERS`: rows the first passes could not class, in meters and in feet. `WORKUNIT_LIST` is a text file of workunit names.
6. `scan_sources.py scan_sources.jsonl WORKERS`: every source record of every resource, to find builds that treated sources differently. This is the slow step.
7. `build_table.py OUTPUT_CSV`: joins all of the above and writes the table.

Method, results and limits are in `docs/3dep_datum_provenance.md`, section 9.
