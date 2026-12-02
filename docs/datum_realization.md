# Horizontal datum realization: what the pipeline trusts, what it measures

This page records a design decision in `geodesy.py` and `pdal_pipeline.py` and
the one assumption inside that decision that the code does not verify. Read
this page before changing datum handling and before reporting the realization
step as a defect.

## What the code does

Every run that reads USGS 3D Elevation Program (3DEP) data as Entwine Point
Tile (EPT) pins one Work unit Extent Spatial Metadata (WESM) survey record. The
record's `horiz_crs` names the declared NAD83 realization of the survey. Most
workunits declare NAD83(2011). Older ones declare NAD83(HARN), NAD83(NSRS2007),
or bare NAD83, which is the 1986 realization. `geodesy.geographic_base_epsg`
keeps that declaration and does not promote bare NAD83 to NAD83(2011).

EPT tiles are stored in EPSG:3857 with a null datum tie. The tile coordinates
are therefore the source realization relabeled. The functions
`build_ept_3857_nad83_2011` and `build_ept_3857_navd88_compound` declare the
EPT source as Pseudo-Mercator on the declared base for this reason.
`preflight_vertical_transform` resolves one ranked pipeline from the PROJ
library, going from that source to the output coordinate reference system
(CRS). The pipeline is scoped to the area of interest (AOI), and ballpark
operations are forbidden. The run's processing metadata records the resolved
pipeline under `geodesy.vertical_transform_preflight`. The final warps enforce
the recorded pipeline through an explicit coordinate operation. The operation
is the ranked one, or the epoch-pinned one recorded beside it when a coordinate
epoch is set. Missing grids raise before any tile is processed and never
degrade to a null transformation.

For a NAD83(2011) output, the horizontal step depends on the declaration. The
steps use the NADCON 5.0 datum transformation grids (NADCON5) from the National
Geodetic Survey (NGS).

| declared base       | horizontal step applied | median | 95th pct | max    |
|---------------------|-------------------------|--------|----------|--------|
| NAD83(2011)         | none                    | 0      | 0        | 0      |
| NAD83(NSRS2007)     | one NADCON5 grid        | 0.02 m | 0.03 m   | 0.03 m |
| NAD83(HARN)         | three NADCON5 grids     | 0.02 m | 0.14 m   | 0.29 m |
| bare NAD83 (1986)   | four NADCON5 grids      | 0.31 m | 0.72 m   | 3.41 m |

The sizes come from the census of 2026-10-31, computed with PROJ 9.7.1 at the
median position of each workunit under its header realization. Elsewhere the
shifts can be larger: HARN to NAD83(2011) reaches about 0.9 m on the California
coast (table and grid statistics in docs/3dep_datum_provenance.md, section 6).
The vertical step is the declared geoid model. The function `resolve_declared_geoid` handles
that step separately.

The code keeps the declared realization by deliberate choice. An earlier
version hard-coded NAD83(2011) as the EPT base. A review in July 2026 flagged
the hard-coded base as wrong for HARN and NSRS2007 surveys. The
declared-realization parameter then replaced the hard-coded base.

## The assumption the code cannot check

The pipeline trusts the declaration. A survey labeled bare NAD83 whose
coordinates were in fact adjusted to NAD83(2011) will be moved when it is
transformed to NAD83(2011), by a median of 0.31 m and up to 3.41 m across the
census. The same mislabeling is known on other USGS products: 1 m
digital elevation model (DEM) tiles carry bare NAD83 codes on data that other
tools treat as NAD83(2011). Among WESM workunits that meet the 3DEP specification, 3.5 percent declare bare
NAD83 and 3.4 percent declare HARN. Across all rows the shares are 31.6 and 8.4
percent. The published header differs from WESM at 53 of 2,328 comparable
workunits, and this package uses WESM.

Nothing in the metadata resolves the question of whether a declaration is true.
Surveys with a measured horizontal offset and surveys without one can carry the
same declared CRS. The collection date does not resolve the question either,
because the date says nothing about which realization the vendor adjusted to.
The only test is a measurement against independent control at centimeter
precision, for example corrected ICESat-2 ground photons or survey points of
the Online Positioning User Service (OPUS) class. The test can resolve a realization only where the shift exceeds the precision
of the check, and that applies to both HARN and bare NAD83. Across most of CONUS
the HARN difference is below 0.1 m, but it is larger on parts of the Pacific
coast and reaches about 0.9 m in California.

A vertical datum check does not catch a horizontal offset. A survey can agree
with vertical checkpoints to 0.1 m and still be offset by a meter horizontally.
The horizontal check needs sloped terrain and the Nuth and Kääb (2011) aspect
signature, with enough aspect coverage and two-sided flanks that a vertical
step cannot alias into an apparent horizontal shift. Issues #44 and #97 track
the measured check and the project-vs-project difference maps that would expose
the offset.

Labels do not settle the vertical reference either, because EPT declares no
vertical CRS. A run therefore compares a measured table keyed to the EPT
build with `measure_3dep_vertical` on the built mosaic. The two must agree, and
each decides where the other cannot. The table, its results and the full set of
cases are in docs/3dep_datum_provenance.md, section 9.

## Where the rule lives

This repository defines the horizontal datum realization of each 3DEP product
form once, in `docs/3dep_datum_provenance.md`. The product forms are the vendor
delivery, the published point cloud, EPT, the 1 m DEM tile, and the output of
this package. This page describes only what this package does with the
declaration it is given.

## Before reporting the realization step as a bug

1. Run `preflight_vertical_transform` on the actual source and target CRS pair
   the run would use, with the AOI bounds and the declared geoid grids. A bare
   `pyproj` transformer between two EPSG codes is not the pipeline and proves
   nothing about the pipeline.
2. Read `geodesy.vertical_transform_preflight` in the processing metadata
   of an existing run. The enforced pipeline is recorded there.
3. Check the decision record with `git log -S geographic_base_epsg`. Commit
   3041103, from 2026-07-05, added the declared-realization parameter.

## Comparing products without manufacturing a shift

Any product-vs-product comparison that looks for horizontal misalignment
must be built from full-resolution data with average resampling and
overviews disabled (`gdalwarp -r average -ovr NONE`), or from an AVERAGE
overview at an exactly built level. Nearest-neighbor decimation moves
content by half a source pixel and GAUSS overviews by more. Those shifts
are the same size as the signal being hunted. The overview builder in this
package uses AVERAGE for that reason.

A comparison must also state its datum tie. A `pyproj` transformer from
EPSG:3857 to a bare NAD83 UTM code can chain NADCON5 grids. That chain moves
points by a realization shift that neither product contains. To compare EPT with
a tile under a null tie, write the pipeline out: inverse web Mercator, then UTM,
on one ellipsoid.
