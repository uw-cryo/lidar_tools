# 3DEP horizontal datum provenance by product form

This page is the one rule for the horizontal datum realization of each USGS 3D
Elevation Program (3DEP) product form. lidar_tools owns the page, the
per-workunit census behind it, and the published census table. groundcontrol
owns the realization classifier, the realization-shift and frame-reading
primitives, and the provenance metadata convention that the table and derived
rasters share. Consumers apply this one treatment instead of each guessing its
own. The consumers are lidar_tools, coincident, groundcontrol and other
pipelines that sample 3DEP products. The rule text in section 7 changes only
with the maintainer's approval. This page holds the matrix of product forms,
the evidence behind each cell, the scale of the differences, and the rule.
Items marked NOT FOUND have no primary source yet. Items marked UNVERIFIED are
stated by a document but not measured.

Evidence was gathered on 2026-10-28 from the primary sources named in each
section. The inventory-wide counts come from the census of 2026-10-31 (section
8), which read all 3,301 WESM rows, and the measurements from the probe of 2026-10-30 to 2026-11-03 (section 9). The specification texts, the published file headers and the live
metadata were read directly. Nothing in the evidence sections is quoted from
memory.

## 1. The matrix

The columns mean the following. "Content datum" is the realization the
coordinates were adjusted to. "Label carried" is the CRS the product declares.
"Transform from previous form" is what was applied to get from the row above.
"Vertical" is the vertical datum and geoid. "Evidence" names where each cell
comes from.

The matrix uses the following terms:

- Work unit Extent Spatial Metadata (WESM)
- Entwine Point Tile (EPT)
- well-known text (WKT)
- variable length record (VLR)
- coordinate reference system (CRS)
- quality level 1 (QL1)
- Universal Transverse Mercator (UTM)
- North American Vertical Datum of 1988 (NAVD88)
- digital elevation model (DEM)
- Federal Geographic Data Committee (FGDC)
- area of interest (AOI)
- International Terrestrial Reference Frame (ITRF)
- NADCON 5.0 datum transformation grids (NADCON5) from the National
  Geodetic Survey (NGS)
- Geospatial Data Abstraction Library (GDAL)
- Point Data Abstraction Library (PDAL)
- the PROJ library
- the American Society for Photogrammetry and Remote Sensing (ASPRS) LAS
  point cloud format (LAS) and its LASzip-compressed form (LAZ)
- NAD83 realizations: the High Accuracy Reference Network (HARN), the
  National Spatial Reference System of 2007 (NSRS2007), and NAD83(2011);
  bare NAD83 means a label with no realization stated, which the PROJ
  library treats as the 1986 realization (EPSG:4269)
- the conterminous United States (CONUS)

| form | content datum | label carried | transform from previous form | vertical | evidence |
|---|---|---|---|---|---|
| 1. Vendor LAZ as delivered | The realization the vendor adjusted to. Every Lidar Base Specification (LBS) from v1.3 (2018) through 2025 rev A says the CONUS horizontal datum "will be" NAD 83 "epoch 2010.00, realization of 2011", with "unless otherwise specified by the user and agreed to in advance", and defines "will" as "expected to be met wherever possible" (section 2). Pre-1.3 clauses: NOT FOUND. WESM lists 278 workunits as HARN, including 58 under LBS 1.0, 52 under 1.2, one under 2.0, two under 2.1, four under 2023 rev A and two under 2024 rev A (section 8). UNVERIFIED per project: the vendor delivery itself is not published, only the vendor report. | The CRS in the vendor LAS header and project report. | n/a | NAVD88 with the geoid model named in the header or report (mostly GEOID12A, 12B or 18; Meets rows also include GEOID03 and GEOID09) | Specification text (section 2); vendor project reports |
| 2. USGS-published LAZ (rockyweb, `s3://usgs-lidar`) | Same as row 1. No evidence of any re-realization at publication: the published header, the per-tile USGS metadata XML and the WESM `horiz_crs` all carry the vendor realization, HARN included, for a 2022 QL1 survey. | LAS 1.4 WKT where the specification applies; older files such as VA_Sandy_2014 are LAS 1.2 with GeoTIFF keys, and the index reports both as `proj:wkt2`. Examples: NAD83(HARN) / UTM 14N + NAVD88 Geoid12B; NAD83 / UTM 18N + NAVD88 (bare, 2014); NAD83 / Conus Albers (bare, 2018). Of 2,451 readable published indexes, 15 mix realizations across files, 50 have some files with no CRS and 119 have no CRS at all. Header realization equals WESM `horiz_crs` in 2,275 of 2,328 comparable workunits (section 8). Some non-2011 headers carry `TOWGS84[0,0,0,0,0,0,0]`: 56 of 208 HARN and 13 of 370 bare NAD83 in a first-file pilot. | Pass-through. No USGS document describes a re-projection or re-realization at publication (NOT FOUND after a targeted search). One published file carries the vendor's own software and system-ID strings and the vendor report's exact CRS (section 3). | As row 1, named in the WKT: NAVD88 height plus geoid name | Published `.vpc` per workunit records `proj:wkt2` per file (section 3); per-tile metadata XML; WESM |
| 3. EPT (`s3://usgs-lidar-public`) | Taken to be the same numbers as row 2, relabeled. The 2,283 resources were built with Entwine 2.1.0 (1,363) or 2.0.0 (917), plus one each of 2.2.0, 2.3.0 and 0.0.0. Only the 2.1.0 source was read. That build reprojected each file from its header CRS to EPSG:3857 through PDAL `filters.reprojection`, which calls GDAL `OGRCoordinateTransformation`. The NAD83-family to WGS 84 step was a null datum tie: some HARN headers say `TOWGS84[0,0,0]` explicitly, EPSG:3857 is `+nadgrids=@null`, and products built from EPT on the null-tie reading match the USGS 1 m tiles built from the LAZ to 2 mm on two NAD83(2011) workunits built with 2.1.0 (section 4). Most HARN and bare-NAD83 EPT was built with 2.0.0, whose source was not read, but the build records show a null tie at 2,234 of 2,237 joined resources across both versions (section 9). Z passed through the same 3D call with no vertical CRS declared, so a geoid grid named in a source vertical CRS was applied. Z became meters where a header declared feet, and stayed in feet where a header labeled feet as meters (section 9). | `srs: {authority: EPSG, horizontal: 3857, wkt: WGS 84 / Pseudo-Mercator}` on every resource read. No vertical key. The input realization is NOT preserved anywhere in `ept.json`, `ept-build.json` or `ept-sources` (those also say 3857). | Null-tie relabel NAD83(x) to WGS 84, then web Mercator forward. GDAL/PROJ versions at build time: NOT FOUND (Entwine 2.1.0 is pinned by `ept-build.json`; its Docker image floats libgdal and libproj). | Undeclared. Measured per resource (section 9): orthometric at 2,112 of 2,237, ellipsoidal at 60, feet labeled as meters at 15, mixed at 7 and unresolved at 43. Do not take it from the source label | Entwine 2.1.0 `config.cpp` and PDAL `ReprojectionFilter.cpp` (section 4); `ept.json` and `ept-build.json` fetched for all 2,283 resources; a measured comparison on two workunits (section 4) |
| 4. USGS 1 m DEM tiles (prd-tnm `1m/Projects`) | Taken to be the same as row 2 (built from the published LAZ; no transform statement anywhere). Measured against EPT (section 9), most resolved workunits show no realization shift. At 12 HARN workunits the tile and EPT differ by the HARN to WGS 84 Helmert, and which form carries it is not settled. | GeoTIFF `NAD83 / UTM zone NN` (EPSG:269NN), bare NAD83, for NAD83(2011), HARN and bare-NAD83 source workunits alike (all 947 of the 975 project directories that listed tiles; first, middle and last tile, 2,826 tiles). FGDC XML: "in conformance with the North American Datum of 1983 (NAD83)". No realization, no epoch, no vertical CRS in the GeoTIFF. | Gridding from row 2, reprojected to UTM where the source is in another CRS; label dropped to bare NAD83. No document states a datum step (section 10). | XML: "referenced to the North American Vertical Datum of 1988 (NAVD88)"; geoid not stated in the tile metadata | Tile labels read for every project directory (section 5); tile metadata XML |
| 5a. lidar_tools output from EPT | Row 3 content, transformed from the WESM-declared realization to the output CRS. | Output CRS as requested (NAD83(2011) UTM 3D, or ITRF/WGS 84 realizations at epoch). | Source declared as Pseudo-Mercator on the WESM `horiz_crs` base (HARN, NSRS2007, bare NAD83 or 2011); PROJ ranked pipeline, AOI-scoped, no ballpark, recorded in processing metadata and enforced with `gdalwarp -ct`. Bare NAD83 to 2011 is four NADCON5 grids; HARN to 2011 is three; NSRS2007 to 2011 is one. Section 6 gives the values per location and per workunit. | Declared geoid grids required (GEOID12B swapped in explicitly when EPSG supersession hides it) | lidar_tools `geodesy.py`, `pdal_pipeline.py` and its datum-realization documentation |
| 5b. lidar_tools output from local LAZ | Row 2 content, transformed from the LAS header CRS. | As 5a. | PDAL `filters.reprojection` with `out_srs` set to the output and `in_srs` set to the user WKT when `--src-crs` is given, otherwise the header CRS as PDAL reads it; the preflight is run and recorded only when a source CRS is supplied; same PROJ route family as 5a when header and WESM agree. | From the header compound CRS | lidar_tools `dsm_functions.py` |

Do 5a and 5b agree? They agree by construction only when the WESM `horiz_crs`
and the LAS header name the same realization and geoid. They differ by real
NADCON5 amounts for the 53 workunits whose header and WESM realizations differ
(section 8), because 5a uses WESM and 5b uses the header. Of the 12 workunits in
section 3, 11 have an EPT resource and all 11 agree by construction. Nothing has
measured the two paths against each other.

## 2. Row 1: what the specification requires

The text below was grepped from these downloaded documents: USGS Techniques and
Methods 11-B4 (LBS v1.3, February 2018,
https://pubs.usgs.gov/tm/11b4/pdf/tm11-B4.pdf, "Data Processing and Handling",
pages 7 to 9); LBS 2020 rev A and 2021 rev A (PDF) and 2022, 2024 and 2025 rev
A (docx) from the USGS d9-wret S3 host, section "Data Processing and Handling",
subsections "Datums" and "Coordinate Reference System". The current version,
2025 rev A, was released on 2025-06-10. The revision-history page lists no
datum or CRS change in 2021, 2022, 2024 or 2025 rev A.

The horizontal clause is identical in all six versions and names the USGS
National Geospatial Program (NGP): "For the CONUS, unless otherwise specified
by the user and agreed to in advance by the USGS-NGP: The horizontal datum for
latitude and longitude and ellipsoid heights will be the North American Datum
of 1983 (NAD 83) using the most recent NGS-published adjustment (currently NAD
83, epoch 2010.00, realization of 2011)." The specification defines "will" as
"expected to be met wherever possible, but exceptions to implementation may
exist." Non-CONUS datums are agreed per project.

The vertical clause says "The vertical datum for orthometric heights will be
the North American Vertical Datum of 1988 (NAVD 88)" with "the latest hybrid
geoid model of NGS". The model is Geoid12b in v1.3 and GEOID18 in 2020 rev A
and later.

For CRS encoding, WKT is the single valid CRS entry in the LAS file, with the
global-encoding CRS bit set. From v1.3 on, the specification says "CRS
information in LAS files shall use WKT as defined in OGC (2001). All other WKT
specifications, including Esri, ISO, and OGC (2015) are expressly forbidden."
It also says "The vertical CRS shall be included in the CRS." Any GeoTIFF key
entries must be tagged Superseded. The required file version is LAS 1.4, with
point data record formats 6 to 10. Delivered DEM rasters "shall be in the same
CRS as the lidar data" with "both horizontal and vertical systems; the vertical
system name shall include the geoid model used". WKT-1 cannot carry an epoch.
The only epoch statement in any 3DEP document found is the sentence quoted
above.

The date when NAD83(2011) became required is NOT FOUND as a dated change. The
v1.0 to v1.2 texts could not be retrieved. The revision history says v1.1
"refined and clarified" datum requirements without naming a realization. A
California Department of Water Resources record describes a v1.2 project
delivered in NAD83(NSRS2007). That record is not a USGS document.

## 3. Row 2: what USGS publishes

The checks ran live on 2026-10-28 against prd-tnm
(`StagedProducts/Elevation/LPC/Projects/<project>/<workunit>/`), as follows:

- The per-workunit virtual point cloud index `<workunit>.vpc` records a
  `proj:wkt2` for every published file. In the three workunits read in full,
  every file in a workunit carried the same WKT:
  - KS_Statewide_B13_2018 (437 files): NAD83(HARN) / UTM zone 14N +
    NAVD88 height - Geoid12B, with `TOWGS84[0,0,0,0,0,0,0]` on the datum.
  - NV_Southern_5_D23 (9,326 files): NAD83(2011) / UTM zone 11N +
    NAVD88 height - Geoid18 (EPSG 6340 + 5703).
  - WA_KingCo_1_2021 (1,294 files): NAD83(2011) / Washington North
    (ftUS) + NAVD88 height (ftUS) - Geoid18 (EPSG 6597 + 6360).
- The per-tile USGS metadata XML, read live for KS_Statewide_B13_2018,
  NV_Southern_5_D23 and WA_CentralWildfire_2_D22, states the same datum as
  the header: "NAD83_High_Accuracy_Reference_Network";
  "NAD83(2011) / UTM zone 11N"; "NAD83(HARN) / Washington South (ftUS)".
- WESM `horiz_crs` agrees for all four workunits named so far. The codes are
  3744 for HARN UTM 14N, 6340, 6597, and 2927 for HARN WA South ftUS.

So for these workunits, the header, the USGS metadata and WESM are one
consistent declaration. A 2022 QL1 survey (WA_CentralWildfire_2_D22) was
published labeled HARN. Whether USGS re-realizes, relabels, or passes through a
HARN delivery is NOT FOUND in a document. The evidence above is consistent only
with pass-through. The data below answer empirically what `horiz_crs`
describes.

Nine more workunits were located through the WESM `lpc_link` field. Every file
in each workunit carried one WKT. The table compares the header realization
with WESM `horiz_crs`:

| workunit | spec (WESM) | published | header CRS | WESM | agree |
|---|---|---|---|---|---|
| VA_Sandy_2014 | Draft Version 12 | 2015-06 | NAD83 / UTM 18N (bare) | 26918 | yes |
| OK_Cache_L5_2014 | LBS 1.0 | 2015-12 | NAD83 / UTM 14N (bare) | 26914 | yes |
| AR_NRCS_A2_2016 | LBS 1.2 | 2017-11 | NAD83 / UTM 15N (bare), TOWGS84 zeros | 26915 | yes |
| ID_FEMAHQ_2018 | LBS 1.2 | 2019-07 | NAD83 / Conus Albers (bare), Geoid12B | 5070 | yes |
| UT_FEMAHQ_B2_QL1_2018 | LBS 1.3 | 2019-07 | NAD83 / Conus Albers (bare), Geoid12B | 5070 | yes |
| KS_Statewide_B4_2018 | LBS 1.2 | 2020-11 | NAD83(HARN) / UTM 14N | 3744 | yes |
| NM_MRCOG_B1_2018 | LBS 1.2 | 2023-06 | NAD83(HARN) / NM Central ftUS | 2903 | yes |
| WA_CentralWildfire_2_D22 | LBS 2023 rev A | 2025-06 | NAD83(HARN) / WA South ftUS | 2927 | yes |
| MD_Central_Processing_2_D24 | LBS 2023 rev A | 2026-04 | NAD83(HARN) / Maryland ftUS | 2893 | yes |

So in these 12 workunits (about 48,000 files) the published header, the USGS
per-tile metadata where read, and WESM `horiz_crs` are the same declaration.
The 12 were picked by hand, so they do not give a rate. Section 8 gives the rate
over the inventory.
Two 2022 to 2023 collections under LBS 2023 rev A were published labeled HARN.
The specification allows a HARN label only as an agreed exception. The WESM
data dictionary on usgs.gov defines `horiz_crs` only as "Reference code to the
horizontal coordinate reference system". The dictionary was read through a
summarizing fetch, so that wording is not an exact quote. The dictionary does
not say whether the code describes the delivery or the published file, or how
it is populated. The column holds 120 rows with non-EPSG values (18 numeric Esri codes plus
"Custom"; 102247 alone is 63 rows), which suggests metadata-derived or hand
entry. In the census `horiz_crs` matches the header realization in 2,275 of
2,328 comparable workunits, and it differs in the other 53.

The census therefore counts two things. The first is header-versus-WESM
disagreement. The second is how many workunits declare HARN or bare NAD83 at
all, and which of those were collected under a 2011-requiring specification.
Those are the workunits whose declaration is most likely an exception or a
mislabel. A measured check should visit them first.

## 4. Row 3: what the EPT build did (from source)

This section reports read-only source research from 2026-10-28.

- hobuinc/usgs-lidar (master at 9fcd70f) holds no entwine build config, no
  entwine invocation and no Dockerfile; its `build/` directory is a Potree
  viewer build. Its README says "The EPT data is accessible
  via EPSG:3857 for ease of web usage". The AWS registry entry says sources
  "with incomplete or missing CRS, will not have an ETP tile generated". The
  exact build config is NOT FOUND.
- `ept-build.json` was read on all 2,283 resources. It names Entwine 2.1.0 on
  1,363, 2.0.0 on 917, and 2.2.0, 2.3.0 and 0.0.0 on one each. Tag 2.1.0 is
  commit ae89c6b, 2019-07-23. The source points below are from 2.1.0. The 2.0.0
  source was not read. Most workunits with a HARN or bare-NAD83 header that have
  EPT used 2.0.0: 169 of 208 HARN and 474 of 489 bare NAD83.
- Entwine 2.1.0 `entwine/builder/config.cpp`, `Config::pipeline()` shows that
  the reprojection appends `filters.reprojection` with `out_srs` set to the
  configured output. The input SRS is the file header unless an `in` SRS is
  configured (`default_srs` as fallback, `override_srs` only with `hammer`).
  The Entwine docs say "If only the output projection is specified, then the
  input coordinate system will be inferred from the file headers." That text is
  consistent with the registry note. The config itself is NOT FOUND.
- PDAL `filters/ReprojectionFilter.cpp` (2.0.1 and 2.2.0): `processOne` reads
  X, Y and Z, calls `m_transform->transform(x, y, z)` and writes Z back.
  `pdal/private/SrsTransform.cpp` uses `OGRCreateCoordinateTransformation` and
  `Transform(1, &x, &y, &z)`. So the datum step is whatever GDAL/PROJ did for
  header CRS to EPSG:3857 at the build-time versions. Those versions are NOT
  FOUND. `Dockerfile.dependencies` uses `FROM connormanning/pdal:master` and
  leaves libproj-dev and libgdal-dev unpinned.
- The `ept.json` `srs` reads, verbatim:
  `{"authority":"EPSG","horizontal":"3857",
  "wkt":"PROJCS[\"WGS 84 / Pseudo-Mercator\",...EXTENSION[\"PROJ4\",
  \"+proj=merc ... +nadgrids=@null +wktext +no_defs\"],AUTHORITY[\"EPSG\",
  \"3857\"]]"}`. The entry has no `vertical` key. The old GDAL-2-style WKT1
  with a PROJ4 extension suggests a pre-GDAL-3 stack, which is an inference.
  The `ept-sources/*.json` files also record srs 3857. The input realization
  is not preserved.
- Three lines of evidence support a null tie for the workunits they cover. (a)
  Some HARN and bare-NAD83 headers carry `TOWGS84[0,0,0,0,0,0,0]`, which is an
  explicit zero tie; most do not. (b)
  EPSG 3857's PROJ4 definition is `+nadgrids=@null`. (c) lidar_tools products
  built from EPT under the null-tie reading equal the USGS 1 m tiles built from
  the published LAZ to 2 mm horizontally on NV_Southern_5_D23 and
  NV_ClarkCo_2_B22, as measured on 2026-10-26 by an internal comparison. A
  Helmert tie would have shown as about 1 m. (a) and (b) are primary sources.
  (c) is measured, but on NAD83(2011) workunits only. Section 9 extends the
  check to HARN, bare-NAD83 and 2.0.0 workunits through the build records and
  the tile comparison.

## 5. Row 4: USGS 1 m DEM tiles

The `gdalinfo` command was run over `/vsicurl/` on one tile per project on
2026-10-28, and the table below lists those seven. The census then read the
first, middle and last tile of all 975 project directories. All 2,826 tiles
from the 947 directories that listed tiles carry a bare NAD83 UTM label. No
Alaska directory appears among the 975.

| project (1 m dir) | source workunit declaration | tile CRS |
|---|---|---|
| NV_Southern_D23 | NAD83(2011) | NAD83 / UTM zone 11N, EPSG:26911 |
| KS_Statewide_2018_A18 | NAD83(HARN) | NAD83 / UTM zone 13N, EPSG:26913 |
| WA_CentralWildfire_D22 | NAD83(HARN) | NAD83 / UTM zone 10N, EPSG:26910 |
| VA_Sandy_2014 | bare NAD83 | NAD83 / UTM zone 18N, EPSG:26918 |
| OK_Cache_L5_2014 | bare NAD83 | NAD83 / UTM zone 14N, EPSG:26914 |
| ID_FEMAHQ_2018 | bare NAD83 (Albers 5070 in WESM) | NAD83 / UTM zone 11N, EPSG:26911 |
| AR_NRCS_A2_2016 | bare NAD83 | NAD83 / UTM zone 15N, EPSG:26915 |

The GeoTIFF carries no vertical CRS. The tile metadata XML says, verbatim: "The
spatial reference used for tiles of the one-meter DEM within the conterminous
United States (CONUS) is Universal Transverse Mercator (UTM) in units of
meters, and in conformance with the North American Datum of 1983 (NAD83)." and
"All bare earth elevation values are in meters and are referenced to the North
American Vertical Datum of 1988 (NAVD88)." The label is bare NAD83 regardless
of the source realization, so the tile label carries no realization information
at all. The 1 m product specification statement on realization is NOT FOUND
(section 10).

### 5b. How consumers treat the 1 m tile label

- coincident never reads the tile's label. Its datasets/usgs and io/proj
  modules declare the dataset frame as NAD83(2011) plus NAVD88. Its 1 m DEM
  builder overrides the label with `-a_srs` before warping. Both the
  declaration in the modules and the override in the builder are a consumer
  declaration. Neither records which workunit header it stands in for.
- The SlideRule server facts come from an internal audit of the server's CRS
  routes, verified in source and by probe on 2026-09-10. The 3DEP 1 m sampler
  reads only the UTM zone from the tile's CRS. The sampler replaces the rest
  with a compound CRS built from EPSG codes, NAD83(2011) UTM for that zone plus
  NAVD88 height (source: the usgs3dep raster plugin, v5.7.0). PROJ selects the
  NAVD88 route, which over CONUS uses GEOID18, fetched from cdn.proj.org at
  runtime. An unreachable grid drops the sample with a runtime error, which is
  loud rather than silent. ICESat-2 points arrive as ITRF2014 / WGS 84 ensemble
  longitude, latitude and height at the point epoch, and the server has sampled
  at the point epoch since v5.6.0. PROJ picks the route. Over CONUS the route
  is the rigid-plate Helmert ITRF2014 to NAD83(2011) plus GEOID18, with no
  intra-plate velocity model. So the server's treatment is "promote to
  NAD83(2011)" for every tile and every source realization. Content truly in
  HARN or bare NAD83 would be mislocated by the section 6 amounts, and the
  header saying so proves nothing either way (section 7, rule 3). The same
  override routes WGS 84-labeled rasters through NAD83(2011) over US territory,
  and the shift is about 1.3 m. The rasters include WorldCover, Harmonized
  Landsat Sentinel-2 (HLS) and user DEMs. The 1.3 m shift is a separate
  finding, not a 3DEP one.
- The same mechanism shows on a different product in the same private
  audit: the server's NOAA BlueTopo tiles declare plain NAD83, so the PROJ
  library routes ITRF2014 to NAD83(2011), then through NSRS2007, FBN and
  HARN to NAD83. That chain differs from the direct NAD83(2011) route by
  0.31 m east and 0.41 m north at 31.86 N, 80.3 W (in the section 6 sign
  convention, +0.31 / -0.41). If those tiles are really NAD83(2011) labeled
  NAD83, a trusted bare-NAD83 declaration adds about 0.5 m of spurious
  horizontal shift there.
- lidar_tools does not read 1 m tiles as input. The products of lidar_tools are
  rows 5a and 5b.

## 6. Scale of the realization differences (PROJ 9.7.1, NADCON5)

Shift is the NAD83(2011) position minus the declared-realization position of
the same point, meters east / north, with the magnitude in brackets. Rows
are the median positions of the sampled workunits (section 3) plus two
reference points. The grid chains are the ones
`preflight_vertical_transform` selects: four NADCON5 grids for bare NAD83,
three for HARN, one for NSRS2007.

| location (lon, lat) | NSRS2007 to 2011 | HARN to 2011 | bare NAD83 to 2011 |
|---|---|---|---|
| AR_NRCS_A2_2016 (-93.99, 33.93) | +0.021 / -0.001 [0.02] | +0.026 / +0.009 [0.03] | -0.198 / -0.241 [0.31] |
| ID_FEMAHQ_2018 (-115.60, 43.83) | +0.027 / +0.007 [0.03] | -0.025 / +0.049 [0.05] | -0.108 / +0.043 [0.12] |
| KS_Statewide_B13_2018 (-100.43, 38.34) | +0.016 / +0.001 [0.02] | +0.019 / +0.012 [0.02] | +0.012 / -0.139 [0.14] |
| KS_Statewide_B4_2018 (-100.40, 37.18) | +0.018 / +0.000 [0.02] | +0.015 / +0.003 [0.02] | +0.024 / -0.050 [0.06] |
| MD_Central_Processing_2_D24 (-76.60, 39.02) | +0.019 / -0.004 [0.02] | +0.012 / -0.001 [0.01] | +0.269 / +0.099 [0.29] |
| NM_MRCOG_B1_2018 (-106.82, 34.79) | +0.020 / +0.012 [0.02] | +0.044 / +0.023 [0.05] | +0.051 / -0.132 [0.14] |
| NV_Southern_5_D23 (-114.76, 36.55) | +0.021 / +0.007 [0.02] | -0.063 / +0.037 [0.07] | -0.368 / +0.285 [0.47] |
| OK_Cache_L5_2014 (-98.46, 34.52) | +0.014 / +0.004 [0.01] | +0.016 / +0.002 [0.02] | -0.428 / -0.137 [0.45] |
| UT_FEMAHQ_B2_QL1_2018 (-111.42, 40.49) | +0.021 / +0.008 [0.02] | -0.012 / +0.037 [0.04] | -0.244 / +0.434 [0.50] |
| VA_Sandy_2014 (-77.91, 37.74) | +0.019 / -0.005 [0.02] | +0.016 / -0.026 [0.03] | +0.438 / -0.265 [0.51] |
| WA_CentralWildfire_2_D22 (-121.16, 46.81) | +0.037 / +0.029 [0.05] | +0.069 / +0.087 [0.11] | -0.128 / -0.301 [0.33] |
| WA_KingCo_1_2021 (-122.24, 47.52) | +0.064 / +0.031 [0.07] | +0.120 / +0.126 [0.17] | +0.277 / +0.338 [0.44] |
| lower Colorado River AZ (-114.50, 34.50) | -0.018 / +0.010 [0.02] | -0.030 / +0.023 [0.04] | +0.327 / -0.089 [0.34] |
| Virginia Eastern Shore (-75.70, 37.50) | +0.018 / -0.006 [0.02] | +0.013 / -0.011 [0.02] | +1.000 / -0.027 [1.00] |

The shifts vary with position, so no single range describes CONUS. The twelve
sampled positions understate the range, so the census gives the shift at the
median position of each workunit under its header realization:

| header realization | workunits | minimum | median | 95th percentile | maximum |
|---|---|---|---|---|---|
| bare NAD83, all rows | 507 | 0.03 m | 0.31 m | 0.72 m | 3.41 m |
| bare NAD83, Meets | 66 | 0.03 m | 0.35 m | 0.71 m | 0.90 m |
| HARN, all rows | 231 | 0.00 m | 0.02 m | 0.14 m | 0.29 m |
| HARN, Meets | 65 | 0.01 m | 0.02 m | 0.18 m | 0.29 m |
| NSRS2007, all rows | 24 | 0.01 m | 0.02 m | 0.03 m | 0.03 m |

The largest bare-NAD83 value is IN_ET_B8_Jennings_2012, and 76 of the 507
exceed 0.51 m. The largest HARN value is WA_Olympic_Peninsula_C3_2017, and 16
of the 231 exceed 0.1 m. Those 16 are not confined to Puget Sound: they include
the Olympic Peninsula, the Placer County area of California and Hillsborough
County, Florida. Ten PA11, MA11, PACP00 and CORS96 workunits have no shift value because
`realization_shift` finds no grid route to NAD83(2011). Twenty-one published
indexes hold impossible positions, in the cases read degrees computed without
the UTM central meridian. The census discards those positions and uses the EPT
boundary where one exists.

On a one-degree grid from 124 to 67 W and 25 to 48 N (1,392 points, including
ocean, southern Canada and northern Mexico), the 5th, 50th and 95th percentiles
are as follows, computed with PROJ 9.7.1:

| from | 5th | 50th | 95th | maximum on this grid |
|---|---|---|---|---|
| bare NAD83 | 0.08 m | 0.29 m | 0.73 m | 1.41 m |
| HARN | 0.01 m | 0.03 m | 0.20 m | 0.85 m |
| NSRS2007 | 0.01 m | 0.02 m | 0.05 m | 0.17 m |

Grid sampling misses local peaks. HARN to 2011 is 0.67 m at San Francisco, 0.77
m at San Diego and 0.93 m at Santa Barbara. No census HARN workunit lies at
those places. NSRS2007 to 2011 reaches 0.29 m at 80.0 W, 34.5 N in South
Carolina and about 0.12 m at those California cities. The bare-NAD83 shift is
2.57 m at 85.75 W, 39.0 N in Indiana and 3.73 m at 85.67 W, 39.02 N. That field
changes by about 3 m over 0.2 degrees of latitude and comes from the 1986 to HARN leg.
Whether the peak is physically real is UNVERIFIED.

## 7. The rule

1. The declared content realization of a 3DEP point cloud (vendor LAZ, published LAZ, EPT) is the realization in the published LAS header CRS, until a measurement says otherwise. WESM `horiz_crs` and the USGS per-tile metadata usually repeat the header, so they are not independent witnesses. They differ at 53 of 2,328 comparable workunits, which the census lists.

2. EPT coordinates are taken to be the published-LAZ coordinates under a null datum tie to WGS 84 and a web Mercator forward. Build records show this at 2,234 of 2,237 resources with both Entwine 2.0.0 and 2.1.0, including every HARN and bare-NAD83 row with a usable record (section 9). A consumer reconstructs the source by declaring Pseudo-Mercator on the header or WESM-declared realization (what lidar_tools does), never by trusting the EPSG:3857 label.

3. USGS 1 m DEM tiles carry a bare NAD83 label that gives no realization information (2,826 tiles from all 947 project directories that listed tiles). Their content realization is, until measured, the source workunit's header realization. A consumer that promotes the label to NAD83(2011) (coincident, the SlideRule server override) matches the declaration only where the header says NAD83(2011). Elsewhere the promotion differs by the section 6 amounts: at census workunits a median of 0.02 m and a maximum of 0.29 m for HARN, and a median of 0.31 m and a maximum of 3.41 m for bare NAD83. No measurement against independent control has yet tested a HARN or bare-NAD83 tile, so whether that difference is an error is unknown. Separately, the tile and the EPT of 12 HARN workunits differ by the NAD83(HARN) to WGS 84 Helmert, about 1 m, and which form carries it is not settled (section 9). No consumer default changes on a declaration.

4. The vertical reference of an EPT resource is a property of its build, and can vary inside a resource, so it is neither the survey's label nor a single fact about the survey. A source vertical CRS that names a geoid grid (`PROJ4_GRIDS`) caused the build to apply that geoid, so those heights are ellipsoidal under a NAVD88 label, and where the source held feet labeled as meters the build subtracted the geoid height from a number in feet. Read the measured table, keyed to the EPT ETag, and check it against the area being read. The two must agree, each decides where the other cannot, and when neither can decide the consumer stops rather than guess.

5. Whether a horizontal declaration is true cannot be read from any product. Bare NAD83 and HARN declarations are flagged "declared" and the flag travels with every derived product. A measured horizontal check against independent control (corrected ICESat-2 with uncertainties, or groundcontrol control) is the only arbiter, and it needs sloped terrain, aspect coverage, and a conditioning gate.

6. Until that horizontal check exists, no consumer changes its default to match another by label or by date. Every product records which treatment it applied and from which declaration.

## 8. The per-workunit CRS-provenance census

The census is the `lidar-tools census` command. It reads labels. Agreement
between labels shows consistency and says nothing about whether the coordinates
are in the declared realization, and EPT declares no vertical CRS for it to
read. Section 9 measures that instead, and a run checks its table against the AOI.

The inputs are small remote files:

- WESM: the CSV, which has `horiz_crs`, `vert_crs`, `geoid`, `spec` and
  `lpc_link`. WESM has no 1 m tile link, only `onemeter_category` and
  `onemeter_reason`.
- Published header: `proj:wkt2` from the `.vpc` index under `lpc_link`, located
  by listing the prefix because some names differ from the workunit name. The
  indexes total 27.6 GB (median 6.7 MB, 95th percentile 35.7 MB, maximum 169
  MB). The census streams them and writes none to disk. Workunits with no index
  fall back to the map projection name in the first per-tile metadata XML, and
  the table marks those rows `metadata_xml`. That name is USGS metadata, not a
  LAS header.
- EPT: `ept.json` and `ept-build.json` for all resources, plus the resource-name
  join lidar_tools already does. A separate table lists one row per resource,
  including the 48 that no workunit joins to.
- 1 m tile label: the first, middle and last tile under each project directory.
  A directory can hold several workunits, and a tile does not say which workunit
  it came from, so the join kind (workunit, project, normalized or none) travels
  with each row.

The flags are three-valued. A missing or unplaceable side gives `na`, never a
pass. The flags are header equals WESM, header geoid equals WESM geoid, and all
files agree. All files agree compares classified realization, so string variants
do not count as disagreement. The census does not report header against tile
label as an agreement test, because every tile is bare and the test would only
restate whether the header is bare. Each row keeps its WESM fields and index
ETag, so a later run re-reads only changed rows, refreshes EPT and 1 m columns,
and keeps workunits gone from WESM as `removed`.

The census of 2026-10-31 covers all 3,301 WESM rows with no read errors:

| measure | all rows | Meets |
|---|---|---|
| workunits | 3,301 | 1,865 |
| readable published index | 2,451 | 1,704 |
| metadata XML label only | 351 | 105 |
| no declaration read | 497 | 54 |
| truncated index (`index_unparseable`) | 2 | 2 |
| EPT resource joined | 2,237 | 1,570 |

The two truncated indexes are MS_Coastal_3DEPExt_Coastal_AOI_2015 and
MA_ME_MA_QL2_UTM19_L1_2015. Missing indexes are not random: in Meets, 20 of 66
workunits that WESM declares bare NAD83 have none, against 134 of 1,718 that it
declares NAD83(2011).

Header and WESM realization differ at 53 of the 2,328 workunits with a readable
index and a placeable pair (2.3 percent), 14 of them in Meets. The 14 are:

- WESM NAD83(2011), header bare NAD83: KY_NRCS_Watersheds_2011,
  MD_PA_SandySupp_2014, MD_VA_Sandy_NCR_2014, MO_Fork_Salt_River_2011,
  VT_RutlandCo_Lot6_2013, VT_Rutland_Lot8_2013, WV_FEMA_R3_East_2016
- WESM NAD83(2011), header HARN: KS_Statewide_2017, NM_SantaFeCo_2014
- WESM bare NAD83, header NAD83(2011): CA_Sonoma_A2_2013, CA_Sonoma_A3_2013,
  MS_NRCS_LAUDERDALE_2013, NY_LongIsland_Z18_2014
- WESM HARN, header datum bare: FL_Suwannee_NCentral_2014, whose projected CRS
  name says HARN while its datum says NAD83

Six workunits carry that kind of internal conflict in the header. Of the 2,451
readable indexes, 15 mix realizations across files, and 126 hold more than one
CRS string for one realization or several. Geoid names differ from WESM at 50
workunits, and 35 of those are GEOID12A against GEOID12B. Another 775 readable
indexes with a CRS name no geoid in a form the census recognizes.

The table below counts WESM declarations by specification class. LBS 2.0 and 2.1
are classed after 1.3, because the 2020 rev A revision history places them there
and records no datum change. LBS 1.3 and later carry the NAD83(2011) "will"
clause in every text in the evidence archive. The 2.0 and 2.1 texts are absent
from the archive. "Other" holds PA11, MA11, WGS 84 and unplaceable values.

| declared base | Meets: Draft/Other | Meets: LBS 1.0-1.2 | Meets: LBS 1.3+ | Meets: all | all rows |
|---|---|---|---|---|---|
| NAD83(2011) | 20 | 682 | 1016 | 1718 | 1843 |
| NAD83(HARN) | 0 | 54 | 9 | 63 | 278 |
| bare NAD83 | 10 | 52 | 4 | 66 | 1043 |
| NAD83(NSRS2007) | 0 | 4 | 0 | 4 | 27 |
| NAD83(CORS96) | 0 | 1 | 0 | 1 | 81 |
| other | 0 | 4 | 9 | 13 | 29 |

Bare NAD83 is 3.5 percent of Meets rows and 31.6 percent of all rows. A consumer
can still read a non-Meets workunit, because 660 "Does not meet" rows have EPT.

Thirteen Meets workunits declare HARN or bare NAD83 under a 2011-requiring
specification:

- UT_FEMAHQ_B2_2018 and UT_FEMAHQ_B2_QL1_2018 (bare, Albers, LBS 1.3)
- MI_HiawathaNF_QL1_2018 and MI_HiawathaNF_QL2_2018 (bare, Albers, LBS 2.0)
- OH_Columbus_2019 (HARN, LBS 2.0)
- KS_Statewide_B7_2018 and WA_PierceCounty_1_2020 (HARN, LBS 2.1)
- WA_CentralWildfire_1/2_D22 and WA_6County_1/2_A24 (HARN, Washington State
  Plane ftUS, LBS 2023 and 2024 rev A)
- MD_Central_Processing_2/3_D24 (HARN, Maryland ftUS, LBS 2023 rev A)

KS_Statewide_B7_2018 and MI_HiawathaNF_QL1_2018 have no index, so their header
is unread. The Washington and Maryland cases look like state-plane conventions
agreed in advance rather than mislabels, but only a measurement can decide. The
other 116 HARN and bare declarations in Meets are pre-1.3 or draft-specification
collections.

## 9. The measured vertical and horizontal probe

The probe answers what labels cannot. It ran over every workunit with an EPT resource, 2,237 of them, between 2026-10-30 and 2026-11-03. Its result is the packaged table `src/lidar_tools/data/3dep_ept_provenance.csv`, one row per workunit with an EPT resource (2,237 of the 2,283 resources; WESM names no workunit for the other 46), and `scripts/build_3dep_table` rebuilds it.

It has three independent parts:

- The EPT build record. `ept-sources` holds each source file's CRS, its header ranges and its bounds after the build's transform. Comparing those shows what the build did to the coordinates, with no points read.
- The vertical measurement. Ground points from eight 300 m windows, placed on real points from the EPT root node, are compared with the USGS 1/3 arc-second DEM (`dz_13_m`). A reference in the survey's own orthometric datum separates orthometric from ellipsoidal heights by the local geoid height. Rows that could not be classed get a second pass in meters and in feet.
- The tile comparison. Where a 1 m tile joins, EPT ground points are compared with the tile (`dz_tile_m`), and a fit of that difference to the tile's surface gradient gives a horizontal offset of tile minus EPT, with a leave-one-window-out uncertainty.
- The source scan. Every current source record of every resource, 7,166,350 in all, is read for a geoid grid in its CRS and for a height change in its bounds. A build can treat its sources differently, so a sample cannot rule that out. A rebuild can also leave records of an earlier build behind, so `list.json` decides which records count wherever its point total matches `ept.json`.

The comparison needs an explicit null datum tie. PROJ's own route from EPSG:3857 to a bare NAD83 UTM code can chain NADCON5 grids. In testing, that route moved points by 0.06 m east and 0.28 m north at one Arkansas position and produced offsets close to the NADCON5 shift at most bare-NAD83 sites tested. That route therefore manufactures the signal being looked for. NAD83(2011) control workunits exposed the artifact.

### Vertical results

| `ept_vertical` | all | Meets or variance | what it means |
|---|---|---|---|
| `orthometric` | 2,112 | 1,532 | geoid-referenced heights: NAVD88 in CONUS, and at 18 rows with no NAVD88 geoid grid (Hawaii, Puerto Rico, Guam, CNMI and one in Alaska), heights within 3 m of the USGS DEM's local datum |
| `ellipsoidal_geoid_applied_at_build` | 58 | 12 | the build's transform moved Z by the geoid height |
| `ellipsoidal_source` | 2 | 0 | the source CRS is ellipsoidal |
| `feet_as_meters_geoid_applied` | 14 | 4 | heights in feet labeled as meters, minus a geoid height in meters |
| `feet_as_meters` | 1 | 0 | heights in feet labeled as meters |
| `mixed` | 7 | 1 | parts of the resource differ, so no single verdict holds |
| `unresolved` | 43 | 21 | the record and the points do not settle it, the points scatter too much to trust their median (a normalized median absolute deviation over 2 m, 24 rows), or one window lies more than 50 m from both signatures (3 rows) |

The cause of most non-orthometric rows is in the source label. A source vertical CRS whose WKT names a geoid grid through a `PROJ4_GRIDS` extension (`g2012a_conus.gtx`) made the build apply that geoid. Of the 76 resources with such a source, 56 are ellipsoidal, 14 are feet with the geoid applied, three are mixed, three are unresolved and none is orthometric. A NAVD88 label on the source therefore does not mean NAVD88 in the EPT. Two of the rows ellipsoidal at build name no grid: MI_31Co_Lenawee_2017 and TX_Eastern_B2_Z14_2018.

Seven resources are mixed. ARRA_CA_GOLDENGATE_2010 is the largest: 286 of its 1,160 sources name a grid, all at or south of about 37.78 N, so most of San Francisco is ellipsoidal and the area to the north is orthometric, a 32.5 m difference inside one resource. IN_Central_MarionCo_2016 and NY_FEMA_R2_Seneca_2012 each have one such source. Three are mixed in units, and the table marks them with the basis `sources_differ_units`. At WI_VilasCo_2013, 3 of 1,106 sources are labeled meters but hold heights in feet, so the build left them unscaled while it converted the rest, and a probe window over them sits about 1,127 m above the DEM. The first table called it orthometric, and a run there finished about 1,100 m high with no error. FL_FRANKLINCO_2007 (1 of 787 unscaled) and FL_OKALOOSACO_2008 (374 of 403 unscaled, 29 rescaled) show the same kind of split in the scan, and which part is wrong there has not been checked against points. A run over any of the three stops before any tile is built, because the check of an AOI can miss a part in feet. Setting `ept_vertical` overrides the stop for an AOI known to lie outside that part. At CO_DENVER_2008 the sources look alike, but the measurement windows show both signatures. A first version of the table read only 100 sources per resource and pooled the windows, and it called Golden Gate orthometric.

The build record and the point measurement agree at 2,182 rows. A further 24 are unresolved because of their scatter, 22 of them with the two agreeing at the median. The rest are 16 unresolved rows where they disagree or the points could not be measured, three unresolved rows with a window far from both signatures, seven mixed rows, three rows whose build bounds disagree with the points (below), one orthometric row with no usable record (IL_WestCentral_2017) and one where the local geoid is too small to separate the two cases (AK_JUNEAU_2012). As checks, the 1/3 arc-second measurement and the tile measurement differ by a median of 0.000 m with a normalized median absolute deviation of 0.025 m over 1,459 workunits, and they class 1,443 workunits with a separable geoid the same way with no exception. A separate pass compared per-file Z extremes in the published index with EPT Z extremes in the same box. At 42 of 48 ellipsoidal-at-build rows the two differ within 0.5 m of the geoid height, and at the other six within 1.3 m. Nine of 10 feet rows also fall within 0.5 m of it. So where checked, the published LAZ keeps its orthometric heights and the change is in the EPT. At 16 control rows they differ by a median of 0 and at most 1.14 m.

Build bounds alone can mislead. AK_SELandslides_1_D22, FL_Peninsular_FDEM_Highlands_2018 and MA_CentralEastern_1_2021 have bounds moved by 5 to 29 m, while their points agree with the DEM within 0.3 m. The table calls them orthometric from the points, and treats the build record as evidence rather than proof.

A window more than 50 m from both signatures fits no ground surface, and an unseen part in feet would put one there, so such a row is unresolved and the check decides. Three rows are: CO_DENVERDNC_2008, TX_MENARDCO_2006 and UT_Sanpete_2018. At the last two the scan shows one consistent build, and the windows probably hit bad points (one Sanpete source reports a maximum Z of 10,091 m). Feet rows are far from both by construction and keep their verdict.

### Horizontal results

The build records show a null tie at 2,234 resources, within 0.01 m, including 885 of the 887 built with Entwine 2.0.0 and every HARN and bare-NAD83 row with a usable record. Two have no usable record. One, WI_WASHINGTONCO_2006, shows an offset from a NAD27 source.

| tile against EPT, `tile_vs_ept` | workunits |
|---|---|
| agrees within 0.25 m | 1,033 |
| diagonal offset of 0.25 to 0.5 m | 23 |
| offset matches the HARN to WGS 84 Helmert | 12 |
| offset unexplained | 22 |
| not resolved, flat or noisy | 369 |
| no tile compared | 778 |

The noise floor comes from the 998 resolved NAD83(2011) workunits: a median of 0.04 m, a 95th percentile of 0.19 m and a 99th percentile of 0.42 m. Bare NAD83 has about the same median at 51 workunits, 0.06 m against a median expected NADCON5 shift of 0.31 m, but a wider tail: a 95th percentile of 0.82 m, with eight of the 51 unexplained. At most of those surveys EPT and the tile carry the same numbers, so neither form applied a realization shift to the other. The tail is open, and VT_Rutland_Lot8_2013 sits near the expected shift.

The exception is 12 HARN workunits: eight of KS_Statewide 2018, IN_Central_Wayne_2016, NM_MRCOG_B1_2018 and WA_CentralWildfire_1 and 2_D22. Their tile sits about 1 m from the EPT, within a median of 0.03 m and a maximum of 0.09 m of the EPSG "NAD83(HARN) to WGS 84 (3)" Helmert at that position. Their build records show a null tie, which points at the tile. That does not settle it, because the probe read no LAZ at these sites, compared one tile per workunit, and relied on a build record that misleads elsewhere. The other 20 resolved HARN workunits show no such shift. Do not compare these surveys' 1 m tiles with their EPT without allowing for the difference.

All of this compares USGS products with each other, so it does not test whether a declaration is true. That needs the external control named in rule 5. The 22 unexplained offsets are open. The epoch column records policy only: NAD83(2011) carries its 2010.0 realization epoch, and nothing else declares one.

### How lidar_tools uses the table

A row describes a resource, and a run covers one area, so a run with `ept_vertical` left at `auto` uses both. It reads the live ETag of the resource's `ept.json`, looks up the row, and compares the built mosaic with the USGS 1/3 arc-second DEM, or with COP30 where no tile exists, over bare and sparse vegetation. The choice is recorded under `ept_vertical_decision` in the processing metadata. An explicit `ept_vertical` overrides all of this.

| situation | result |
|---|---|
| Row and check agree | The run continues |
| Row and check disagree | The run stops |
| The check cannot decide: too few bare pixels, or no geoid grid or too small a geoid to separate the two cases | The row decides |
| No usable row: missing, changed or unreadable ETag, mixed in vertical reference, or unresolved | The check decides, and the run stops if it cannot |
| Heights in feet, in the whole resource or in a part of it (mixed in units) | The run stops before any tile, because neither warp gives a correct height, unless the ETag has changed, which sends the run to the check |

A run whose output CRS is EPSG:3857 is not warped, so no vertical interpretation is applied and the AOI is not checked. The heights stay as the EPT holds them, and the record carries the table's verdict with `decided_by: not_applied`. A row with heights in feet still stops such a run.

The run also stops in two cases where the bare pixels of the AOI split. At least 10 percent matching each signature means the AOI crosses a boundary inside a mixed build, and no one warp suits it. Heights in feet labeled as meters read about 2.28 times the height above the datum too high, so a part in feet sits above the signature that most of the sample matches. At least 10 percent of the bare pixels more than 50 m above that signature stops the run. A smaller excess does not stop the run, because buildings and trees inside the bare class read the same: 28 percent of the bare pixels sit 3 to 50 m high over the University of Washington campus, and 8 and 10 percent do at Golden Gate north and Las Vegas. A surface below the signature never stops the run, because a drop since the reference DEM is real change. Three kinds of part in feet therefore escape the check. The first is a part on ground below about 22 m, which reads less than 50 m high. The second is a part with no bare pixels. The third is a part on ground below the datum, as in the Salton Trough and Death Valley, which reads low. A part in feet near sea level also stays within 3 m of the expected signature on bare ground while taller surfaces are still wrong: LA_CPRA_B1_2019 is probably in feet at about 0.5 m elevation, from the second pass only, and passes the check as orthometric. The source scan behind the table is the protection in these cases, because the scan finds a build that converted some sources and not others, and a run on such a resource stops before any tile. The guard needs at least 100 bare pixels, and a smaller sample leaves the decision to the row.

The check reads a decimated grid of at most 1024 px on a side. Its run time has not been measured.

Five AOIs and five over Golden Gate exercised these cases at 2 m with an output in NAD83(2011). The agreeing rows finished within 0.1 m of the DEM plus the geoid height over all land cover at three ellipsoidal AOIs and 0.06 m at an orthometric AOI over bare ground. Golden Gate over San Francisco took the check's ellipsoidal answer with no second geoid applied, a row restored to the first version's verdict stopped there on disagreement, an AOI crossing the boundary stopped with 81 and 11 percent at the two signatures, a Marin AOI with no bare pixels stopped because neither side could decide, and a Point Reyes AOI took the check's orthometric answer and finished 0.07 m from the DEM plus the geoid height. This is one AOI per case, not a survey of the inventory.

The table changes no horizontal treatment. Runs keep the WESM base (section 10).

### Refreshing the table

A row goes stale when USGS rebuilds a resource. A run then has only the check, so it stops where the check cannot decide and loses the agreement test elsewhere. New resources behave the same way. All 2,237 ETags matched on 2026-11-02. `scripts/build_3dep_table` rebuilds the table, and its README gives the order.

### A full-resolution spot check

A full-resolution spot check remains to be done on workunits chosen from the probe, with these rules:

- Build the lidar_tools digital terrain model (DTM) from EPT and from the published LAZ for the same AOI in the source header's own CRS, and require an empty grid list in the preflight record. An output CRS on the bare NAD83 label would add one NADCON5 leg to a HARN source and manufacture a difference.
- Compare EPT with LAZ directly and each with the tile, using `gdalwarp -r average -ovr NONE` from full resolution and a Nuth and Kääb (2011) aspect fit on sloped ground with the conditioning gate on.
- Choose sites by expected shift against fit precision, across bare NAD83 and HARN, Entwine 2.0.0 and 2.1.0, and headers with and without `TOWGS84`. A HARN site with a 0.02 m expected shift cannot discriminate on 2 km x 2 km.

## 10. Open items

- LBS v1.0 to v1.2 datum clauses are not retrieved. They would date the 2011
  requirement.
- A USGS document on what the National Geospatial Technical Operations Center
  (NGTOC) does to the horizontal datum when it builds the 1 m DEM is NOT FOUND.
  The 1 m specification page is a 404. The vendor-to-tile change for
  WA_KingCo_1_2021 goes from NAD83(2011) State Plane ftUS compound to UTM 10N
  meters labeled bare NAD83, and it shows a reprojection happens. Section 9
  finds a tile and EPT difference at 12 HARN workunits and none at most others,
  and the document that would explain it is still missing.
- The 1 m product specification statement on realization: NOT FOUND.
- Build-time GDAL/PROJ versions for the EPT: NOT FOUND. The measurements in
  section 9 replace the versions.
- The header wins where it differs from WESM, at 53 workunits, 37 with EPT. The
  table's `best_realization` follows the header. lidar_tools still uses WESM for
  EPT runs, and those 37 stay on it until a measurement supports the change.
- The 22 unexplained horizontal offsets and the 43 unresolved vertical rows in
  section 9.
- The full-resolution spot check in section 9.
- The SlideRule server override facts in section 5b come from an internal audit
  of the server's CRS routes. The public record is this page.
