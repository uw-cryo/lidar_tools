"""
Create and exectute PDAL pipelines
"""

import os
import re
import sys
from dask.distributed import Client, progress, fire_and_forget

# Needs to happen before importing GDAL/PDAL. PROJ fetches datum shift grids
# over the internet; respect an explicit user setting (e.g. PROJ_NETWORK=OFF).
os.environ.setdefault("PROJ_NETWORK", "ON")
# Error out instead of silently falling back to a less accurate transformation
# when the best one is unavailable (e.g. missing geoid grid with networking
# off => heights silently wrong by the ~31 m geoid undulation in CONUS)
os.environ.setdefault("PROJ_ONLY_BEST_DEFAULT", "YES")

from lidar_tools import catalog, dsm_functions, geodesy, provenance
from pyproj import CRS
import numpy as np
from pathlib import Path
import warnings
from typing import Literal, Annotated
import geopandas as gpd
import cyclopts
import shutil
import subprocess
import yaml
from datetime import datetime
from importlib.metadata import version


def _aoi_fingerprint(gdf) -> str:
    """
    Content fingerprint of an AOI: sha256 over the normalized geometry in
    EPSG:4326. The tile grid is derived from the AOI bounds and tiles are
    named by a bare enumeration index, so an EDITED AOI at the same path
    would silently re-use tiles that cover different ground -- the path
    alone cannot detect that.
    """
    import hashlib

    wkb = gdf.to_crs("EPSG:4326").geometry.union_all().wkb
    return hashlib.sha256(wkb).hexdigest()[:16]


def read_aoi(geometry: str) -> gpd.GeoDataFrame:
    """
    Read the AOI file and normalize it to ONE feature (the union of all
    features, with a stderr warning when there were several).

    `search` and `_aoi_fingerprint` already union; this makes the engine
    and the driver agree with them, so a per-feature frame never reaches
    the area check or the extent logic (where overlapping features would
    be double-counted and a per-row truth test failed opaquely).
    """
    gdf = gpd.read_file(geometry)
    if len(gdf) > 1:
        print(
            f"WARNING: AOI file {geometry} has {len(gdf)} features; "
            "processing their union as one AOI",
            file=sys.stderr,
        )
        gdf = gpd.GeoDataFrame(geometry=[gdf.geometry.union_all()], crs=gdf.crs)
    return gdf


#: Parameters that shape tile CONTENT. A resume skips existing tiles, so
#: these must match the run that produced them. `resolution` and
#: `threedep_project` are excluded deliberately: they live in the filename
#: prefix, so a change lands in a different record entirely. `products`
#: is excluded because resuming to ADD a product legitimately reuses the
#: shared point reads.
RESUME_TILE_PARAMS = (
    "geometry_fingerprint",
    "input",
    "src_crs",
    "dst_crs",
    "dsm_gridding_choice",
    "tile_size",
    "filter_noise",
    "height_above_ground_threshold",
    "proj_pipeline",
    "ept_vertical",
    "geoid_override",
    "output_datum",
    "coord_epoch",
)


def _normalize_param(key: str, value):
    """Path-valued parameters compare by resolved path, so the same
    directory spelled relatively or with a trailing slash is the same
    value; everything else compares as-is. proj_pipeline is deliberately
    NOT in that set -- it is a PROJ pipeline string ('+proj=pipeline
    ...'), and resolving it would make the comparison cwd-dependent.
    CRS-file parameters (src_crs/dst_crs) never reach here: they compare
    by CRS CONTENT in check_resume_compatible."""
    if value is None:
        return None
    if key == "input":
        if value == "EPT_AWS":
            return value
        try:
            return str(Path(value).resolve())
        except OSError:
            return str(value)
    return value


def _read_crs_param(value) -> CRS | None:
    """The CRS content of a CRS-file parameter, or None when the value is
    unset or the file is missing/unreadable (e.g. a batch directory that
    was relocated after the run recorded an absolute path)."""
    if value is None:
        return None
    try:
        return CRS.from_string(Path(value).read_text())
    except Exception:
        return None


def check_resume_compatible(prior: dict | None, current: dict) -> list[str]:
    """
    Refuse a resume whose tile-shaping parameters CHANGED; report (but do
    not block on) parameters that cannot be verified.

    The design centre is re-running the identical command after an
    interrupted run, so anything unverifiable must stay a warning: a
    changed parameter is a user action worth blocking, but a record that
    simply predates a parameter is not, and refusing there would block
    resume into every directory written before that parameter existed.

    `prior` is the previous run's ``input_parameters`` mapping, or None
    when the record is missing/unreadable.

    Returns
    -------
    list[str]
        Parameters that could not be verified (absent from the prior
        record, or the whole record unreadable). Empty when fully
        verified. The caller warns and records this.

    Raises
    ------
    ValueError
        Only when a parameter present in both records disagrees.
    """
    if prior is None:
        return list(RESUME_TILE_PARAMS)
    mismatched, unverifiable = [], []
    for key in RESUME_TILE_PARAMS:
        if key not in prior:
            # e.g. a record written before this parameter was recorded at
            # all: unknowable, not disagreement
            unverifiable.append(key)
        elif key in ("src_crs", "dst_crs"):
            # compare by CRS CONTENT, not recorded path: relocating a
            # batch directory moves its shared WKT file with it, and the
            # stale absolute path must not block resume (PCD sweep find,
            # 2026-08-23). An unreadable side is unknowable -> warn lane.
            if str(prior.get(key)) == str(current.get(key)):
                continue  # identical value (both None included): no change
            if (prior.get(key) is None) != (current.get(key) is None):
                # unset-vs-set IS a change the user made (e.g. adding
                # --src-crs on re-invoke): block, never warn — resuming
                # would mix tiles gridded under two source-CRS assumptions
                mismatched.append((key, prior.get(key), current.get(key)))
                continue
            prior_crs = _read_crs_param(prior.get(key))
            current_crs = _read_crs_param(current.get(key))
            if prior_crs is None or current_crs is None:
                # both SET but at least one file unreadable (relocated
                # batch, unmounted volume): unknowable -> warn lane
                unverifiable.append(key)
            elif prior_crs != current_crs:
                mismatched.append((key, prior.get(key), current.get(key)))
        elif _normalize_param(key, prior.get(key)) != _normalize_param(
            key, current.get(key)
        ):
            mismatched.append((key, prior.get(key), current.get(key)))
    if mismatched:
        detail = "; ".join(
            f"{k} (was {a!r}, now {b!r})" for k, a, b in sorted(mismatched)
        )
        raise ValueError(
            f"Cannot resume into this output directory: {detail}. Resuming "
            "would reuse tiles built with different settings while the "
            "metadata records only the new ones. Use a fresh output "
            "directory, or delete this one to rebuild from scratch."
        )
    return unverifiable


def _write_processing_metadata(
    output_dir: Path,
    filename_prefix: str,
    geometry: str,
    input: str,
    output: str,
    src_crs: str,
    dst_crs: str,
    resolution: float,
    dsm_gridding_choice: str,
    products: str,
    threedep_project: str | None,
    tile_size: float,
    num_process: int,
    overwrite: bool,
    cleanup: bool,
    proj_pipeline: str,
    filter_noise: bool,
    height_above_ground_threshold: float,
    quiet: bool,
    ept_vertical: str = "auto",
    resume: bool = False,
    geoid_override: str = "declared",
    output_datum: str = "wgs84_g2139",
    coord_epoch: float = None,
    geometry_fingerprint: str = None,
    resume_unverified: list = None,
) -> None:
    """
    Write processing metadata to a YAML file in the output directory.

    Parameters
    ----------
    output_dir
        Path to the output directory where the metadata file will be written.
    geometry, input, output, src_crs, dst_crs, resolution, dsm_gridding_choice,
    products, threedep_project, tile_size, num_process, overwrite, cleanup,
    proj_pipeline, filter_noise, height_above_ground_threshold, quiet
        All input parameters from the rasterize function.

    Returns
    -------
    None
    """
    metadata: dict = {
        "lidar_tools_version": version("lidar_tools"),
        "processing_timestamp": datetime.now().astimezone().isoformat(),
        "input_parameters": {
            "geometry": str(geometry),
            # content fingerprint: the path alone cannot detect an AOI
            # edited in place, which would invalidate every existing tile
            "geometry_fingerprint": geometry_fingerprint,
            # parameters a resume could not check against the earlier
            # run's record (absent there), so provenance stays honest
            "resume_unverified": resume_unverified,
            "input": str(input),
            "output": str(output),
            "src_crs": str(src_crs) if src_crs else None,
            "dst_crs": str(dst_crs) if dst_crs else None,
            "resolution": resolution,
            "dsm_gridding_choice": dsm_gridding_choice,
            "products": products,
            "threedep_project": threedep_project,
            "tile_size": tile_size,
            "num_process": num_process,
            "overwrite": overwrite,
            "cleanup": cleanup,
            "proj_pipeline": str(proj_pipeline) if proj_pipeline else None,
            "filter_noise": filter_noise,
            "height_above_ground_threshold": height_above_ground_threshold,
            "quiet": quiet,
            "ept_vertical": ept_vertical,
            "resume": resume,
            "geoid_override": geoid_override,
            # the auto-built target is derived from these two, so without
            # them a run with dst_crs=None cannot be reproduced from its
            # own metadata
            "output_datum": output_datum,
            "coord_epoch": coord_epoch,
        },
    }
    # exact code state for reproducing branch-based production runs
    try:
        metadata["git_commit"] = subprocess.check_output(
            ["git", "describe", "--always", "--dirty", "--abbrev=12"],
            cwd=Path(__file__).parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.SubprocessError, OSError):
        metadata["git_commit"] = None

    metadata_file = output_dir / f"{filename_prefix}-processing_metadata.yaml"
    with open(metadata_file, "w") as f:
        yaml.dump(metadata, f, default_flow_style=False, sort_keys=False)

    print(f"Processing metadata written to {metadata_file}")


def _metadata_path(output_dir: Path, filename_prefix: str | None = None) -> Path:
    """The directory's processing-metadata file: <prefix>-processing_metadata
    .yaml (prefix = AOI + posting + project), falling back to the legacy bare
    processing_metadata.yaml of pre-2026-07-13 runs.

    A run passes its own `filename_prefix` so its updates always land in its
    own record, even when the directory holds another run's metadata (e.g.
    a resume at a different resolution). Without one, the file must be
    unambiguous."""
    output_dir = Path(output_dir)
    if filename_prefix is not None:
        own = output_dir / f"{filename_prefix}-processing_metadata.yaml"
        if own.exists():
            return own
    hits = sorted(output_dir.glob("*-processing_metadata.yaml"))
    if len(hits) > 1:
        # e.g. a --resume into the same directory at a different resolution:
        # updates would silently land in the alphabetically-first (stale)
        # run's record and corrupt it with mixed-run sections
        raise RuntimeError(
            f"Multiple processing-metadata files in {output_dir}: "
            f"{[h.name for h in hits]}. The directory mixes runs with "
            "different filename prefixes (resolution/project); use a fresh "
            "output directory or remove the stale run's files."
        )
    return hits[0] if hits else Path(output_dir) / "processing_metadata.yaml"


def _update_processing_metadata(
    output_dir: Path, section: str, data, filename_prefix: str | None = None
) -> None:
    """
    Merge a top-level section into an existing processing-metadata file.

    Parameters
    ----------
    output_dir
        Directory containing the processing-metadata file.
    section
        Top-level key to set or replace.
    data
        YAML-serializable content for the section.
    filename_prefix
        The calling run's filename prefix; targets that run's own record
        when the directory holds more than one.

    Returns
    -------
    None
    """
    metadata_file = _metadata_path(output_dir, filename_prefix)
    metadata: dict = {}
    if metadata_file.exists():
        with open(metadata_file) as f:
            metadata = yaml.safe_load(f) or {}
    metadata[section] = data
    with open(metadata_file, "w") as f:
        yaml.dump(metadata, f, default_flow_style=False, sort_keys=False)


def _cleanup_intermediates(outdir: Path) -> None:
    """
    Remove per-tile intermediates so the run directory keeps only final
    products, WKT CRS definitions and metadata: per-tile rasters + cache LAZ
    from tiles/<product>/ and tiles/cache/ (cache normally deleted in-task;
    this is the backstop for hard kills), pipeline JSONs from pipelines/,
    top-level *temp.tif mosaics, and the judicious extent polygon (the
    250 m-buffered AOI used for the point queries — derivable, so pure
    clutter after a successful run; failed runs keep it for debugging).
    """
    for subdir_name, patterns in (
        ("tiles", ["*_tile_aoi_*.tif*", "*_cache_tile_aoi_*.laz"]),
        ("pipelines", ["pipeline*.json"]),
    ):
        subdir = outdir / subdir_name
        for pattern in patterns:
            for file in subdir.rglob(pattern):
                file.unlink()
        # deepest-first so emptied product subdirs go before tiles/ itself
        for child in sorted(subdir.rglob("*"), reverse=True):
            if child.is_dir():
                try:
                    child.rmdir()
                except OSError:
                    pass  # still holds files we keep
        try:
            subdir.rmdir()
        except OSError:
            pass  # missing, or still holds files we keep
    for file in outdir.glob("*temp.tif"):
        file.unlink()
    (outdir / "judicious_extent_polygon.geojson").unlink(missing_ok=True)


def rasterize_project(
    geometry: str,
    input: str = "EPT_AWS",
    output: str = "/tmp/lidar-tools-output",
    src_crs: str = None,
    dst_crs: str = None,
    output_datum: Literal[
        "wgs84_g2139",
        "nad83_2011",
        "wgs84_g1674",
        "itrf2020",
        "itrf2008",
        "itrf2014",
    ] = "wgs84_g2139",
    resolution: float = 1.0,
    dsm_gridding_choice: str = "first_idw",
    products: str = "all",
    threedep_project: str = None,
    tile_size: float = 1.0,
    num_process: int = 1,
    overwrite: Annotated[bool, cyclopts.Parameter(negative="")] = False,
    cleanup: bool = True,
    proj_pipeline: str = None,
    filter_noise: bool = True,
    height_above_ground_threshold: float = None,
    quiet: Annotated[bool, cyclopts.Parameter(negative="")] = False,
    ept_vertical: Literal["auto", "geoid", "ellipsoid"] = "auto",
    geoid_override: Literal["declared", "best-available"] = "declared",
    resume: Annotated[bool, cyclopts.Parameter(negative="")] = False,
    coord_epoch: float = None,
    wesm_gdf: gpd.GeoDataFrame = None,
    ept_index_gdf: gpd.GeoDataFrame = None,
) -> None:
    """
    Create a Digital Surface Model (DSM), Digital Terrain Model (DTM) and/or Intensity raster from point cloud data.

    Parameters
    ----------
    geometry
        Path to the vector dataset containing a single polygon that defines the processing extent.
    input
        Path to directory containing input LAS/LAZ files, otherwise uses USGS 3DEP EPT data on AWS.
    output
        Path to output directory.
    src_crs
        Path to file with PROJ-supported CRS definition to override CRS of input files.
    dst_crs
        Path to file with PROJ-supported CRS definition for the output. If unspecified, a local UTM CRS is auto-built for the AOI (datum per `output_datum`).
    output_datum
        Datum realization of the auto-built local-UTM target, used only when
        `dst_crs` is not given. Dynamic frames (outputs stamped at epoch
        2010.0, or at `coord_epoch` when given): 'wgs84_g2139' (default),
        'wgs84_g1674', 'itrf2020', 'itrf2014', 'itrf2008'. Static:
        'nad83_2011' (the source realization of 3DEP; ellipsoidal heights,
        no epoch stamp, no ITRF Helmert). For any other target, pass an
        explicit `dst_crs` WKT file.
    coord_epoch
        Target coordinate epoch (decimal year) for a DYNAMIC output frame:
        the transformation is pinned to this epoch and the epoch is stamped
        on the outputs. Only meaningful with a dynamic `output_datum`
        (ITRF/WGS84 realizations); rejected for the plate-fixed
        'nad83_2011'. Default None stamps
        geodesy.DEFAULT_COORDINATE_EPOCH (2010.0) — chosen because 3DEP
        surveys are epoch-reduced to 2010.0 in NAD83(2011) — NOT the target
        frame's own reference epoch.
    resolution
        Square output raster posting in units of `dst_crs`.
    dsm_gridding_choice
        The gridding method to use for DSM generation. 'first_idw' uses the first and only returns which are gridded using IDW, 'n-pct' computes points matching the nth percentile in a pointview (e.g., 98-pct), which are gridded using the max binning operator.
    products
        Comma-separated output products to generate: any subset of dsm,
        dtm_no_fill, dtm_fill, intensity (e.g. "dsm,intensity"). Aliases:
        "all" (default) = every product; "dtm" = both DTM variants. All
        requested products for a tile are generated from a single point
        read.
    wesm_gdf, ept_index_gdf
        Pre-loaded WESM rows / EPT boundary index handed down by the
        batch driver so an N-project batch does not refetch them N
        times; fetched here when omitted (direct API use).
    threedep_project
        The one concrete WESM workunit to read (e.g. "AZ_PimaCo_1_2021");
        its EPT resource name is resolved automatically. Required on the
        EPT path — selection policy ("auto"/"latest"/explicit lists) lives
        in the public `rasterize` command, which resolves it before calling
        here. On the local path (input = LAZ directory) it optionally names
        the survey the files belong to, for WESM record pinning.
    tile_size
        The size of rasterized tiles processed from input EPT point clouds in units of `dst_crs`.
    num_process
        Number of processes to run PDAL pipelines in parallel.
    overwrite
        Overwrite output files if they already exist.
    cleanup
        Remove the intermediate tif files, keep only final mosaiced rasters.
    proj_pipeline
        An explicit PROJ pipeline string for the point-cloud reprojection,
        used together with `dst_crs`. Leave unset to let PROJ select the
        operation (the pre-run gate verifies it is rigorous).
    filter_noise
        Remove noise points (classification==18 and classification==7) from the point cloud before DSM, DTM and surface intensity processing. Default is True.
    height_above_ground_threshold
        If specified, the height above ground (HAG) will be calculated using all nearest ground classied points, and all points greater than this value will be classified as noise, by default None.
    quiet
        Suppress dask progress bar (useful for CI logs)
    ept_vertical
        Vertical interpretation of the EPT source heights: 'auto' decides
        empirically per run (bare-ground sample vs the USGS 1/3 arc-second
        DEM, or COP30 where it has no tile) and from the measured provenance
        table when the EPT build matches its row. The two must agree, and the
        table decides where the sample cannot. 'geoid' (NAVD88 orthometric)
        or 'ellipsoid' skip both when the source datum is known
        (e.g. from per-survey metadata) or when the check cannot sample
        reliably (steep terrain, snow, small AOIs).
    geoid_override
        'declared' (default) REQUIRES the survey's declared production
        geoid grids for the vertical transform — the run hard-fails rather
        than silently substituting another model (cm-level bias), and also
        hard-fails when the WESM record (the declaration's source) cannot
        be fetched. 'best-available' consciously accepts substitution when
        the declared grids (or the WESM record) cannot be used; it does
        NOT force the ranked model when the declared grids are usable —
        the declared geoid still wins.
    resume
        Continue an interrupted run in an existing output directory: tiles
        whose outputs already exist and pass a deep validity check are
        skipped; truncated/invalid tiles are recomputed. Mutually exclusive
        with overwrite.

    Returns
    -------
    None
    """
    if dsm_gridding_choice != "first_idw" and not re.match(
        r"^\d{1,2}-pct$", dsm_gridding_choice
    ):
        raise ValueError(
            f"Invalid dsm_gridding_choice: {dsm_gridding_choice}. Must be 'first_idw' or match the format 'n-pct' (e.g., '98-pct')."
        )

    # canonical product names (validates the selection early)
    requested = dsm_functions.parse_products(products)

    # Argument-only validation precedes ANY filesystem or network step:
    # with overwrite=True the branch further down deletes the existing
    # output directory, so rejecting a call after it would destroy prior
    # products in exchange for an error message.
    # Selection policy (auto/latest/lists) lives in the public rasterize
    # command; by the time this engine runs, the survey is one concrete
    # workunit (EPT path) or None (local path, optionally pinned by name).
    if input == "EPT_AWS" and threedep_project is None:
        raise ValueError(
            "threedep_project is required on the EPT path: pass one "
            "concrete WESM workunit (selection happens in `rasterize`)"
        )
    if str(threedep_project).casefold() in ("all", "latest", "auto"):
        # the old engine accepted these keywords; treating them as literal
        # workunit names now would fail later with a misleading
        # workunit-not-found error
        raise ValueError(
            f"threedep_project='{threedep_project}' is a selection keyword, "
            "resolved by the public `rasterize` command; this engine takes "
            "one concrete WESM workunit name"
        )
    if input != "EPT_AWS" and not Path(input).resolve().name:
        raise ValueError(
            f"cannot derive a project key from input '{input}' "
            "(filesystem root?); the run needs a nameable input directory"
        )

    # Parse input polygon CRS and check that area isn't too large
    gdf = read_aoi(geometry)
    _check_polygon_area(gdf)
    geometry_fingerprint = _aoi_fingerprint(gdf)
    input_crs = gdf.crs.to_wkt()
    # lon/lat AOI bounds for scoping PROJ transformation selection
    aoi_lonlat = tuple(gdf.to_crs("EPSG:4326").total_bounds)

    if overwrite and resume:
        raise ValueError("--overwrite and --resume are mutually exclusive")
    if coord_epoch is not None and dst_crs is None and output_datum == "nad83_2011":
        # fail here with the reason, not hours later deep in
        # epoch_pinned_pipeline's +proj=helmert requirement
        raise ValueError(
            "--coord-epoch applies to dynamic-frame targets only: "
            "NAD83(2011) is plate-fixed (epoch-invariant), so there is no "
            "epoch-dependent transformation to pin. Drop --coord-epoch or "
            "choose a dynamic --output-datum (e.g. itrf2020, wgs84_g2139)."
        )

    outdir = Path(output)
    if outdir.exists():
        if resume:
            print(
                f"Resuming into existing output path: {outdir} "
                "(existing valid tiles will be skipped)"
            )
        elif overwrite:
            print(f"Overwriting existing output path: {outdir}")
            if outdir.is_file():
                outdir.unlink()
            elif outdir.is_dir():
                shutil.rmtree(outdir)
        else:
            raise FileExistsError(
                f"Output directory {outdir} already exists. Re-invoke with "
                "--resume to continue an interrupted run, or delete the "
                "directory to rebuild it from scratch."
            )

    # Set output filename prefix based on input polygon name + grid posting
    # + specific 3DEP project (e.g. aoi_1m_AZ_PimaCo_1_2021-DSM_mos.tif), so
    # mixed-resolution runs and per-project mosaics pulled out of their
    # directories stay distinguishable
    outdir.mkdir(parents=True, exist_ok=True)
    filename_prefix = f"{Path(geometry).stem}_{resolution:g}m"
    if threedep_project is not None:
        filename_prefix = f"{filename_prefix}_{threedep_project}"
    elif input != "EPT_AWS":
        # local runs key on the input directory name (resolved, so '.'
        # yields the real name), so two local runs into one output
        # directory cannot collide on bare AOI+posting
        filename_prefix = f"{filename_prefix}_{Path(input).resolve().name}"
    output_prefix = outdir / filename_prefix

    # A resume skips existing valid tiles, so the parameters that shape
    # tile CONTENT must match the run that produced them -- otherwise the
    # final mosaic silently mixes settings while the metadata rewrite
    # below records only the new ones (falsified provenance). Checked
    # against the existing record before that rewrite destroys it.
    # resolution and threedep_project live in the filename prefix (a
    # mismatch lands in a different record and trips _metadata_path);
    # products may differ (resuming to ADD products reuses shared tiles).
    resume_unverified: list[str] = []
    if resume:
        # _metadata_path also finds the legacy bare-name record of
        # pre-2026-07-13 runs, which a direct prefixed lookup misses
        prior_meta = _metadata_path(outdir, filename_prefix)
        prior_params: dict | None = None
        if prior_meta.exists():
            try:
                with open(prior_meta) as f:
                    loaded = yaml.safe_load(f) or {}
                prior_params = loaded.get("input_parameters")
                if not isinstance(prior_params, dict):
                    prior_params = None
            except (yaml.YAMLError, OSError):
                prior_params = None
            if prior_params is None:
                # a hard kill mid-rewrite can truncate the YAML -- keep the
                # damaged file instead of letting the rewrite below erase
                # the only record of what the surviving tiles were built with
                damaged = prior_meta.with_suffix(prior_meta.suffix + ".damaged")
                try:
                    prior_meta.replace(damaged)
                    print(
                        f"WARNING: {prior_meta.name} was unreadable; kept as "
                        f"{damaged.name}",
                        file=sys.stderr,
                    )
                except OSError:
                    pass
        resume_unverified = check_resume_compatible(
            prior_params,
            {
                "geometry_fingerprint": geometry_fingerprint,
                # parameters a resume could not check against the earlier
                # run's record (absent there), so provenance stays honest
                "resume_unverified": resume_unverified,
                "input": str(input),
                "src_crs": str(src_crs) if src_crs else None,
                "dst_crs": str(dst_crs) if dst_crs else None,
                "dsm_gridding_choice": dsm_gridding_choice,
                "tile_size": tile_size,
                "filter_noise": filter_noise,
                "height_above_ground_threshold": height_above_ground_threshold,
                "proj_pipeline": str(proj_pipeline) if proj_pipeline else None,
                "ept_vertical": ept_vertical,
                "geoid_override": geoid_override,
                "output_datum": output_datum,
                "coord_epoch": coord_epoch,
            },
        )
        if resume_unverified and prior_meta.exists():
            print(
                "WARNING: resuming, but the earlier run did not record "
                f"{sorted(resume_unverified)}, so tiles being re-used could "
                "not be verified against this run's settings",
                file=sys.stderr,
            )

    # Write processing metadata to YAML file
    _write_processing_metadata(
        output_dir=outdir,
        filename_prefix=filename_prefix,
        geometry=geometry,
        input=input,
        output=output,
        src_crs=src_crs,
        dst_crs=dst_crs,
        resolution=resolution,
        dsm_gridding_choice=dsm_gridding_choice,
        products=products,
        threedep_project=threedep_project,
        tile_size=tile_size,
        num_process=num_process,
        overwrite=overwrite,
        cleanup=cleanup,
        proj_pipeline=proj_pipeline,
        filter_noise=filter_noise,
        height_above_ground_threshold=height_above_ground_threshold,
        quiet=quiet,
        ept_vertical=ept_vertical,
        resume=resume,
        output_datum=output_datum,
        coord_epoch=coord_epoch,
        geometry_fingerprint=geometry_fingerprint,
        resume_unverified=resume_unverified or None,
        geoid_override=geoid_override,
    )
    _update_processing_metadata(
        outdir,
        "run_status",
        {"state": "started", "timestamp": datetime.now().astimezone().isoformat()},
        filename_prefix=filename_prefix,
    )

    # Create custom 3D CRS UTM WKT2 for the AOI's local zone on the selected
    # output datum realization, built programmatically with pyproj (correct
    # southern-hemisphere false northing; no runtime network fetch of a WKT
    # template). Default is the dynamic WGS 84 (G2139); output_datum can
    # select the static NAD83(2011) source realization instead.
    if dst_crs is None:
        epsg_code = gdf.estimate_utm_crs().to_epsg()
        out_crs_obj, wkt_name = geodesy.build_utm_target(epsg_code, output_datum)
        dst_crs = geodesy.write_crs_file(out_crs_obj, outdir / wkt_name)

    # Configure output raster extents and posting based on input polygon
    with open(dst_crs, "r") as f:
        contents = f.read()
        out_crs = CRS.from_string(contents)
    out_extent = gdf.to_crs(out_crs).total_bounds
    final_out_extent = dsm_functions.tap_bounds(out_extent, res=resolution)
    # fix extent precision with respect to input resolution
    # from https://www.reddit.com/r/pythontips/comments/zw5ana/how_to_count_decimal_places/
    import decimal

    d = decimal.Decimal(str(resolution))
    precision = abs(d.as_tuple().exponent)
    final_out_extent = [np.round(val, precision) for val in final_out_extent]

    # TODO: simplify and use tempfile (https://github.com/uw-cryo/lidar_tools/pull/25#discussion_r2177660328)
    # TODO: here and elsewhere use logging instead of prints
    print(f"Output extent in target CRS is {final_out_extent}")
    gdf_out = gdf.to_crs(out_crs)
    # This is problematic if output CRS is units of decimal degrees, instead of meters
    gdf_out["geometry"] = gdf_out["geometry"].buffer(250)  # NOTE: assumes meters
    gdf_out = gdf_out.to_crs(input_crs)
    extent_polygon = outdir / "judicious_extent_polygon.geojson"
    gdf_out.to_file(extent_polygon, driver="GeoJSON")

    # validated above, before the overwrite branch could delete anything
    process_specific_3dep_survey = threedep_project

    if filter_noise:
        filter_high_noise = True
        filter_low_noise = True
    else:
        filter_high_noise = False
        filter_low_noise = False

    # Per-survey record (WESM): pinned into processing metadata and — on the
    # EPT path — used to drive datum handling (declared horizontal realization
    # as the base datum for the EPT null-tie interpretation, and production
    # geoid model). The workunit is the one explicitly requested, or, for
    # local (staged-LAZ) inputs, the input directory's name when it matches a
    # WESM workunit — staged 3DEP downloads are conventionally named by
    # workunit, and without this fallback local-path runs carried NO survey
    # record, so downstream consumers (preview footers, report-metrics,
    # fetch-reports) under-reported the batch's projects.
    survey_record = None
    ept_base_epsg = geodesy.NAD83_2011_EPSG
    geoid_hint = None
    pin_workunit = process_specific_3dep_survey
    workunit_derived = False
    if pin_workunit is None and input != "EPT_AWS":
        # prefer the literal name: a workunit-named symlink pointing at a
        # staging directory must still pin that workunit
        pin_workunit = Path(input).name or Path(input).resolve().name
        workunit_derived = True
    if pin_workunit is not None:
        try:
            survey_record = (
                catalog.record_from_wesm(wesm_gdf, pin_workunit)
                if wesm_gdf is not None
                else catalog.workunit_record(gdf, pin_workunit)
            )
        except Exception as e:
            if workunit_derived:
                # a local dir not named after a WESM workunit is normal —
                # note it and move on
                print(f"No WESM record pinned for local input '{pin_workunit}' ({e})")
            elif input != "EPT_AWS":
                # explicit workunit on the local path: the record is
                # metadata-only, so a fetch failure only loses provenance
                print(
                    f"WARNING: could not fetch the WESM record for "
                    f"'{pin_workunit}' ({e}); no survey record will be "
                    "pinned for this local-input run",
                    file=sys.stderr,
                )
            elif geoid_override == "declared":
                # Without the WESM record there is no declared geoid to
                # require, so proceeding would silently reintroduce
                # best-available substitution — a network blip must not
                # decide the geoid.
                raise RuntimeError(
                    f"Could not fetch the WESM record for "
                    f"'{pin_workunit}' ({e}), so the survey's "
                    "declared production geoid cannot be required. Retry (WESM "
                    "reads are transient-failure-prone), or consciously accept "
                    "best-available datum handling with "
                    "--geoid-override best-available."
                ) from e
            else:
                print(
                    f"WARNING: could not fetch the WESM record for "
                    f"'{pin_workunit}' ({e}); geoid-override "
                    "accepted — using default datum handling (NAD83(2011), best "
                    "available geoid)",
                    file=sys.stderr,
                )
        if survey_record is not None:
            _update_processing_metadata(
                outdir,
                "survey_records",
                [survey_record],
                filename_prefix=filename_prefix,
            )
        if survey_record is not None and input == "EPT_AWS":
            # datum-handling side effects apply to the EPT path only; local
            # inputs keep their file-declared CRS handling unchanged
            if survey_record.get("horiz_crs"):
                # hard-errors on non-NAD83-family (e.g. Pacific-plate PA11)
                ept_base_epsg = geodesy.geographic_base_epsg(survey_record["horiz_crs"])
            # Resolve the declared production geoid to the exact PROJ grid
            # files for this AOI (GEOID12A -> GEOID12B grids outside PR/USVI
            # per NGS; declared-but-unmappable raises rather than substituting)
            declared_geoid = geodesy.resolve_declared_geoid(
                survey_record.get("geoid"), aoi_lonlat
            )
            geoid_hint = declared_geoid["grids"] if declared_geoid else None
            if declared_geoid is not None:
                _update_processing_metadata(
                    outdir,
                    "declared_geoid",
                    declared_geoid,
                    filename_prefix=filename_prefix,
                )
                sub = (
                    f" (using {declared_geoid['model']} grids: NGS-identical "
                    "outside Puerto Rico/USVI)"
                    if declared_geoid["substituted_for"]
                    else ""
                )
                print(
                    f"Declared geoid {declared_geoid['declared']} -> "
                    f"required grids {declared_geoid['grids']}{sub}"
                )
            print(
                f"Survey record pinned: {pin_workunit} "
                f"(base datum EPSG:{ept_base_epsg}, geoid "
                f"{survey_record.get('geoid')}, ql {survey_record.get('ql')})"
            )
        elif survey_record is not None:
            print(
                f"Survey record pinned (metadata only, local input): "
                f"{pin_workunit} (ql {survey_record.get('ql')}, "
                f"{survey_record.get('collect_start')} - "
                f"{survey_record.get('collect_end')})"
            )

    # EPT resource names are frozen at entwine-build time and drift from
    # current WESM workunit names; resolve the alias once, loudly, before
    # any tiling — a bare == join silently yields 0 readers for most of
    # the pre-2018 archive. The WESM record above keeps the workunit name;
    # only the reader join uses the resolved EPT name.
    table_vertical = None
    if input == "EPT_AWS" and process_specific_3dep_survey is not None:
        # the batch driver passes its already-loaded index; a direct API
        # call fetches it here
        if ept_index_gdf is None:
            ept_index_gdf = catalog.load_ept_resources()
        ept_resolution = catalog.resolve_ept_resource(
            process_specific_3dep_survey, ept_index_gdf
        )
        resolved_ept_name = ept_resolution["ept_name"]
        print(
            f"EPT resource resolved: {process_specific_3dep_survey} -> "
            f"{resolved_ept_name} (tier {ept_resolution['tier']}, "
            f"{len(ept_resolution['candidates'])} candidate(s))"
        )
        boundary = ept_index_gdf[ept_index_gdf["name"] == resolved_ept_name]
        intersects_aoi = bool(
            boundary.to_crs(gdf.crs).intersects(gdf.union_all()).any()
        )
        if not intersects_aoi:
            print(
                f"NOTE: resolved EPT boundary for {resolved_ept_name} does "
                "not intersect the AOI; expecting a no-data outcome",
                file=sys.stderr,
            )
        ept_resolution["boundary_intersects_aoi"] = intersects_aoi
        _update_processing_metadata(
            outdir, "ept_resolution", ept_resolution, filename_prefix=filename_prefix
        )
        process_specific_3dep_survey = resolved_ept_name
        if ept_vertical == "auto":
            # Fail before any tile is built when the measured table says no
            # warp branch gives a correct height
            table_vertical = provenance.ept_vertical_decision(resolved_ept_name)
            if not table_vertical["usable"]:
                raise ValueError(
                    f"EPT resource {resolved_ept_name} holds heights in feet "
                    "labeled as meters, in all or in part "
                    f"({table_vertical['verdict']}, "
                    f"{table_vertical['verdict_basis']}, see "
                    "docs/3dep_datum_provenance.md section 9). Neither the "
                    "geoid nor the ellipsoid warp gives a correct height "
                    "there, so use the published LAZ, or set ept_vertical "
                    "after checking that the AOI lies outside the part in feet."
                )

    # TODO: create EPT for local laz for common workflow? https://github.com/uw-cryo/lidar_tools/issues/14#issuecomment-3076045321
    # SB note: The main reason for seperate EPT and local laz pipelines is the difference in projection handling, not much due to difference in file formats.
    # Fail fast, before hours of tile compute, if PROJ cannot rigorously
    # perform the datum transformations this run will need (e.g. missing
    # geoid grids would otherwise surface as a silent ~31 m vertical error
    # or a crash at the final warp stage)
    transform_checks = []
    ept_checks = {}

    if input == "EPT_AWS":
        print("Processing 3DEP EPT tiles from AWS")
        if out_crs != CRS.from_epsg(3857):
            # both candidate source interpretations of EPT data; which one
            # applies is decided empirically (or by ept_vertical) after
            # mosaicking. The selected PROJ pipelines are enforced at the
            # final warps (gdalwarp -ct).
            for key, branch, ept_src_crs, grids_hint in [
                (
                    "geoid",
                    f"geoid (EPSG:3857 as base EPSG:{ept_base_epsg} + NAVD88 heights)",
                    geodesy.build_ept_3857_navd88_compound(base_epsg=ept_base_epsg),
                    geoid_hint,
                ),
                (
                    "ellipsoid",
                    f"ellipsoid (EPSG:3857 as base EPSG:{ept_base_epsg} 3D)",
                    geodesy.build_ept_3857_nad83_2011(base_epsg=ept_base_epsg),
                    None,
                ),
            ]:
                # no silent geoid fallback: the declared grids are REQUIRED
                # (constructed explicitly when EPSG supersession hides the
                # operation); substitution only via --geoid-override
                record = geodesy.preflight_vertical_transform(
                    ept_src_crs,
                    out_crs,
                    aoi_bounds=aoi_lonlat,
                    require_grids=grids_hint,
                    allow_geoid_fallback=(geoid_override == "best-available"),
                )
                record["branch"] = branch
                transform_checks.append(record)
                ept_checks[key] = record
        tile_jobs = dsm_functions.create_ept_3dep_pipeline(
            extent_polygon,
            dst_crs,
            output_prefix,
            buffer_value=10 * resolution,  # buffer is based on output resolution
            tile_size_km=tile_size,  # TODO: ensure we can do non-km units
            dsm_gridding_choice=dsm_gridding_choice,
            survey_name=process_specific_3dep_survey,
            ept_index_gdf=ept_index_gdf,
            filter_high_noise=filter_high_noise,
            filter_low_noise=filter_low_noise,
            hag_nn=height_above_ground_threshold,
            raster_resolution=resolution,
            products=requested,
        )
    else:
        print(f"Processing local laz files from {input}")
        if src_crs:
            with open(src_crs, "r") as f:
                contents = f.read()
                src_projcrs = CRS.from_string(contents)
        else:
            src_projcrs = None
        print(src_projcrs)
        if src_projcrs is not None:
            record = geodesy.preflight_vertical_transform(
                src_projcrs, out_crs, aoi_bounds=aoi_lonlat
            )
            record["branch"] = "local point cloud (in-pipeline reprojection)"
            transform_checks.append(record)
        tile_jobs = dsm_functions.create_lpc_pipeline(
            local_laz_dir=input,
            input_crs=src_projcrs,
            target_wkt=dst_crs,
            output_prefix=output_prefix,
            extent_polygon=extent_polygon,
            dsm_gridding_choice=dsm_gridding_choice,
            buffer_value=10 * resolution,  # buffer is based on output resolution
            proj_pipeline=proj_pipeline,
            filter_high_noise=filter_high_noise,
            filter_low_noise=filter_low_noise,
            hag_nn=height_above_ground_threshold,
            raster_resolution=resolution,
            products=requested,
        )

    # Record geodesy provenance now (before compute) so it survives an
    # interrupted run; the coordinate epoch is filled in after stamping
    geodesy_record: dict = {
        "versions": geodesy.library_versions(),
        "vertical_transform_preflight": transform_checks,
        "coordinate_epoch": None,
    }
    _update_processing_metadata(
        outdir, "geodesy", geodesy_record, filename_prefix=filename_prefix
    )

    # BuildVRT opens every tile at once during mosaicking; the default soft
    # open-file limit fails for large AOIs (issue #43)
    dsm_functions.raise_file_limit()

    # TODO: refactor into function
    num_pipelines = len(tile_jobs)

    # one task per tile: each tile job reads its points once and emits every
    # requested product from that read (single-read consolidation, F3)
    if num_process == 1:
        print(f"Executing PDAL in serial for products={requested}")
        tile_results = [
            dsm_functions.execute_tile_job(job, resume) for job in tile_jobs
        ]
    else:
        n_jobs = num_process if num_pipelines > num_process else num_pipelines
        print(
            f"Executing PDAL in parallel with dask n_workers={n_jobs} for products={requested}"
        )
        # one cluster for the whole run: the scheduler interleaves tiles
        # instead of paying a cluster spinup + idle drain per product
        # (~20% of wall time measured at UW-campus scale)
        with Client(
            n_workers=n_jobs,
            processes=True,  # run PDAL pipelines in isolated processes
            threads_per_worker=1,
        ) as client:
            print(f"Dask dashboard available at: {client.dashboard_link}")
            futures = [
                client.submit(
                    dsm_functions.execute_tile_job,
                    job,
                    resume,
                    retries=3,  # resubmit on worker death (KilledWorker)
                    pure=False,
                )
                for job in tile_jobs
            ]
            # fire_and_forget for better memory management
            for future in futures:
                fire_and_forget(future)
            if not quiet:
                progress(futures)
            tile_results = client.gather(futures)

    # reassemble tile-ordered per-product lists for mosaicking; empty tiles
    # (survey has no points there) are a legitimate no-data outcome, tracked
    # separately from real failures
    results: dict[str, list] = {name: [] for name in requested}
    n_empty = 0
    # per-product no-points outcomes (e.g. no ground-classified points for
    # the DTM products in an unclassified SfM cloud): legitimate absences,
    # not tile failures — accounted separately below
    group_empty_counts: dict[str, int] = dict.fromkeys(requested, 0)
    for tile_result in tile_results:
        if tile_result is None:
            continue
        if tile_result.get("empty"):
            n_empty += 1
            continue
        for name in tile_result.get("group_empty", []):
            if name in group_empty_counts:
                group_empty_counts[name] += 1
        for name, outfn in tile_result["outputs"].items():
            if outfn is not None:
                results[name].append(outfn)

    final_dsm_fn_list = results.get("dsm", [])
    final_dtm_no_fill_fn_list = results.get("dtm_no_fill", [])
    final_dtm_fill_fn_list = results.get("dtm_fill", [])
    final_intensity_fn_list = results.get("intensity", [])

    print("****Processing complete for all tiles****")

    # Tile accounting: empty tiles (survey has no points there) are expected
    # and excluded, not failures; real failures are counted against the
    # data-bearing tiles and reported loudly (they leave holes in the mosaic)
    product_labels = {
        "dsm": "DSM",
        "dtm_no_fill": "DTM_no_fill",
        "dtm_fill": "DTM_fill",
        "intensity": "intensity",
    }
    data_total = num_pipelines - n_empty
    tile_counts = {
        product_labels[name]: (
            len(results[name]),
            data_total - group_empty_counts[name],
        )
        for name in requested
    }
    summary = ", ".join(
        f"{name}: {ok}/{total}" for name, (ok, total) in tile_counts.items()
    )
    if n_empty:
        print(
            f"{n_empty}/{num_pipelines} tiles had no points (survey does not "
            "cover them); excluded from the mosaics as expected."
        )
    for name, n in group_empty_counts.items():
        if n:
            print(
                f"{n}/{data_total} data tiles had no points for "
                f"{product_labels[name]} (filter outcome, e.g. no "
                "ground-classified points); absent from that mosaic, "
                "not a failure."
            )
    n_failed = sum(total - ok for ok, total in tile_counts.values())
    if n_failed:
        print(
            f"WARNING: {n_failed} tile pipelines failed or produced invalid "
            f"rasters (valid/data-tiles {summary}). Final mosaics will contain "
            "gaps; see ERROR messages above for the failing pipelines.",
            file=sys.stderr,
        )
    else:
        print(f"All data tiles produced valid rasters ({summary})")

    # No-data guard: a survey may not cover the AOI at all (0 readers) or
    # every intersecting tile may be empty. There is nothing to mosaic, warp
    # or stamp; finish cleanly with a clear status instead of crashing on an
    # empty tile list (final_*_fn_list[0]) or a cryptic empty-VRT error.
    if not any(results[name] for name in requested):
        print(
            f"No data produced for this AOI (readers: {num_pipelines}, "
            f"empty tiles: {n_empty}); the survey likely does not cover it. "
            "Skipping mosaic/reprojection; no products written."
            if not any(group_empty_counts.values())
            # tiles HAVE points — every requested product just filtered
            # to zero everywhere (e.g. --products dtm on an unclassified
            # cloud): say so instead of claiming the survey is absent.
            # Both notes keep the "no data" marker the batch driver
            # matches to flag product-less completions.
            else (
                f"No products written: all {len(requested)} requested "
                "product(s) had 0 points after filtering in every data "
                "tile (e.g. no ground-classified points). Skipping "
                "mosaic/reprojection."
            )
        )
        _update_processing_metadata(
            outdir,
            "run_status",
            {
                "state": "completed",
                "note": (
                    "no data (survey does not cover AOI)"
                    if not any(group_empty_counts.values())
                    else "no data (all points filtered for the requested products)"
                ),
                "timestamp": datetime.now().astimezone().isoformat(),
            },
            filename_prefix=filename_prefix,
        )
        if cleanup:
            _cleanup_intermediates(outdir)
        print("****Processing complete (no data)****")
        return

    # Per-product guard: a product with no tiles has nothing to mosaic.
    # Distinguish the legitimate case (every data tile was group-empty for
    # this product — e.g. no ground-classified points anywhere in an
    # unclassified SfM cloud: informational skip) from real failures
    # (drop loudly so surviving products still get their mosaics).
    all_missing = [name for name in requested if not results[name]]
    all_failed = []
    for name in all_missing:
        if data_total > 0 and group_empty_counts[name] >= data_total:
            print(
                f"{product_labels[name]}: no points in any data tile "
                "(filter outcome); product not written."
            )
        else:
            all_failed.append(name)
    if all_failed:
        print(
            "ERROR: no valid tiles for "
            f"{', '.join(product_labels[n] for n in all_failed)}; skipping "
            "those products (see ERROR messages above for the failing "
            "pipelines).",
            file=sys.stderr,
        )
    requested = [name for name in requested if results[name]]

    # Mosaicing
    # ===========
    dsm_mos_fn = f"{output_prefix}-DSM_mos-temp.tif"
    dtm_mos_no_fill_fn = f"{output_prefix}-DTM_no_fill_mos-temp.tif"
    dtm_mos_fill_fn = f"{output_prefix}-DTM_fill_window_size_4_mos-temp.tif"
    intensity_mos_fn = f"{output_prefix}-intensity_mos-temp.tif"

    if num_pipelines > 1:
        print(
            f"Multiple tiles created: {num_pipelines}. Mosaicing required to create final rasters"
        )
        print("*** Now creating raster composites ***")
        if input == "EPT_AWS":
            cog = False
            out_extent = None
        else:
            out_extent = final_out_extent
            cog = True

        print("Running sequentially")
        if "dsm" in requested:
            print(f"Creating DSM mosaic at {dsm_mos_fn}")
            dsm_functions.raster_mosaic(
                final_dsm_fn_list, dsm_mos_fn, cog=cog, out_extent=out_extent
            )

        if "dtm_no_fill" in requested:
            print(f"Creating DTM mosaic at {dtm_mos_no_fill_fn}")
            dsm_functions.raster_mosaic(
                final_dtm_no_fill_fn_list,
                dtm_mos_no_fill_fn,
                cog=cog,
                out_extent=out_extent,
            )

        if "dtm_fill" in requested:
            print(f"Creating DTM mosaic with window size 4 at {dtm_mos_fill_fn}")
            dsm_functions.raster_mosaic(
                final_dtm_fill_fn_list, dtm_mos_fill_fn, cog=cog, out_extent=out_extent
            )

        if "intensity" in requested:
            print(f"Creating intensity raster mosaic at {intensity_mos_fn}")
            dsm_functions.raster_mosaic(
                final_intensity_fn_list,
                intensity_mos_fn,
                cog=cog,
                out_extent=out_extent,
            )

    else:
        print("Only one tile created, no mosaicing required")
        if "dsm" in requested:
            dsm_functions.rename_rasters(final_dsm_fn_list[0], dsm_mos_fn)
        if "dtm_no_fill" in requested:
            dsm_functions.rename_rasters(
                final_dtm_no_fill_fn_list[0], dtm_mos_no_fill_fn
            )
        if "dtm_fill" in requested:
            dsm_functions.rename_rasters(final_dtm_fill_fn_list[0], dtm_mos_fill_fn)
        if "intensity" in requested:
            dsm_functions.rename_rasters(final_intensity_fn_list[0], intensity_mos_fn)

    # Reprojection
    # ============
    dsm_reproj = dsm_mos_fn.split("-temp.tif")[0] + ".tif"
    dtm_no_fill_reproj = dtm_mos_no_fill_fn.split("-temp.tif")[0] + ".tif"
    dtm_fill_reproj = dtm_mos_fill_fn.split("-temp.tif")[0] + ".tif"
    intensity_reproj = intensity_mos_fn.split("-temp.tif")[0] + ".tif"

    if input == "EPT_AWS" and out_crs != CRS.from_epsg(3857):
        print("*********Reprojecting rasters****")
        # This is hardcoded for dsm_mos_fn, but we could have dtm fn
        reproject_truth_val = False
        vertical_record: dict = {"source": "override", "ept_vertical": ept_vertical}
        if ept_vertical != "auto":
            # source vertical datum supplied by the user / survey metadata
            reproject_truth_val = ept_vertical == "geoid"
            print(f"EPT vertical interpretation overridden: {ept_vertical}")
        else:
            # The table describes the resource and the check describes this
            # AOI, so they must agree: a mixed build can differ by area
            table_record = table_vertical or {
                "source": "live_check",
                "reason": "no_resolved_ept",
            }
            mosaic_fn = next(
                (
                    fn
                    for product, fn in (
                        ("dsm", dsm_mos_fn),
                        ("dtm_fill", dtm_mos_fill_fn),
                        ("dtm_no_fill", dtm_mos_no_fill_fn),
                    )
                    if product in requested
                ),
                None,
            )
            if mosaic_fn is None:
                # intensity alone has no height for the branch to change
                vertical_record = {**table_record, "decided_by": "not_needed"}
            else:
                measured, inconclusive = None, ""
                try:
                    measured = dsm_functions.measure_3dep_vertical(mosaic_fn)
                except dsm_functions.VerticalCheckInconclusive as exc:
                    inconclusive = str(exc)
                vertical_record = provenance.resolve_ept_vertical(
                    table_record, measured, inconclusive
                )
                reproject_truth_val = vertical_record["geoid_referenced"]
            print(f"EPT vertical decided by: {vertical_record['decided_by']}")
        _update_processing_metadata(
            outdir,
            "ept_vertical_decision",
            vertical_record,
            filename_prefix=filename_prefix,
        )
        # enforce the preflight-selected pipeline: GDAL's own operation
        # selection is not guaranteed to match (it null-ties some pairs)
        height_ct = ept_checks["geoid" if reproject_truth_val else "ellipsoid"][
            "proj_pipeline"
        ]
        if reproject_truth_val:
            # EPT heights are NAVD88 orthometric: warp with the compound
            # source SRS (TRUE base datum declared — see
            # build_ept_3857_navd88_compound) so the geoid-to-ellipsoid
            # shift uses the survey-consistent geoid route
            src_srs = geodesy.write_crs_file(
                geodesy.build_ept_3857_navd88_compound(base_epsg=ept_base_epsg),
                outdir / f"EPT_3857_base{ept_base_epsg}_NAVD88_compound.wkt",
            )
        else:
            # EPT heights are already ellipsoidal: declare the survey's true
            # base datum (3D) so the ITRF Helmert applies to positions and
            # heights, instead of a null relabel that leaves outputs
            # ~1.3 m horizontal / ~0.9 m vertical off in CONUS
            src_srs = geodesy.write_crs_file(
                geodesy.build_ept_3857_nad83_2011(base_epsg=ept_base_epsg),
                outdir / f"EPT_3857_base{ept_base_epsg}_3D.wkt",
            )
        out_extent = final_out_extent
        print(src_srs)
        print("Running reprojection sequentially")
        # An explicit coord_epoch PINS the full operation with the epoch
        # baked into the -ct pipeline (projinfo --t_epoch). GDAL free
        # selection with -t_coord_epoch is deliberately NOT used: it proved
        # unstable across source datum declarations (LV 2026-07-10 — null
        # horizontal ties for WGS84-realization targets, and for ITRF
        # targets once the compound source declared its true NAD83 base).
        if coord_epoch is not None:
            need = ["+proj=helmert"]
            if reproject_truth_val:
                need.append("vgridshift")
            height_ct = geodesy.epoch_pinned_pipeline(
                src_srs,
                dst_crs,
                coord_epoch,
                aoi_bounds=aoi_lonlat,
                require_substrings=need,
            )
            print(f"epoch-pinned -ct pipeline: {height_ct}")
            transform_checks.append(
                {
                    "branch": f"epoch-pinned (coord_epoch={coord_epoch})",
                    "proj_pipeline": height_ct,
                }
            )
        if "dsm" in requested:
            print("Reprojecting DSM raster")
            dsm_functions.gdal_warp(
                dsm_mos_fn,
                dsm_reproj,
                src_srs,
                dst_crs,
                res=resolution,
                resampling_alogrithm="bilinear",
                out_extent=out_extent,
                coordinate_operation=height_ct,
            )
        if "dtm_no_fill" in requested:
            print("Reprojecting DTM raster")
            dsm_functions.gdal_warp(
                dtm_mos_no_fill_fn,
                dtm_no_fill_reproj,
                src_srs,
                dst_crs,
                res=resolution,
                resampling_alogrithm="bilinear",
                out_extent=out_extent,
                coordinate_operation=height_ct,
            )
        if "dtm_fill" in requested:
            dsm_functions.gdal_warp(
                dtm_mos_fill_fn,
                dtm_fill_reproj,
                src_srs,
                dst_crs,
                res=resolution,
                resampling_alogrithm="bilinear",
                out_extent=out_extent,
                coordinate_operation=height_ct,
            )
        if "intensity" in requested:
            print("Reprojecting intensity raster")
            # Intensity values are not heights: warp 2D -> 2D. A vertical
            # axis on EITHER side makes gdal.Warp treat the band values as
            # heights (compound source: ~-30 m geoid shift, values below
            # the undulation clamp to 0 = nodata; even a 2D source against
            # the 3D target gets promoted and picks up the ~-0.7 m Helmert
            # dz, truncating UInt16 DNs). Still declare the NAD83(2011)
            # datum so the horizontal Helmert matches the height products.
            intensity_src_srs = geodesy.write_crs_file(
                geodesy.build_ept_3857_nad83_2011(
                    three_d=False, base_epsg=ept_base_epsg
                ),
                outdir / f"EPT_3857_base{ept_base_epsg}_2D.wkt",
            )
            intensity_dst_srs = geodesy.write_crs_file(
                out_crs.to_2d(),
                outdir / (Path(str(dst_crs)).stem + "_2D.wkt"),
            )
            # GDAL will not route the horizontal-only NAD83-family->target
            # transform through the ITRF Helmert on its own (it silently
            # selects the null tie): enforce the pipeline pyproj selects
            intensity_check = geodesy.preflight_vertical_transform(
                geodesy.build_ept_3857_nad83_2011(
                    three_d=False, base_epsg=ept_base_epsg
                ),
                out_crs.to_2d(),
                aoi_bounds=aoi_lonlat,
            )
            intensity_check["branch"] = "intensity (2D horizontal-only)"
            transform_checks.append(intensity_check)
            dsm_functions.gdal_warp(
                intensity_mos_fn,
                intensity_reproj,
                intensity_src_srs,
                intensity_dst_srs,
                res=resolution,
                dtype="UInt16",
                resampling_alogrithm="bilinear",
                out_extent=out_extent,
                coordinate_operation=intensity_check["proj_pipeline"],
            )

    else:
        # local point clouds are reprojected in-pipeline; EPT runs with an
        # EPSG:3857 target need no warp (previously these were never renamed
        # and the run crashed at the overview stage)
        print("No reprojection required")
        if input == "EPT_AWS":
            # No warp runs, so no vertical interpretation is applied and the
            # AOI is not checked. Heights stay as the EPT holds them, and the
            # record says so with the table's verdict.
            _update_processing_metadata(
                outdir,
                "ept_vertical_decision",
                {
                    **(table_vertical or {"source": "override"}),
                    "ept_vertical": ept_vertical,
                    "decided_by": "not_applied",
                    "reason_not_applied": "EPSG:3857 output is not warped",
                },
                filename_prefix=filename_prefix,
            )
        # rename the temp files to the final output names
        if "dsm" in requested:
            dsm_functions.rename_rasters(dsm_mos_fn, dsm_reproj)
        if "dtm_no_fill" in requested:
            dsm_functions.rename_rasters(dtm_mos_no_fill_fn, dtm_no_fill_reproj)
        if "dtm_fill" in requested:
            dsm_functions.rename_rasters(dtm_mos_fill_fn, dtm_fill_reproj)
        if "intensity" in requested:
            dsm_functions.rename_rasters(intensity_mos_fn, intensity_reproj)

    product_reproj = {
        "dsm": dsm_reproj,
        "dtm_no_fill": dtm_no_fill_reproj,
        "dtm_fill": dtm_fill_reproj,
        "intensity": intensity_reproj,
    }
    final_products = [product_reproj[name] for name in requested]

    # 3DEP sources are NAD83(2011) epoch-reduced to 2010.0, so products in a
    # dynamic frame (default WGS84 G2139 target) are coordinates at epoch
    # 2010.0; unstamped they are ambiguous by ~1.65 cm/yr of plate motion.
    # Stamp before overview creation so the COG translate carries it over.
    # Static target CRSs are left unstamped (set_coordinate_epoch no-ops).
    # Pass the authoritative CRS: the GeoTIFF round-trip can drop the
    # DYNAMIC property (intensity is warped to the 2D demotion of the
    # target, whose file SRS reads back as static).
    intensity_warped_2d = input == "EPT_AWS" and out_crs != CRS.from_epsg(3857)
    epoch_to_stamp = (
        coord_epoch if coord_epoch is not None else geodesy.DEFAULT_COORDINATE_EPOCH
    )
    stamped = [
        fn
        for fn in final_products
        if geodesy.set_coordinate_epoch(
            fn,
            epoch_to_stamp,
            crs=out_crs.to_2d()
            if (fn == intensity_reproj and intensity_warped_2d)
            else out_crs,
        )
    ]
    geodesy_record["coordinate_epoch"] = epoch_to_stamp if stamped else None
    geodesy_record["epoch_stamped_products"] = [Path(fn).name for fn in stamped]
    _update_processing_metadata(
        outdir, "geodesy", geodesy_record, filename_prefix=filename_prefix
    )

    print("****Building Gaussian overviews for all rasters****")
    print("Running overview creation sequentially")
    for raster_fn in final_products:
        dsm_functions.gdal_add_overview(raster_fn)

    # per-project valid-data footprint for downstream coverage/seam QA;
    # DSM preferred (fullest return coverage), else the first product made
    footprint_source = next(
        product_reproj[name]
        for name in ["dsm", "dtm_fill", "dtm_no_fill", "intensity"]
        if name in requested
    )
    footprint_fn = f"{output_prefix}-footprint.gpkg"
    try:  # a footprint failure must never fail a finished run
        dsm_functions.raster_footprint(footprint_source, footprint_fn)
        _update_processing_metadata(
            outdir,
            "footprint",
            {
                "file": Path(footprint_fn).name,
                "source": Path(footprint_source).name,
            },
            filename_prefix=filename_prefix,
        )
        print(f"Valid-data footprint: {footprint_fn}")
    except Exception as e:
        print(f"WARNING: footprint generation failed: {e}", file=sys.stderr)

    _update_processing_metadata(
        outdir,
        "run_status",
        {
            "state": "completed",
            "timestamp": datetime.now().astimezone().isoformat(),
            "tiles_total": num_pipelines,
            "tiles_empty": n_empty,
            "tiles_data": data_total,
        },
        filename_prefix=filename_prefix,
    )

    if cleanup:
        print("Cleaning up intermediate outputs")
        _cleanup_intermediates(outdir)

    try:
        from lidar_tools.preview import product_preview

        preview_fn = product_preview(outdir)
        if preview_fn is not None:
            print(f"Preview figure: {preview_fn}")
    except Exception as e:  # a figure failure must never fail a finished run
        print(f"WARNING: preview figure generation failed: {e}", file=sys.stderr)

    print("****Processing complete****")


# the geodesic area helper lives in geodesy (catalog needs it too, and
# pdal_pipeline imports catalog); re-exported for existing callers
geographic_area = geodesy.geographic_area


def _check_polygon_area(gf: gpd.GeoDataFrame) -> None:
    """
    Issue a warning if area is bigger than threshold

    Parameters
    ----------
    gf
        A GeoDataFrame containing a polygon

    Returns
    -------
    None
        Just prints a warning if area is too large
    """
    warn_if_larger_than = 10000  # km^2

    # Fast track if projected and units are meters:
    if gf.crs.is_projected and gf.crs.axis_info[0].unit_name == "metre":
        area = gf.area * 1e-6
    else:
        area = geographic_area(gf.to_crs("EPSG:4326")) * 1e-6

    # sum over features: a multi-feature AOI must not raise here (a per-row
    # truth test did, as an opaque numpy error after catalog resolution)
    total = float(area.sum())
    if total >= warn_if_larger_than:
        msg = f"Very large AOI area ({total:.2f} km^2). Recommended using an area of less than {warn_if_larger_than} km^2"
        warnings.warn(msg)
    else:
        print(f"Starting Processing of {total:.2f} km^2 AOI")
