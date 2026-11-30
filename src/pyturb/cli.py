"""Command line interface for pyturb."""

import logging
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Literal, Optional

import numpy as np
import typer
import xarray as xr
import yaml
from typing_extensions import Annotated

from . import __version__
from .auxiliary import attach_auxiliary, infer_sample_rate, load_auxiliary
from .conductivity import fit_ct_response
from .fp07_calibration import (
    MAX_PLAUSIBLE_BETA1,
    MAX_PLAUSIBLE_T0_K,
    MIN_LAG_CORR,
    MIN_PLAUSIBLE_BETA1,
    MIN_PLAUSIBLE_T0_K,
    ProbeCalibrationFit,
    _channel_params,
    apply_probe_calibration,
    fit_is_plausible,
    fit_probe_calibration,
    fit_probe_calibration_multi,
    read_report,
    write_report,
)
from .io import load_profile_nc, resolve_input_files
from .merge import merge_netcdf
from .metadata import append_history, load_global_attrs
from .pfile import batch_convert_to_netcdf, extract_pfile_segment
from .processing import batch_compute_epsilon, bin_profiles
from .profile import ProfileConfig, prepare_profile, split_into_profiles
from .profile_index import batch_index_profiles
from .qc import load_overrides

app = typer.Typer()
calibrate_fp07_app = typer.Typer(
    help="In-situ recalibration of FP07 thermistor probes against a reference thermometer."
)
app.add_typer(calibrate_fp07_app, name="calibrate-fp07")

_log = logging.getLogger(__name__)

# Map string log levels to logging constants
LOG_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
}


def _setup_logging(level: str) -> None:
    """Configure logging for the CLI."""
    log_level = LOG_LEVELS.get(level.lower(), logging.INFO)
    logging.basicConfig(
        level=log_level,
        format="%(levelname)s: %(message)s",
        force=True,  # Override any existing configuration
    )


def version_callback(value: bool):
    if value:
        typer.echo(f"pyturb version {__version__}")
        raise typer.Exit()


def _parse_input_list(
    spec: Optional[str],
    flag_name: str,
    fields: dict[str, Callable[[str], object]],
) -> Optional[dict]:
    """Parse a comma-separated positional value list into a dict.

    ``fields`` maps each output key to a 1-arg type constructor (e.g. ``int``,
    ``float``) that converts the corresponding comma-separated token. The
    order of ``fields`` dictates the expected token order.

    Returns ``None`` when ``spec`` is omitted so callers can keep defaults.
    Raises ``typer.BadParameter`` for wrong arity or unparseable values.
    """
    if not spec:
        return None
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != len(fields):
        raise typer.BadParameter(
            f"--{flag_name} needs {len(fields)} comma-separated values "
            f"({','.join(fields)}); got {len(parts)}"
        )
    try:
        return {key: cast(val) for (key, cast), val in zip(fields.items(), parts)}
    except ValueError as e:
        raise typer.BadParameter(f"Could not parse --{flag_name} values: {e}")


_DESPIKE_FIELDS: dict[str, Callable[[str], object]] = {
    "passes": int,
    "thresh": float,
    "smooth": float,
    "replace_sec": float,
}

_PEAKS_FIELDS: dict[str, Callable[[str], object]] = {
    "height": float,
    "distance": int,
    "width": int,
    "prominence": float,
}

_QC_THRESH_FIELDS: dict[str, Callable[[str], object]] = {
    "questionable": float,
    "bad": float,
}


def cli():
    app()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version", "-v", callback=version_callback, help="Show version and exit."
        ),
    ] = False,
    log_level: Annotated[
        str,
        typer.Option(
            "--log-level",
            "-l",
            help="Logging level (debug, info, warning, error)",
            show_default=True,
        ),
    ] = "info",
):
    """pyturb: Tools for processing ocean microstructure data."""
    _setup_logging(log_level)


@app.command()
def p2nc(
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Output directory for NetCDF files",
            show_default="current directory",
        ),
    ] = None,
    compress: Annotated[
        bool, typer.Option(help="Compress NetCDF output", show_default=True)
    ] = False,
    compression_level: Annotated[
        int, typer.Option(help="Compression level (1-9)", show_default=True)
    ] = 4,
    n_workers: Annotated[
        int | None,
        typer.Option(
            "--n-workers",
            "-n",
            help="Number of parallel workers",
            show_default="all CPUs",
        ),
    ] = None,
    min_file_size: Annotated[
        int, typer.Option(help="Minimum file size in bytes", show_default=True)
    ] = 100_000,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite/--no-overwrite",
            "-w/-W",
            help="Overwrite existing files",
            show_default=True,
        ),
    ] = False,
    despike: Annotated[
        Optional[str],
        typer.Option(
            "--despike",
            help=(
                "Despike shear (sh1, sh2) and gradT (gradT1, gradT2) signals. "
                "Adds <probe>_clean and <probe>_despike_mask variables to the NetCDF. "
                "Specify using 4 comma-separated values: "
                "passes,thresh,smooth,replace_sec. "
                "passes = max iterations (1=fast, 10=thorough). "
                "thresh = spike-detection ratio of HP to LP envelope. "
                "smooth = envelope low-pass cutoff (Hz). "
                "replace_sec = replacement window around each spike (s). "
                "Defaults: 6,8.0,0.5,0.04. Example: --despike 10,7,0.5,0.05"
            ),
        ),
    ] = None,
    input_files: Annotated[
        list[Path] | None,
        typer.Argument(help="Input P-files (supports shell globs)"),
    ] = None,
):
    """Convert P-files to NetCDF format.

    Examples:
        pyturb p2nc ./data/*.p -o ./output
        pyturb p2nc file1.p file2.p file3.p
        pyturb p2nc ./data/*.p -o ./out --despike 6,8,0.5,0.04
    """
    if not input_files:
        typer.echo("Error: No input files specified.", err=True)
        raise typer.Exit(1)

    despike_opts = _parse_input_list(despike, "despike", _DESPIKE_FIELDS)

    batch_convert_to_netcdf(
        files=input_files,
        output_dir=output_dir,
        compress=compress,
        compression_level=compression_level,
        n_workers=n_workers,
        min_file_size=min_file_size,
        overwrite=overwrite,
        despike_kwargs=despike_opts,
    )


@app.command()
def cutp(
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Output p-file path",
        ),
    ],
    start: Annotated[
        int,
        typer.Option(
            "--start",
            "-s",
            help="First data record to copy (0-based, after config record)",
            show_default=True,
        ),
    ] = 0,
    n_records: Annotated[
        int,
        typer.Option(
            "--n-records",
            "-n",
            help="Number of data records to copy (~1 per second)",
            show_default=True,
        ),
    ] = 60,
    input_file: Annotated[
        Path,
        typer.Argument(help="Input p-file"),
    ] = None,
):
    """Extract a segment from a p-file.

    Copies the header/config record verbatim, then copies N contiguous data
    records.  The output is a valid p-file that can be processed normally.

    Each record is approximately 1 second of data (~60 records ≈ 1 minute).

    Examples:
        pyturb cutp deployment.p -o segment.p --start 300 --n-records 60
        pyturb cutp deployment.p -o segment.p -s 300 -n 120
    """
    if input_file is None:
        typer.echo("Error: No input file specified.", err=True)
        raise typer.Exit(1)

    try:
        result = extract_pfile_segment(
            input_file=input_file,
            output_file=output,
            start_record=start,
            n_records=n_records,
        )
        typer.echo(f"Wrote {n_records} records to {result}")
    except (FileNotFoundError, ValueError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)


@app.command()
def eps(
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Output directory for epsilon NetCDF files",
            show_default="current directory",
        ),
    ] = None,
    diss_len: Annotated[
        float,
        typer.Option(
            "--diss-len",
            "-d",
            help="Dissipation window length in seconds",
            show_default=True,
        ),
    ] = 4.0,
    fft_len: Annotated[
        float,
        typer.Option(
            "--fft-len", "-f", help="FFT window length in seconds", show_default=True
        ),
    ] = 1.0,
    min_speed: Annotated[
        float,
        typer.Option(
            "--min-speed",
            "-s",
            help="Speed below which a window's epsilon is QC-flagged questionable (m/s)",
            show_default=True,
        ),
    ] = 0.2,
    eps_floor: Annotated[
        Optional[float],
        typer.Option(
            "--eps-floor",
            help=(
                "Epsilon below which a window is QC-flagged bad (W/kg). "
                "Defaults to 1e-10 for VMP-style vehicles, 1e-12 otherwise."
            ),
        ),
    ] = None,
    qc_override: Annotated[
        Optional[Path],
        typer.Option(
            "--qc-override",
            help=(
                "YAML file of manual QC rules raising flags for known bad "
                "sensors (instrument_sn, probes, start/end, flag, reason)."
            ),
            exists=True,
            dir_okay=False,
        ),
    ] = None,
    pressure_smoothing_period: Annotated[
        float,
        typer.Option(
            "--pressure-smoothing",
            help="Low-pass filter cutoff period for pressure (s)",
            show_default=True,
        ),
    ] = 0.5,
    temperature: Annotated[
        str,
        typer.Option(
            "--temperature",
            "-t",
            help="Temperature variable name for viscosity",
            show_default=True,
        ),
    ] = "JAC_T",
    speed: Annotated[
        str,
        typer.Option(
            "--speed",
            help=(
                "Onboard speed variable name to look for in the converted "
                "file. If not found, speed is estimated from the pressure "
                "derivative without pitch correction (see "
                "--pitch-correction/--aoa). Must not be combined with "
                "--aux-speed, which takes priority when given."
            ),
            show_default=True,
        ),
    ] = "W",
    speed_factor: Annotated[
        float,
        typer.Option(
            "--speed-factor",
            help=(
                "Multiply the speed (onboard, auxiliary, or pressure-derived) "
                "by this factor, e.g. 0.9 if the EM speed sensor reads high. "
                "Affects the output speed and the spectral conversion."
            ),
            show_default=True,
        ),
    ] = 1.0,
    angle_of_attack: Annotated[
        float,
        typer.Option(
            "--aoa",
            help="Angle of attack in degrees (used when estimating speed from pressure)",
            show_default=True,
        ),
    ] = 3.0,
    use_pitch_correction: Annotated[
        bool,
        typer.Option(
            "--pitch-correction/--no-pitch-correction",
            help="Apply pitch correction when estimating speed from pressure",
            show_default=True,
        ),
    ] = False,
    auxiliary_file: Annotated[
        Path | None,
        typer.Option(
            "--aux",
            "-a",
            help="Auxiliary NetCDF file with lat, lon, T, S, density, speed time series",
        ),
    ] = None,
    aux_lat: Annotated[
        str,
        typer.Option(
            "--aux-lat",
            help="Latitude variable name in auxiliary file",
            show_default=True,
        ),
    ] = "lat",
    aux_lon: Annotated[
        str,
        typer.Option(
            "--aux-lon",
            help="Longitude variable name in auxiliary file",
            show_default=True,
        ),
    ] = "lon",
    aux_temp: Annotated[
        str | None,
        typer.Option(
            "--aux-temp",
            help="Auxiliary temperature variable name (optional). If omitted, auxiliary temperature will NOT be applied.",
            show_default=True,
        ),
    ] = None,
    aux_sal: Annotated[
        str | None,
        typer.Option(
            "--aux-sal",
            help="Auxiliary salinity variable name (optional). If omitted, auxiliary salinity will NOT be applied.",
            show_default=True,
        ),
    ] = None,
    aux_dens: Annotated[
        str | None,
        typer.Option(
            "--aux-dens",
            help="Auxiliary density variable name (optional). If omitted, auxiliary density will NOT be applied.",
            show_default=True,
        ),
    ] = None,
    aux_speed: Annotated[
        str | None,
        typer.Option(
            "--aux-speed",
            help=(
                "Auxiliary speed variable name (optional), e.g. a calibrated "
                "glider flight-model speed for a platform with no onboard "
                "speed sensor. If given, takes priority over --speed; error "
                "if both an auxiliary and an onboard speed variable are "
                "present. If omitted, auxiliary speed will NOT be applied."
            ),
            show_default=True,
        ),
    ] = None,
    profile_direction: Annotated[
        Literal["down", "up", "both"],
        typer.Option(
            "--direction",
            help="Profile direction to process: down, up, or both",
            show_default=True,
        ),
    ] = "down",
    min_profile_pressure: Annotated[
        float,
        typer.Option(
            "--min-profile-pressure",
            help="Minimum pressure (dbar) for profile detection",
            show_default=True,
        ),
    ] = 0.0,
    trim_bottom_impact: Annotated[
        bool,
        typer.Option(
            "--trim-bottom-impact/--no-trim-bottom-impact",
            help="End down profiles at the last good sample before a bottom "
            "impact, detected from the accelerometers",
            show_default=True,
        ),
    ] = False,
    impact_thresh: Annotated[
        float,
        typer.Option(
            "--impact-thresh",
            help="Bottom impact threshold: accelerometer moving std relative "
            "to its background over the profile",
            show_default=True,
        ),
    ] = 10.0,
    peaks: Annotated[
        Optional[str],
        typer.Option(
            "--peaks",
            help=(
                "Peak-detection parameters as 4 comma-separated values: "
                "height,distance,width,prominence. "
                "height = min peak height (dbar). "
                "distance = min samples between peaks. "
                "width = min peak width (samples). "
                "prominence = min peak prominence (dbar). "
                "Defaults: 25,200,200,25. Example: --peaks 50,300,300,25"
            ),
        ),
    ] = None,
    despike: Annotated[
        Optional[str],
        typer.Option(
            "--despike",
            help=(
                "Despike parameters as 4 comma-separated values: "
                "passes,thresh,smooth,replace_sec. "
                "passes = max iterations (1=fast, 10=thorough). "
                "thresh = spike-detection ratio of HP to LP envelope. "
                "smooth = envelope low-pass cutoff (Hz). "
                "replace_sec = replacement window around each spike (s). "
                "Defaults: 6,8.0,0.5,0.04."
                ""
                "Note that despike may be applied at the p2nc conversion, in which case the "
                "eps command will not despike unless the parameters are have changed."
            ),
        ),
    ] = None,
    jac_despike: Annotated[
        Optional[str],
        typer.Option(
            "--jac-despike",
            help=(
                "JAC_C conductivity despike parameters, in the same format as "
                "--despike: passes,thresh,smooth,replace_sec. "
                "Defaults: 6,10.0,0.05,0.04."
            ),
        ),
    ] = None,
    accel_clean: Annotated[
        bool,
        typer.Option(
            "--accel-clean/--no-accel-clean",
            help="Remove accelerometer-coherent noise from shear spectra (Goodman)",
            show_default=True,
        ),
    ] = False,
    emc_clean: Annotated[
        bool,
        typer.Option(
            "--emc-clean/--no-emc-clean",
            help=(
                "Remove EM current meter noise from shear and temperature "
                "gradient spectra (Goodman)"
            ),
            show_default=True,
        ),
    ] = True,
    thermo: Annotated[
        bool,
        typer.Option(
            "--thermo/--no-thermo",
            help=(
                "Compute Conservative Temperature, Absolute Salinity, and "
                "potential density (0 dbar) when temperature and salinity are "
                "available. Uses lat/lon from --aux if provided, otherwise a "
                "default position (45N, 0E)."
            ),
            show_default=True,
        ),
    ] = False,
    chi: Annotated[
        bool,
        typer.Option(
            "--chi/--no-chi",
            help=(
                "Compute the temperature variance dissipation rate (chi) from "
                "the microstructure temperature gradient probes, using the "
                "combined shear-probe epsilon."
            ),
            show_default=True,
        ),
    ] = True,
    match_conductivity: Annotated[
        bool,
        typer.Option(
            "--match-conductivity/--no-match-conductivity",
            help="Lag and low-pass match JAC_C to JAC_T before window-averaging",
            show_default=True,
        ),
    ] = True,
    ctd_bin_sec: Annotated[
        float,
        typer.Option(
            "--ctd-bin-sec",
            help=(
                "Bin width in seconds for high-resolution CTD output "
                "(pressure, temperature, salinity, conductivity, density) "
                "on a separate ctd_time axis. Set to 0 to disable."
            ),
            show_default=True,
        ),
    ] = 0.25,
    vmp_style_gps: Annotated[
        Optional[bool],
        typer.Option(
            "--vmp-style-gps/--no-vmp-style-gps",
            help=(
                "Use one lat/lon per profile (a single ship/surface GPS fix "
                "per cast) instead of interpolating a continuously-tracked "
                "position (e.g. a glider's own navigation) onto every "
                "window/bin. Default: auto-detect from the p-file's vehicle "
                "field (vmp/rvmp/xmp are VMP-style)."
            ),
        ),
    ] = None,
    n_workers: Annotated[
        int | None,
        typer.Option(
            "--n-workers",
            "-n",
            help="Number of parallel workers",
            show_default="all CPUs",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite/--no-overwrite",
            "-w/-W",
            help="Overwrite existing files",
            show_default=True,
        ),
    ] = False,
    skip_existing: Annotated[
        bool,
        typer.Option(
            "--skip-existing/--no-skip-existing",
            help=(
                "Skip a file entirely if any output already exists for its "
                "stem, without detecting profiles first. Faster than the "
                "default per-profile check. Ignored with --overwrite."
            ),
            show_default=True,
        ),
    ] = False,
    attrs_file: Annotated[
        Optional[Path],
        typer.Option(
            "--attrs",
            help=(
                "YAML file of extra global attributes (e.g. title, summary, "
                "institution, creator_name, license) for the output; bin carries them into the binned file."
            ),
            exists=True,
            dir_okay=False,
        ),
    ] = None,
    input_files: Annotated[
        list[Path] | None,
        typer.Argument(help="Input NetCDF files (supports shell globs)"),
    ] = None,
):
    """Compute the dissipation rate of turbulent kinetic energy.

    Detects multiple profiles within each input file.
    Output files are named {input_stem}_p{NNN}.nc for each profile.

    Examples:
        pyturb eps ./converted/*.nc -o ./eps_output/
        pyturb eps ./converted/*.nc --direction both
        pyturb eps ./converted/*.nc --direction up --peaks-height 50
    """
    if not input_files:
        typer.echo("Error: No input files specified.", err=True)
        raise typer.Exit(1)

    despike_opts = _parse_input_list(despike, "despike", _DESPIKE_FIELDS)
    cfg_kwargs: dict = dict(
        diss_len_sec=diss_len,
        fft_len_sec=fft_len,
        min_speed=min_speed,
        eps_floor=eps_floor,
        qc_overrides=load_overrides(qc_override) if qc_override else [],
        pressure_smoothing_period=pressure_smoothing_period,
        temperature=temperature,
        speed=speed,
        speed_factor=speed_factor,
        angle_of_attack=angle_of_attack,
        use_pitch_correction=use_pitch_correction,
        profile_direction=profile_direction,
        min_profile_pressure=min_profile_pressure,
        trim_bottom_impact=trim_bottom_impact,
        impact_thresh=impact_thresh,
        aux_latitude=aux_lat,
        aux_longitude=aux_lon,
        aux_temperature=aux_temp,
        aux_salinity=aux_sal,
        aux_density=aux_dens,
        aux_speed=aux_speed,
        accel_clean=accel_clean,
        emc_clean=emc_clean,
        compute_thermo=thermo,
        compute_chi=chi,
        match_conductivity=match_conductivity,
        ctd_bin_sec=ctd_bin_sec,
        vmp_style_gps=vmp_style_gps,
    )
    # Only override the despike defaults — and force re-despike — when the
    # user explicitly passed --despike. Otherwise embedded <probe>_clean
    # vars from p2nc flow through untouched.
    if despike_opts is not None:
        cfg_kwargs["despike_max_passes"] = despike_opts["passes"]
        cfg_kwargs["despike_thresh"] = despike_opts["thresh"]
        cfg_kwargs["despike_smooth"] = despike_opts["smooth"]
        cfg_kwargs["despike_replace_sec"] = despike_opts["replace_sec"]
        cfg_kwargs["force_despike"] = True
    jac_despike_opts = _parse_input_list(jac_despike, "jac-despike", _DESPIKE_FIELDS)
    if jac_despike_opts is not None:
        cfg_kwargs["jac_despike_max_passes"] = jac_despike_opts["passes"]
        cfg_kwargs["jac_despike_thresh"] = jac_despike_opts["thresh"]
        cfg_kwargs["jac_despike_smooth"] = jac_despike_opts["smooth"]
        cfg_kwargs["jac_despike_replace_sec"] = jac_despike_opts["replace_sec"]
    peaks_kwargs = _parse_input_list(peaks, "peaks", _PEAKS_FIELDS)
    if peaks_kwargs is not None:
        cfg_kwargs["peaks_kwargs"] = peaks_kwargs
    config = ProfileConfig(**cfg_kwargs)

    batch_compute_epsilon(
        files=input_files,
        config=config,
        output_dir=output_dir,
        auxiliary_file=auxiliary_file,
        n_workers=n_workers,
        overwrite=overwrite,
        skip_existing=skip_existing,
        global_attrs=load_global_attrs(attrs_file) if attrs_file else None,
    )


@app.command()
def profiles(
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Output directory for profile index (and hires) files",
            show_default="current directory",
        ),
    ] = None,
    direction: Annotated[
        Literal["down", "up", "both"],
        typer.Option(
            "--direction",
            help="Profile direction to detect: down, up, or both",
            show_default=True,
        ),
    ] = "down",
    min_profile_pressure: Annotated[
        float,
        typer.Option(
            "--min-profile-pressure",
            help="Minimum pressure (dbar) for profile detection",
            show_default=True,
        ),
    ] = 0.0,
    trim_bottom_impact: Annotated[
        bool,
        typer.Option(
            "--trim-bottom-impact/--no-trim-bottom-impact",
            help="End down profiles at the last good sample before a bottom "
            "impact, detected from the accelerometers",
            show_default=True,
        ),
    ] = False,
    impact_thresh: Annotated[
        float,
        typer.Option(
            "--impact-thresh",
            help="Bottom impact threshold: accelerometer moving std relative "
            "to its background over the profile",
            show_default=True,
        ),
    ] = 10.0,
    peaks: Annotated[
        Optional[str],
        typer.Option(
            "--peaks",
            help=(
                "Peak-detection parameters as 4 comma-separated values: "
                "height,distance,width,prominence. "
                "height = min peak height (dbar). "
                "distance = min samples between peaks. "
                "width = min peak width (samples). "
                "prominence = min peak prominence (dbar). "
                "Defaults: 25,200,200,25. Example: --peaks 50,300,300,25"
            ),
        ),
    ] = None,
    pressure_smoothing_period: Annotated[
        float,
        typer.Option(
            "--pressure-smoothing",
            help="Low-pass filter cutoff period for pressure (s)",
            show_default=True,
        ),
    ] = 0.5,
    speed: Annotated[
        str,
        typer.Option(
            "--speed",
            help=(
                "Onboard speed variable name to look for in the converted "
                "file. If not found, speed is estimated from the pressure "
                "derivative without pitch correction (see "
                "--pitch-correction/--aoa)."
            ),
            show_default=True,
        ),
    ] = "W",
    angle_of_attack: Annotated[
        float,
        typer.Option(
            "--aoa",
            help="Angle of attack in degrees (used when estimating speed from pressure)",
            show_default=True,
        ),
    ] = 3.0,
    use_pitch_correction: Annotated[
        bool,
        typer.Option(
            "--pitch-correction/--no-pitch-correction",
            help="Apply pitch correction when estimating speed from pressure",
            show_default=True,
        ),
    ] = False,
    materialize: Annotated[
        bool,
        typer.Option(
            "--materialize/--no-materialize",
            help=(
                "Also write each detected profile's full-resolution data "
                "(all fast and slow channel variables) to its own file, "
                "{stem}_p{NNNN}_hires.nc, in the same pass."
            ),
            show_default=True,
        ),
    ] = False,
    compress: Annotated[
        bool,
        typer.Option(
            help="Compress materialized profile NetCDF output (--materialize only)",
            show_default=True,
        ),
    ] = False,
    compression_level: Annotated[
        int,
        typer.Option(
            help="Compression level (1-9) for materialized output", show_default=True
        ),
    ] = 4,
    n_workers: Annotated[
        int | None,
        typer.Option(
            "--n-workers",
            "-n",
            help="Number of parallel workers",
            show_default="all CPUs",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite/--no-overwrite",
            "-w/-W",
            help="Overwrite existing files",
            show_default=True,
        ),
    ] = False,
    input_files: Annotated[
        list[Path] | None,
        typer.Argument(help="Input NetCDF files (supports shell globs)"),
    ] = None,
):
    """Detect profiles in converted NetCDF files and write a boundary index.

    Output files are named {stem}_profiles.nc and record
    each profile's start/end indices, times, and direction, plus the
    detection config used.

    Use --materialize to also write each detected profile's full-resolution
    data to its own file ({stem}_p{NNNN}_hires.nc), or extract a single
    profile later, on demand, from a saved index with
    pyturb.profile_index.extract_profile().

    Examples:
        pyturb profiles ./converted/*.nc -o ./profiles/
        pyturb profiles ./converted/*.nc --direction both --materialize
    """
    if not input_files:
        typer.echo("Error: No input files specified.", err=True)
        raise typer.Exit(1)

    peaks_kwargs = _parse_input_list(peaks, "peaks", _PEAKS_FIELDS)
    cfg_kwargs: dict = dict(
        pressure_smoothing_period=pressure_smoothing_period,
        speed=speed,
        angle_of_attack=angle_of_attack,
        use_pitch_correction=use_pitch_correction,
        profile_direction=direction,
        min_profile_pressure=min_profile_pressure,
        trim_bottom_impact=trim_bottom_impact,
        impact_thresh=impact_thresh,
    )
    if peaks_kwargs is not None:
        cfg_kwargs["peaks_kwargs"] = peaks_kwargs
    config = ProfileConfig(**cfg_kwargs)

    results = batch_index_profiles(
        files=input_files,
        config=config,
        output_dir=output_dir,
        n_workers=n_workers,
        overwrite=overwrite,
        materialize=materialize,
        compress=compress,
        compression_level=compression_level,
    )

    if not results:
        typer.echo("Error: No data was indexed.", err=True)
        raise typer.Exit(1)


@app.command()
def bin(
    output_file: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Output NetCDF file for binned data",
            show_default=True,
        ),
    ] = Path("binned_profiles.nc"),
    depth_min: Annotated[
        float,
        typer.Option(
            "--dmin",
            help="Minimum depth for binning (m)",
            show_default=True,
        ),
    ] = 0.0,
    depth_max: Annotated[
        float,
        typer.Option(
            "--dmax",
            help="Maximum depth for binning (m)",
            show_default=True,
        ),
    ] = 1000.0,
    bin_width: Annotated[
        float,
        typer.Option(
            "--bin-width",
            "-b",
            help="Depth bin width (m)",
            show_default=True,
        ),
    ] = 2.0,
    ctd_bin_width: Annotated[
        Optional[float],
        typer.Option(
            "--ctd-bin-width",
            help=(
                "Also bin higher-resolution CTD variables onto a finer grid of this width (m)."
                "Variables appear on a separate ctd_depth coordinate."
            ),
        ),
    ] = None,
    default_latitude: Annotated[
        float,
        typer.Option(
            "--lat",
            help="Default latitude for pressure-to-depth conversion if not in data",
            show_default=True,
        ),
    ] = 45.0,
    variables: Annotated[
        str | None,
        typer.Option(
            "--vars",
            "-v",
            help=(
                "Comma-separated list of variables to bin (default: "
                "eps_1,eps_2,chi_1,chi_2,W,temperature,conductivity,T1,T2,"
                "turbidity,chlorophyll,"
                "salinity,density,z,absolute_salinity,conservative_temperature,"
                "potential_density,N2,nu,kappa_T,lat,lon,bottom_impact)"
            ),
        ),
    ] = None,
    n_workers: Annotated[
        int | None,
        typer.Option(
            "--n-workers",
            "-n",
            help="Number of parallel workers",
            show_default="all CPUs",
        ),
    ] = None,
    qc_thresh: Annotated[
        Optional[str],
        typer.Option(
            "--qc-thresh",
            help=(
                "Epsilon rejection thresholds (W/kg) as two comma-separated "
                "values: questionable,bad. A qc=3 (questionable) window is "
                "dropped before binning when its eps exceeds the first value; "
                "a qc=4 (bad) window is dropped when its eps exceeds the "
                "second. Low-epsilon flagged values are usually noise-floor "
                "artifacts and are kept by default. Defaults: 1e-7,1e-9. "
                "Pass 'inf,inf' to disable masking. Example: "
                "--qc-thresh 5e-8,5e-10"
            ),
        ),
    ] = None,
    attrs_file: Annotated[
        Optional[Path],
        typer.Option(
            "--attrs",
            help=(
                "YAML file of extra global attributes (e.g. title, summary, "
                "institution, creator_name, license) for the output, overriding any inherited from the eps files."
            ),
            exists=True,
            dir_okay=False,
        ),
    ] = None,
    input_files: Annotated[
        list[Path] | None,
        typer.Argument(help="Input epsilon NetCDF files (supports shell globs)"),
    ] = None,
):
    """Bin epsilon profiles by depth and concatenate into a single file.

    Depth is calculated from pressure using gsw.

    Examples:
        pyturb bin ./eps_output/*.nc -o binned.nc
        pyturb bin ./eps_output/*.nc -b 5.0 --dmax 500
        pyturb bin ./eps_output/*.nc --qc-thresh 5e-10
    """
    if not input_files:
        typer.echo("Error: No input files specified.", err=True)
        raise typer.Exit(1)

    # Parse variables if provided
    var_list = None
    if variables is not None:
        var_list = [v.strip() for v in variables.split(",")]

    qc_opts = _parse_input_list(qc_thresh, "qc-thresh", _QC_THRESH_FIELDS) or {}

    try:
        result = bin_profiles(
            files=input_files,
            output_file=output_file,
            depth_min=depth_min,
            depth_max=depth_max,
            bin_width=bin_width,
            variables=var_list,
            default_latitude=default_latitude,
            n_workers=n_workers,
            questionable_thresh=qc_opts.get("questionable", 1e-7),
            bad_thresh=qc_opts.get("bad", 1e-9),
            ctd_bin_width=ctd_bin_width,
            global_attrs=load_global_attrs(attrs_file) if attrs_file else None,
        )
    except ValueError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)

    if result is None:
        typer.echo("Error: No data was binned.", err=True)
        raise typer.Exit(1)


@app.command()
def merge(
    output_file: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Output filename for merged NetCDF file",
        ),
    ],
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite/--no-overwrite",
            "-w/-W",
            help="Overwrite output file if it exists",
            show_default=True,
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Show files that would be merged without merging",
            show_default=True,
        ),
    ] = False,
    input_files: Annotated[
        list[Path],
        typer.Argument(help="Input NetCDF files to merge (supports shell globs)"),
    ] = None,
):
    """Merge multiple p2nc NetCDF files into a single file.

    Concatenates files along t_fast and t_slow dimensions, converting
    timestamps to POSIX time (seconds since 1970-01-01).

    Examples:
        pyturb merge ./converted/*.nc -o combined.nc
        pyturb merge file1.nc file2.nc file3.nc -o merged.nc
        pyturb merge ./converted/*.nc -o combined.nc --dry-run
    """
    if not input_files:
        typer.echo("Error: No input files specified.", err=True)
        raise typer.Exit(1)

    # Sort files by name
    file_list = sorted(input_files)

    if dry_run:
        typer.echo(f"Would merge {len(file_list)} files into '{output_file}':")
        for f in file_list:
            if f.exists():
                size = f.stat().st_size / (1024 * 1024)
                typer.echo(f"  {f} ({size:.2f} MB)")
            else:
                typer.echo(f"  {f} (not found)")
        raise typer.Exit(0)

    try:
        merge_netcdf(
            files=file_list,
            output_file=output_file,
            overwrite=overwrite,
        )
    except FileExistsError as e:
        typer.echo(f"Error: {e}", err=True)
        typer.echo("Use -w/--overwrite to replace existing file.", err=True)
        raise typer.Exit(1)
    except Exception as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)

    typer.echo(f"Successfully merged {len(file_list)} files into '{output_file}'")


@app.command("calibrate-jac-c")
def calibrate_jac_c(
    instrument_sn: Annotated[
        str,
        typer.Argument(
            help="Instrument serial number to correct (matches each file's "
            "'instrument_sn' attribute exactly). Files from other "
            "instruments are left untouched."
        ),
    ],
    input_files: Annotated[
        list[Path], typer.Argument(help="Converted (p2nc) NetCDF files to correct")
    ],
    offset: Annotated[
        float,
        typer.Option(
            "--offset",
            help="Constant conductivity offset to add to JAC_C, in mS/cm "
            "(JAC_C's own units -- e.g. --offset -0.05 to subtract 0.05 "
            "mS/cm). An option rather than a positional argument so "
            "negative values aren't mistaken for a flag.",
        ),
    ],
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Write corrected files here instead of overwriting in place",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite/--no-overwrite",
            "-w/-W",
            help="Required to overwrite files in place (ignored with --output)",
            show_default=True,
        ),
    ] = False,
):
    """Apply a constant offset to the JAC_C conductivity channel.

    A fixed additive offset is mathematically equivalent to shifting the
    conductivity conversion's constant coefficient, but JAC_C's raw counts
    aren't retained in converted files (unlike T1/T2), so this adds the
    offset directly to the converted JAC_C values instead.

    Run this on p2nc-converted files, before `eps` -- salinity and density
    are derived from JAC_C during `eps`, so correcting it beforehand carries
    the offset through the rest of the pipeline. Only files whose
    `instrument_sn` attribute matches exactly are modified; all others are
    left untouched (or copied through unmodified into --output).

    Examples:
        pyturb calibrate-jac-c 194 converted/*.nc --offset -0.05 --overwrite
        pyturb calibrate-jac-c 194 converted/*.nc --offset -0.05 -o converted_calibrated/
    """
    files = resolve_input_files(input_files, "*.nc")
    if not files:
        typer.echo("Error: No input files specified.", err=True)
        raise typer.Exit(1)
    _require_output_target(output_dir, overwrite)

    ok = True
    n_applied = 0
    for f in files:
        try:
            ds = load_profile_nc(f)
            file_sn = str(ds.attrs.get("instrument_sn", "unknown"))
            if file_sn != instrument_sn:
                typer.echo(
                    f"{f.name}: instrument_sn '{file_sn}' != '{instrument_sn}', skipped"
                )
                continue
            if "JAC_C" not in ds:
                typer.echo(f"{f.name}: no JAC_C variable, skipped")
                continue

            prior_offset = ds["JAC_C"].attrs.get("JAC_C_offset_applied")
            if prior_offset is not None:
                typer.echo(
                    f"{f.name}: WARNING -- JAC_C already has a "
                    f"{float(prior_offset):+g} mS/cm offset applied; "
                    f"applying another {offset:+g} mS/cm on top",
                    err=True,
                )

            attrs = dict(ds["JAC_C"].attrs)
            ds = ds.copy()
            corrected = ds["JAC_C"].values + offset
            ds["JAC_C"] = (ds["JAC_C"].dims, corrected.astype(ds["JAC_C"].values.dtype))
            ds["JAC_C"].attrs = attrs
            ds["JAC_C"].attrs["JAC_C_offset_applied"] = np.float32(offset)
            ds.attrs["history"] = append_history(
                ds.attrs, "calibrate-jac-c", f"JAC_C offset {offset:+g} mS/cm"
            )

            out_path = (output_dir / f.name) if output_dir is not None else f
            ds.to_netcdf(out_path)
            typer.echo(f"{f.name}: applied {offset:+g} mS/cm offset -> {out_path}")
            n_applied += 1
        except Exception as e:
            ok = False
            typer.echo(f"{f.name}: FAILED to calibrate ({e}), left untouched", err=True)

    if n_applied == 0:
        typer.echo(
            f"Warning: no files matched instrument_sn '{instrument_sn}'.", err=True
        )
    if not ok:
        raise typer.Exit(1)


def _jac_records(files: list[Path]):
    for f in files:
        with xr.open_dataset(f, decode_times=False) as ds:
            yield ds["JAC_T"].values, ds["JAC_C"].values, ds["P"].values


@app.command("calibrate-jac-lag")
def calibrate_jac_lag(
    input_files: Annotated[
        list[Path], typer.Argument(help="Converted (p2nc) NetCDF files to fit")
    ],
    direction: Annotated[
        Literal["down", "up", "both"],
        typer.Option("--direction", help="Profiling direction to fit on"),
    ] = "down",
    report: Annotated[
        Path | None,
        typer.Option("--report", "-r", help="Also write the fits as YAML"),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Write updated files here instead of overwriting in place",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite/--no-overwrite",
            "-w/-W",
            help="Required to overwrite files in place (ignored with --output)",
            show_default=True,
        ),
    ] = False,
):
    """Fit the lag and time constant of JAC_T relative to JAC_C, per instrument.

    Salinity spikes where temperature changes quickly unless conductivity is
    delayed and smoothed to match the slower thermometer. This fits that
    response from the cross-spectrum of JAC_T and JAC_C, pooled over every
    file of an instrument, and records it as `JAC_C_lag`/`JAC_C_tau`
    attributes (seconds) on JAC_C. `eps` then uses the fitted values in place
    of its speed-scaled defaults. JAC_C itself is not modified.

    Run this on p2nc-converted files, before `eps`. An instrument without
    enough profiling data through a temperature gradient is left untouched.

    Examples:
        pyturb calibrate-jac-lag converted/*.nc --overwrite
        pyturb calibrate-jac-lag converted/*.nc -o converted_calibrated/ -r jac_lag.yaml
    """
    files = resolve_input_files(input_files, "*.nc")
    if not files:
        typer.echo("Error: No input files specified.", err=True)
        raise typer.Exit(1)
    _require_output_target(output_dir, overwrite)

    groups: dict[str, list[Path]] = {}
    fs: dict[str, float] = {}
    for f in files:
        with xr.open_dataset(f, decode_times=False) as ds:
            if not all(v in ds for v in ("JAC_T", "JAC_C", "P")):
                typer.echo(f"{f.name}: no JAC_T/JAC_C/P variables, skipped")
                continue
            sn = str(ds.attrs.get("instrument_sn", "unknown"))
            groups.setdefault(sn, []).append(f)
            fs.setdefault(sn, float(ds.fs_slow))

    ok = True
    fits = []
    for sn, group in groups.items():
        fit = fit_ct_response(_jac_records(group), fs[sn], direction=direction)
        if fit is None:
            typer.echo(
                f"SN {sn}: no confident fit, {len(group)} file(s) left untouched",
                err=True,
            )
            continue
        typer.echo(
            f"SN {sn}: lag {fit.lag:.3f} s, tau {fit.tau:.3f} s "
            f"({fit.n_segments} segments at {fit.speed:.2f} dbar/s, "
            f"{len(group)} file(s))"
        )
        fits.append({"instrument_sn": sn, **asdict(fit), "n_files": len(group)})
        for f in group:
            try:
                ds = load_profile_nc(f)
                ds["JAC_C"].attrs["JAC_C_lag"] = np.float32(fit.lag)
                ds["JAC_C"].attrs["JAC_C_tau"] = np.float32(fit.tau)
                ds.attrs["history"] = append_history(
                    ds.attrs,
                    "calibrate-jac-lag",
                    f"JAC_C lag {fit.lag:.3f} s, tau {fit.tau:.3f} s",
                )
                ds.to_netcdf((output_dir / f.name) if output_dir is not None else f)
            except Exception as e:
                ok = False
                typer.echo(f"{f.name}: FAILED ({e}), left untouched", err=True)

    if report is not None:
        report.write_text(yaml.safe_dump(fits, sort_keys=False))
        typer.echo(f"Wrote report to '{report}'")
    if not ok:
        raise typer.Exit(1)


def _print_fit_report(fits: list) -> None:
    """Print a human-readable old-vs-new parameter and data comparison."""
    for fit in fits:
        typer.echo(
            f"\n{fit.probe} (instrument {fit.instrument_sn}, SN {fit.sn}, "
            f"order {fit.order}, {fit.n_points} pts):"
        )
        typer.echo("  parameter    old            new")
        typer.echo(f"  T_0          {fit.old_T_0:<14.4f} {fit.new_T_0:.4f}")
        typer.echo(f"  beta_1       {fit.old_beta_1:<14.4f} {fit.new_beta_1:.4f}")
        old_b2 = f"{fit.old_beta_2:.4f}" if fit.old_beta_2 is not None else "-"
        new_b2 = f"{fit.new_beta_2:.4f}" if fit.new_beta_2 is not None else "-"
        typer.echo(f"  beta_2       {old_b2:<14} {new_b2}")
        typer.echo(f"  lag          {fit.lag_s:+.4f} s (corr {fit.lag_corr:.3f})")
        typer.echo(f"  vs {fit.reference:<9}    old            new")
        typer.echo(
            f"  mean bias    {fit.mean_bias_old_c:<14.4f} {fit.mean_bias_new_c:.4f}"
        )
        typer.echo(
            f"  RMS diff     {fit.rms_diff_old_c:<14.4f} {fit.rms_diff_new_c:.4f}"
        )
        typer.echo(
            f"  max |diff|   {fit.max_abs_diff_old_c:<14.4f} {fit.max_abs_diff_new_c:.4f}"
        )


# --aux/--aux-temp/--ref/--ref-fs, shared by 'calibrate-fp07 fit' and 'auto'.
_AUX_HELP = (
    "Auxiliary NetCDF file with a temperature time series (e.g. a glider's "
    "onboard CTD), for a platform with no onboard reference thermometer "
    "(e.g. a MicroRider). Same file 'eps' takes via --aux."
)
_AUX_TEMP_HELP = (
    "Temperature variable name in the auxiliary file. Required if --aux is given."
)
_REF_HELP = (
    "Reference temperature variable to fit against. Defaults to 'JAC_T', or "
    "'aux_temperature' (the name --aux's temperature is merged in as) if "
    "--aux is given."
)
_REF_FS_HELP = (
    "The reference's own native sample rate (Hz), if sampled well below the "
    "FP07's slow-channel rate (e.g. ~1 Hz for a glider CTD, vs tens of Hz "
    "for the microstructure package) and then upsampled onto its time axis. "
    "Caps the thermal-response-matching filter so the fit and lag estimate "
    "aren't corrupted by content the reference can't actually resolve -- "
    "auto-detected from --aux if omitted; irrelevant without --aux."
)


def _resolve_calibration_reference(
    auxiliary_file: Optional[Path],
    aux_temp: Optional[str],
    reference: Optional[str],
    ref_fs: Optional[float],
) -> tuple[Optional[xr.Dataset], ProfileConfig, str, Optional[float]]:
    """Load --aux (if given) and resolve --ref/--ref-fs defaults.

    Without --aux: reference defaults to "JAC_T", ref_fs stays None (no
    bandwidth cap -- unchanged behavior for a continuously-sampled onboard
    reference). With --aux: reference defaults to "aux_temperature" (the
    name attach_auxiliary populates it as), and ref_fs auto-detects the
    auxiliary dataset's own sample rate unless given explicitly.
    """
    if auxiliary_file is None:
        return None, ProfileConfig(), reference or "JAC_T", ref_fs

    if aux_temp is None:
        typer.echo(
            "Error: --aux-temp is required when --aux is given (which "
            "column in the auxiliary file is temperature).",
            err=True,
        )
        raise typer.Exit(1)

    config = ProfileConfig(aux_temperature=aux_temp)
    aux_ds = load_auxiliary(auxiliary_file, config)
    resolved_ref_fs = (
        ref_fs if ref_fs is not None else infer_sample_rate(aux_ds, config.aux_time)
    )
    return aux_ds, config, reference or "aux_temperature", resolved_ref_fs


@calibrate_fp07_app.command("fit")
def calibrate_fp07_fit(
    converted_file: Annotated[
        Path, typer.Argument(help="A converted (p2nc) NetCDF file to fit from")
    ],
    output: Annotated[
        Path,
        typer.Option(
            "--output", "-o", help="Path to write the calibration report (YAML)"
        ),
    ],
    profile: Annotated[
        int,
        typer.Option(
            "--profile",
            help=(
                "0-based profile index within the file, matching eps's "
                "_p{NNNN} output numbering"
            ),
            show_default=True,
        ),
    ] = 0,
    probes: Annotated[
        str,
        typer.Option("--probe", help="Comma-separated probe channel names"),
    ] = "T1,T2",
    reference: Annotated[Optional[str], typer.Option("--ref", help=_REF_HELP)] = None,
    order: Annotated[
        int,
        typer.Option(
            "--order", help="Steinhart-Hart fit order (1 or 2)", show_default=True
        ),
    ] = 2,
    min_range: Annotated[
        float,
        typer.Option(
            "--min-range",
            help="Minimum reference temperature range (C) required for an order-2 fit",
            show_default=True,
        ),
    ] = 8.0,
    auxiliary_file: Annotated[
        Path | None, typer.Option("--aux", "-a", help=_AUX_HELP)
    ] = None,
    aux_temp: Annotated[
        str | None, typer.Option("--aux-temp", help=_AUX_TEMP_HELP)
    ] = None,
    ref_fs: Annotated[float | None, typer.Option("--ref-fs", help=_REF_FS_HELP)] = None,
):
    """Fit in-situ FP07 calibration coefficients against a reference thermometer.

    Selects one profile from a converted file, regresses each probe's
    resistance-ratio against the reference, and writes a report (old vs new
    parameters, and old vs new agreement with the reference) usable by
    'calibrate-fp07 apply'.

    Examples:
        pyturb calibrate-fp07 fit converted/RIOT_VMP194_0003.nc --profile 0 -o cal.yaml
        pyturb calibrate-fp07 fit converted/MR_0003.nc --profile 0 -o cal.yaml \\
            --aux glider.nc --aux-temp sci_water_temp
    """
    aux_ds, config, reference, ref_fs = _resolve_calibration_reference(
        auxiliary_file, aux_temp, reference, ref_fs
    )
    ds = load_profile_nc(converted_file)
    if aux_ds is not None:
        ds = attach_auxiliary(ds, aux_ds, config)
    ds = prepare_profile(ds, config)
    profile_list = list(split_into_profiles(ds, config)) or [(0, ds)]
    if not (0 <= profile < len(profile_list)):
        typer.echo(
            f"Error: profile {profile} out of range "
            f"(file has {len(profile_list)} detected profiles).",
            err=True,
        )
        raise typer.Exit(1)
    _, profile_ds = profile_list[profile]

    fits = []
    for probe in [p.strip() for p in probes.split(",")]:
        try:
            fit = fit_probe_calibration(
                profile_ds,
                probe,
                config,
                fit_file=converted_file.name,
                profile_index=profile,
                ref=reference,
                order=order,
                min_range_c=min_range,
                ref_fs=ref_fs,
            )
        except (ValueError, KeyError) as e:
            typer.echo(f"Error fitting {probe}: {e}", err=True)
            raise typer.Exit(1)
        fits.append(fit)

    write_report(fits, output)
    _print_fit_report(fits)
    typer.echo(f"\nWrote calibration report to '{output}'")


@calibrate_fp07_app.command("apply")
def calibrate_fp07_apply(
    report: Annotated[
        Path, typer.Argument(help="Calibration report from 'calibrate-fp07 fit'")
    ],
    input_files: Annotated[
        list[Path], typer.Argument(help="Converted NetCDF files to correct")
    ],
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Write corrected files here instead of overwriting in place",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite/--no-overwrite",
            "-w/-W",
            help="Required to overwrite files in place (ignored with --output)",
            show_default=True,
        ),
    ] = False,
):
    """Apply a fitted FP07 calibration to converted files' gradT signal.

    For each file, rebuilds gradT1/gradT2 from raw counts with the new
    coefficients for any probe whose instrument SN and probe SN both match
    an entry in the report (a probe SN alone isn't a safe match key --
    files without a matching instrument+probe SN pair are skipped).
    Requires files converted with the current p2nc (retains raw counts).

    Examples:
        pyturb calibrate-fp07 apply cal.yaml converted/RIOT_VMP194_*.nc --overwrite
        pyturb calibrate-fp07 apply cal.yaml converted/*.nc -o converted_calibrated/
    """
    fits = read_report(report)
    files = resolve_input_files(input_files, "*.nc")
    if not files:
        typer.echo("Error: No input files specified.", err=True)
        raise typer.Exit(1)
    _require_output_target(output_dir, overwrite)
    if not _apply_fits_to_files(fits, files, output_dir):
        raise typer.Exit(1)


def _require_output_target(output_dir: Path | None, overwrite: bool) -> None:
    """Exit with an error unless the caller opted into in-place overwrite or
    a separate output directory."""
    if output_dir is None and not overwrite:
        typer.echo(
            "Error: pass --overwrite to correct files in place, or --output "
            "to write corrected copies elsewhere.",
            err=True,
        )
        raise typer.Exit(1)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)


def _apply_fits_to_files(
    fits: list, files: list[Path], output_dir: Path | None
) -> bool:
    """Apply every fit to every file, writing in place or to output_dir.

    Returns False if any file raised while being calibrated. A single bad
    file must not abort the whole batch (a multi-hour, multi-file run) --
    but callers should surface the failure as a nonzero exit so it isn't
    mistaken for a clean run by an unattended script.
    """
    ok = True
    for f in files:
        try:
            ds = load_profile_nc(f)
            applied = []
            for fit in fits:
                before = ds
                ds = apply_probe_calibration(ds, fit)
                if ds is not before:
                    applied.append(fit.probe)
            if not applied:
                typer.echo(f"{f.name}: no matching probe SN, skipped")
                continue
            ds.attrs["history"] = append_history(
                ds.attrs, "calibrate-fp07", f"{', '.join(applied)} recalibrated"
            )
            out_path = (output_dir / f.name) if output_dir is not None else f
            ds.to_netcdf(out_path)
            typer.echo(f"{f.name}: calibrated -> {out_path}")
        except Exception as e:
            ok = False
            typer.echo(f"{f.name}: FAILED to calibrate ({e}), left untouched", err=True)
    return ok


def _scan_probe_groups(
    files: list[Path], probes: list[str]
) -> dict[str, dict[tuple[str, str], list[Path]]]:
    """Group files by (instrument_sn, probe_sn), per probe channel.

    Opens each file without loading data, just to read its instrument SN
    and each probe's calibration attrs.
    """
    groups: dict[str, dict[tuple[str, str], list[Path]]] = {p: {} for p in probes}
    for f in files:
        try:
            ds = xr.open_dataset(f, decode_times=False)
        except Exception as e:
            typer.echo(f"{f.name}: failed to open ({e}), skipping in scan", err=True)
            continue
        try:
            instrument_sn = str(ds.attrs.get("instrument_sn", "unknown"))
            for probe in probes:
                if probe not in ds:
                    continue
                try:
                    params = _channel_params(ds, probe)
                except ValueError:
                    continue
                sn = str(params.get("sn", "unknown"))
                groups[probe].setdefault((instrument_sn, sn), []).append(f)
        finally:
            ds.close()
    return groups


# A probe channel that dies mid-deployment (broken connection, shorted or
# open thermistor, etc.) rails its raw counts to the ADC's saturation limit
# instead of tracking real temperature. If enough of a candidate profile's
# counts sit within this many counts of either rail, it must never be used
# as a fit source: the regression over a collapsed/degenerate range can
# still look deceptively confident (a low residual and a fine lag_corr) on
# its own segment while producing physically nonsense coefficients that
# blow up when applied elsewhere.
_RAIL_MARGIN_COUNTS = 500.0
_RAIL_FRACTION_THRESHOLD = 0.3


def _is_railed(counts: np.ndarray, adc_bits: int) -> bool:
    """True if too much of a raw-counts segment sits pinned near either ADC
    rail -- see _RAIL_MARGIN_COUNTS/_RAIL_FRACTION_THRESHOLD above."""
    half_range = 2 ** (adc_bits - 1)
    near_rail = (counts > half_range - _RAIL_MARGIN_COUNTS) | (
        counts < -half_range + _RAIL_MARGIN_COUNTS
    )
    return bool(np.mean(near_rail) > _RAIL_FRACTION_THRESHOLD)


def _drop_railed_profiles(
    probe: str, profile_list: list[tuple[int, xr.Dataset]]
) -> list[tuple[int, xr.Dataset]]:
    """profile_list with any railed profile removed (see _is_railed) --
    fit_probe_calibration_multi aggregates every profile it's given, so a
    railed segment mixed in with healthy ones would otherwise corrupt the
    concatenated regression. Falls back to the unfiltered list if that
    would remove everything (the caller's fit attempt can still fail/be
    judged implausible downstream)."""
    counts_name = f"{probe}_counts"
    kept = []
    for pidx, profile_ds in profile_list:
        if counts_name in profile_ds:
            try:
                adc_bits = int(float(_channel_params(profile_ds, probe)["adc_bits"]))
                if _is_railed(profile_ds[counts_name].values, adc_bits):
                    continue
            except (ValueError, KeyError):
                pass
        kept.append((pidx, profile_ds))
    return kept or profile_list


def _fit_from_middle_of_group(
    group_files: list[Path],
    probe: str,
    config: ProfileConfig,
    reference: str,
    order: int,
    min_range: float,
    aux_ds: Optional[xr.Dataset] = None,
    ref_fs: Optional[float] = None,
) -> Optional[ProbeCalibrationFit]:
    """Fit from the file at the middle of the (sorted) group, aggregating
    across every one of its profiles.

    Uses fit_probe_calibration_multi exclusively (median lag across all of
    a file's profiles, then a single Steinhart-Hart regression on their
    concatenated data) rather than trying single profiles first: the
    aggregate matches or beats the best single-profile fit for every
    well-behaved probe, and also rescues a probe whose per-profile lag
    search is individually too noisy to trust.

    Railed profiles (see _is_railed -- a probe that died mid-deployment but
    kept reporting the same SN) are dropped from a file's aggregate before
    fitting. Accepts a candidate file's aggregate fit if it's confident
    (see fp07_calibration.fit_is_confident) -- a confident lag with a low
    residual doesn't guarantee the fitted coefficients generalize (see
    fit_is_plausible's docstring). Falls back to files progressively
    further from the middle if a file's aggregate doesn't qualify. If
    nothing plausible ever gets a confident lag, returns the most-
    plausible-yet-unconfident fit seen; only as an absolute last resort
    (nothing plausible found at all) does it return an implausible one,
    with a clear warning either way rather than giving up entirely.
    """
    group_files = sorted(group_files)
    mid = len(group_files) // 2
    candidate_order = [mid]
    for delta in range(1, len(group_files)):
        if mid + delta < len(group_files):
            candidate_order.append(mid + delta)
        if mid - delta >= 0:
            candidate_order.append(mid - delta)

    best_fit: Optional[ProbeCalibrationFit] = None
    best_implausible_fit: Optional[ProbeCalibrationFit] = None

    for idx in candidate_order:
        f = group_files[idx]
        try:
            ds = load_profile_nc(f)
            if aux_ds is not None:
                ds = attach_auxiliary(ds, aux_ds, config)
            ds = prepare_profile(ds, config)
            profile_list = list(split_into_profiles(ds, config)) or [(0, ds)]
        except Exception as e:
            _log.debug(f"{probe}: could not prepare {f.name}: {e}")
            continue

        try:
            fit = fit_probe_calibration_multi(
                _drop_railed_profiles(probe, profile_list),
                probe,
                config,
                fit_file=f.name,
                ref=reference,
                order=order,
                min_range_c=min_range,
                ref_fs=ref_fs,
            )
        except Exception as e:
            _log.debug(f"{probe}: aggregate fit on {f.name} failed: {e}")
            continue

        if not fit_is_plausible(fit):
            _log.debug(
                f"{probe}: {f.name} gave an implausible aggregate fit "
                f"(T_0={fit.new_T_0:.1f}K, beta_1={fit.new_beta_1:.1f}); "
                "skipping as a fit source."
            )
            if best_implausible_fit is None or abs(fit.lag_corr) > abs(
                best_implausible_fit.lag_corr
            ):
                best_implausible_fit = fit
            continue
        if abs(fit.lag_corr) >= MIN_LAG_CORR:
            return fit
        if best_fit is None or abs(fit.lag_corr) > abs(best_fit.lag_corr):
            best_fit = fit

    if best_fit is not None:
        typer.echo(
            f"{probe} (instrument {best_fit.instrument_sn}, SN {best_fit.sn}): "
            f"no candidate profile gave a confident lag estimate (best "
            f"lag_corr={best_fit.lag_corr:.2f}); using it anyway.",
            err=True,
        )
        return best_fit

    if best_implausible_fit is not None:
        typer.echo(
            f"{probe} (instrument {best_implausible_fit.instrument_sn}, SN "
            f"{best_implausible_fit.sn}): no candidate profile gave a "
            f"physically plausible fit (best available: "
            f"T_0={best_implausible_fit.new_T_0:.1f}K, "
            f"beta_1={best_implausible_fit.new_beta_1:.1f}, expected roughly "
            f"[{MIN_PLAUSIBLE_T0_K:.0f}, {MAX_PLAUSIBLE_T0_K:.0f}]K / "
            f"[{MIN_PLAUSIBLE_BETA1:.0f}, {MAX_PLAUSIBLE_BETA1:.0f}]); "
            "using it anyway as a last resort -- this probe/period likely "
            "isn't calibratable and its data should be treated with "
            "suspicion.",
            err=True,
        )
        return best_implausible_fit

    return None


@calibrate_fp07_app.command("auto")
def calibrate_fp07_auto(
    input_files: Annotated[
        list[Path], typer.Argument(help="Converted NetCDF files to scan and correct")
    ],
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Write corrected files here instead of overwriting in place",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite/--no-overwrite",
            "-w/-W",
            help="Required to overwrite files in place (ignored with --output)",
            show_default=True,
        ),
    ] = False,
    probes: Annotated[
        str,
        typer.Option("--probe", help="Comma-separated probe channel names"),
    ] = "T1,T2",
    reference: Annotated[Optional[str], typer.Option("--ref", help=_REF_HELP)] = None,
    order: Annotated[
        int,
        typer.Option(
            "--order", help="Steinhart-Hart fit order (1 or 2)", show_default=True
        ),
    ] = 2,
    min_range: Annotated[
        float,
        typer.Option(
            "--min-range",
            help="Minimum reference temperature range (C) required for an order-2 fit",
            show_default=True,
        ),
    ] = 8.0,
    report: Annotated[
        Path | None,
        typer.Option("--report", "-r", help="Also write the combined report as YAML"),
    ] = None,
    auxiliary_file: Annotated[
        Path | None, typer.Option("--aux", "-a", help=_AUX_HELP)
    ] = None,
    aux_temp: Annotated[
        str | None, typer.Option("--aux-temp", help=_AUX_TEMP_HELP)
    ] = None,
    ref_fs: Annotated[float | None, typer.Option("--ref-fs", help=_REF_FS_HELP)] = None,
):
    """Scan, fit, and apply FP07 in-situ calibration across a set of files.

    Groups the input files by (instrument, probe serial number), fits each
    group once from the detected profile with the widest reference-
    temperature range in the file nearest the middle of that group (falling
    back to neighboring files if needed), then applies every fit to every
    matching input file. A convenience wrapper around 'calibrate-fp07 fit'
    + 'apply' for a whole deployment at once; use those directly for manual
    control over which file/profile to fit from.

    Examples:
        pyturb calibrate-fp07 auto converted/*.nc --overwrite
        pyturb calibrate-fp07 auto converted/*.nc -o converted_calibrated/ -r cal.yaml
        pyturb calibrate-fp07 auto converted/MR_*.nc --overwrite \\
            --aux glider.nc --aux-temp sci_water_temp
    """
    files = resolve_input_files(input_files, "*.nc")
    if not files:
        typer.echo("Error: No input files specified.", err=True)
        raise typer.Exit(1)
    _require_output_target(output_dir, overwrite)

    aux_ds, config, reference, ref_fs = _resolve_calibration_reference(
        auxiliary_file, aux_temp, reference, ref_fs
    )

    probe_list = [p.strip() for p in probes.split(",")]
    groups = _scan_probe_groups(files, probe_list)

    fits: list[ProbeCalibrationFit] = []
    for probe, sn_groups in groups.items():
        for (instrument_sn, sn), group_files in sn_groups.items():
            fit = _fit_from_middle_of_group(
                group_files,
                probe,
                config,
                reference,
                order,
                min_range,
                aux_ds=aux_ds,
                ref_fs=ref_fs,
            )
            if fit is None:
                typer.echo(
                    f"{probe} (instrument {instrument_sn}, SN {sn}): could not "
                    f"fit from any of its {len(group_files)} file(s), skipping",
                    err=True,
                )
                continue
            typer.echo(
                f"Fitted {probe} (instrument {instrument_sn}, SN {sn}) from "
                f"{fit.fit_file}:p{fit.profile_index} ({len(group_files)} file(s) "
                "in this group)"
            )
            fits.append(fit)

    if not fits:
        typer.echo("Error: No probes could be calibrated.", err=True)
        raise typer.Exit(1)

    _print_fit_report(fits)
    if report is not None:
        write_report(fits, report)
        typer.echo(f"\nWrote calibration report to '{report}'")

    typer.echo("")
    if not _apply_fits_to_files(fits, files, output_dir):
        raise typer.Exit(1)
