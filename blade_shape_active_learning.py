from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from blade_shape_cfx_runner import pipeline_options, run_cfx_pipeline
from blade_shape_convergence import ConvergencePolicy, ReviewPolicy
from blade_shape_local_config import OPTIONAL_KEYS, apply_local_paths
import blade_shape_tip_clearance as tip_clearance
import blade_shape_refinement as refinement
import blade_shape_signature as signatures
from blade_shape_acquisition import expected_hvi
import blade_shape_pending as pending
import blade_shape_interrupt as interruption
from blade_shape_runtime import output_lock, file_identity, atomic_json, case_reservations, stream_seed

try:
    from scipy.stats import qmc
except Exception:  # pragma: no cover
    qmc = None

try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
except Exception:  # pragma: no cover
    GaussianProcessRegressor = None
    ConstantKernel = None
    Matern = None
    WhiteKernel = None


CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
OBJECTIVE_COLUMNS = ["Efficiency", "MassFlow"]
RESULT_COLUMNS = ["Efficiency", "PressureRatio", "MassFlow", "Power", "totalpressureratio"]
SAMPLE_COLUMNS = [
    "sample_phase",
    "doe_index",
    "al_iteration",
    "batch_index",
    "selection_rank",
    "selection_source",
    "experiment_id",
    "design_role",
]
STATUS_COLUMNS = ["status", "failure_stage", "message", "case_dir", "run_id", signatures.COLUMN]
# Design variables are mapped to the CFturbo meanline by name, never by position.
HUB_BETA_VARIABLES = tuple(f"hub_beta_{i}_deg_offset" for i in range(5))
SHROUD_BETA_VARIABLES = tuple(f"shroud_beta_{i}_deg_offset" for i in range(5))
HUB_THETA_VARIABLE = "hub_theta_deg_offset"
SHROUD_THETA_VARIABLE = "shroud_theta_deg_offset"
GEOMETRY_VARIABLES = (*HUB_BETA_VARIABLES, *SHROUD_BETA_VARIABLES, HUB_THETA_VARIABLE, SHROUD_THETA_VARIABLE)


@dataclass
class BaselineShape:
    hub_beta_rad: np.ndarray
    shroud_beta_rad: np.ndarray
    hub_x: np.ndarray
    shroud_x: np.ndarray
    hub_theta_rad: float
    shroud_theta_rad: float


@dataclass
class CaseResult:
    row: dict[str, Any]
    success: bool


@dataclass
class SelectedCandidate:
    x: np.ndarray
    selection_rank: int
    selection_source: str
    acquisition_score: float = np.nan
    ehvi: float = np.nan
    distance_to_existing: float = np.nan
    pred_mean: np.ndarray | None = None
    pred_std: np.ndarray | None = None
    candidate_role: str = "ehvi"
    metadata: dict[str, Any] = field(default_factory=dict)


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    payload["_config_path"] = str(config_path.resolve())
    apply_local_paths(payload, config_path)
    local = payload.get("_local_paths", {})
    # The tip-correction paths are optional (checked when the correction is on).
    empty = [key for key in local.get("keys", []) if not payload["paths"].get(key) and key not in OPTIONAL_KEYS]
    if empty:
        where = local["ini"] if local.get("found") else f"{local['ini']} (not found; copy blade_shape_local.ini.example)"
        print(f"Warning: empty paths {', '.join(empty)}; set them in {where}", file=sys.stderr)
    ConvergencePolicy.from_config(payload)
    ReviewPolicy.from_config(payload)
    tip_clearance.TipClearanceSettings.from_config(payload)
    doe_settings(payload)
    geometry_indices(payload)
    surrogate_choice(payload)
    refinement.review_training(payload)
    refinement.active_indices(payload)
    refinement.diagnostic_min_coverage(payload)
    return payload


def variable_names(config: dict[str, Any]) -> list[str]:
    return [item["name"] for item in config["variables"]]


def lower_bounds(config: dict[str, Any]) -> np.ndarray:
    return np.array([float(item["lower"]) for item in config["variables"]], dtype=float)


def upper_bounds(config: dict[str, Any]) -> np.ndarray:
    return np.array([float(item["upper"]) for item in config["variables"]], dtype=float)


def _indexed_values(parent: ET.Element) -> list[ET.Element]:
    values = list(parent.findall("Value"))
    return sorted(values, key=lambda item: int(item.attrib.get("Index", "0")))


def extract_baseline(config: dict[str, Any]) -> BaselineShape:
    template = Path(config["paths"]["cft_batch_template"])
    root = ET.parse(template).getroot()
    blade = root.find(".//Updates//BladePropsML[@Name='Main blade']")
    if blade is None:
        raise ValueError(f"Cannot find Main blade update node in {template}")
    beta1 = _indexed_values(blade.find("Beta1"))
    beta2 = _indexed_values(blade.find("Beta2"))
    if len(beta1) < 2 or len(beta2) < 2:
        raise ValueError("Beta1/Beta2 endpoint arrays must contain hub and shroud values.")

    lines = root.findall(".//Updates//TMeanLine")
    by_index = {int(line.attrib.get("Index", "-1")): line for line in lines}
    if 0 not in by_index or 1 not in by_index:
        raise ValueError("Expected TMeanLine Index=0 and Index=1 in batch template updates.")

    def line_values(line: ET.Element, start: float, end: float) -> tuple[np.ndarray, np.ndarray, float]:
        inner = line.find("InnerProgPoints")
        xs = [0.0]
        ys = [start]
        if inner is not None:
            for value in _indexed_values(inner):
                x_node = value.find("x")
                y_node = value.find("y")
                if x_node is None or y_node is None:
                    raise ValueError("InnerProgPoints must contain x and y values.")
                xs.append(float(x_node.text))
                ys.append(float(y_node.text))
        else:
            prog = line.find("ProgPoints")
            if prog is None:
                raise ValueError("TMeanLine must contain InnerProgPoints or ProgPoints.")
            xs = []
            ys = []
            for value in _indexed_values(prog):
                xs.append(float(value.find("x").text))
                ys.append(float(value.find("y").text))
        xs.append(1.0)
        ys.append(end)
        theta_node = line.find("lePos")
        if theta_node is None:
            theta_node = line.find("StackingPhi")
        if theta_node is None:
            raise ValueError("TMeanLine missing lePos or StackingPhi.")
        return np.array(xs, dtype=float), np.array(ys, dtype=float), float(theta_node.text)

    hub_x, hub_beta, hub_theta = line_values(by_index[0], float(beta1[0].text), float(beta2[0].text))
    shroud_x, shroud_beta, shroud_theta = line_values(by_index[1], float(beta1[1].text), float(beta2[1].text))
    return BaselineShape(hub_beta, shroud_beta, hub_x, shroud_x, hub_theta, shroud_theta)


def vector_to_sample(config: dict[str, Any], x: np.ndarray) -> dict[str, float]:
    return {name: float(value) for name, value in zip(variable_names(config), x)}


def sample_to_vector(config: dict[str, Any], sample: dict[str, Any]) -> np.ndarray:
    return np.array([float(sample[name]) for name in variable_names(config)], dtype=float)


def geometry_indices(config: dict[str, Any]) -> dict[str, Any]:
    """Vector positions of the meanline offsets, looked up by variable name.

    Every geometry name must be present exactly once and no other name may
    appear: an unmapped variable would be sampled and modelled but never reach
    CFturbo.
    """
    names = variable_names(config)
    missing = [name for name in GEOMETRY_VARIABLES if name not in names]
    unknown = [name for name in names if name not in GEOMETRY_VARIABLES]
    if missing or unknown or len(names) != len(set(names)):
        raise ValueError(
            "config['variables'] must name each meanline offset exactly once; "
            f"missing: {missing or 'none'}; not mapped to geometry: {unknown or 'none'}"
        )
    position = {name: index for index, name in enumerate(names)}
    return {
        "hub_beta": [position[name] for name in HUB_BETA_VARIABLES],
        "shroud_beta": [position[name] for name in SHROUD_BETA_VARIABLES],
        "hub_theta": position[HUB_THETA_VARIABLE],
        "shroud_theta": position[SHROUD_THETA_VARIABLE],
    }


def candidate_geometry(config: dict[str, Any], baseline: BaselineShape, x: np.ndarray) -> dict[str, Any]:
    offsets = np.array(x, dtype=float)
    index = geometry_indices(config)
    hub_offsets = np.deg2rad(offsets[index["hub_beta"]])
    shroud_offsets = np.deg2rad(offsets[index["shroud_beta"]])
    hub_theta = baseline.hub_theta_rad + math.radians(float(offsets[index["hub_theta"]]))
    shroud_theta = baseline.shroud_theta_rad + math.radians(float(offsets[index["shroud_theta"]]))
    return {
        "hub_beta_rad": (baseline.hub_beta_rad + hub_offsets).tolist(),
        "shroud_beta_rad": (baseline.shroud_beta_rad + shroud_offsets).tolist(),
        "hub_theta_rad": float(hub_theta),
        "shroud_theta_rad": float(shroud_theta),
        "baseline_hub_beta_rad": baseline.hub_beta_rad.tolist(),
        "baseline_shroud_beta_rad": baseline.shroud_beta_rad.tolist(),
        "baseline_hub_theta_rad": float(baseline.hub_theta_rad),
        "baseline_shroud_theta_rad": float(baseline.shroud_theta_rad),
        "hub_x": baseline.hub_x.tolist(),
        "shroud_x": baseline.shroud_x.tolist(),
    }


#: Grid of the generated beta(x) curve used by the geometry rules.
CURVE_GRID = np.linspace(0.0, 1.0, 31)
_BEZIER_T = np.linspace(0.0, 1.0, 2001)


def beta_curve(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """The meanline beta(x) that CFturbo draws through these control points.

    The five (x, beta) points are the control polygon of a Bezier curve, so the
    curve passes through the end points only: an inner offset moves it by at
    most 0.42 (points 1 and 3) or 0.375 (point 2) of the offset. Evaluated
    parametrically and resampled on ``CURVE_GRID`` (x(t) is monotone).
    """
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    n = len(xs) - 1
    basis = np.array([math.comb(n, i) * _BEZIER_T**i * (1 - _BEZIER_T)**(n - i) for i in range(n + 1)])
    return np.interp(CURVE_GRID, basis.T @ xs, basis.T @ ys)


def beta_curve_change_deg(baseline: BaselineShape, geom: dict[str, Any], side: str) -> np.ndarray:
    """Change of the generated beta(x) curve from the baseline curve, in degrees."""
    xs = getattr(baseline, f'{side}_x')
    return np.rad2deg(beta_curve(xs, np.array(geom[f'{side}_beta_rad'], dtype=float))
                      - beta_curve(xs, getattr(baseline, f'{side}_beta_rad')))


def constraint_violations(config: dict[str, Any], baseline: BaselineShape, x: np.ndarray) -> list[str]:
    """Geometry rules on the generated curve, not on the control-point offsets.

    ``max_beta_offset_deg`` caps how far the Bezier beta(x) curve moves from
    the baseline curve (never more than the largest control offset, so the
    same number is looser than a cap on the offsets), and the step rule
    compares the curve's largest step on ``CURVE_GRID`` with the baseline
    curve's. The control polygon overstated both near steep end segments.
    """
    x = np.asarray(x, dtype=float)
    if x.shape != (len(config['variables']),) or not np.isfinite(x).all():
        return ['invalid_vector']
    constraints = config["constraints"]
    geom = candidate_geometry(config, baseline, x)
    max_beta_offset = float(constraints["max_beta_offset_deg"])
    max_theta_offset = float(constraints["max_theta_offset_deg"])
    violations: list[str] = []
    if np.any(x < lower_bounds(config)-1e-10) or np.any(x > upper_bounds(config)+1e-10):
        violations.append('variable_bounds')
    if not refinement.same_slice_mask(config,x)[0]:
        violations.append('fixed_variables')
    for side in ('hub', 'shroud'):
        if np.max(np.abs(beta_curve_change_deg(baseline, geom, side))) > max_beta_offset + 1e-9:
            violations.append(f"{side}_beta_offset")
    index = geometry_indices(config)
    if (abs(float(x[index["hub_theta"]])) > max_theta_offset + 1e-9
            or abs(float(x[index["shroud_theta"]])) > max_theta_offset + 1e-9):
        violations.append("theta_offset")

    requested = float(constraints["max_generated_beta_step_deg"])
    margin = float(constraints.get("baseline_step_margin_deg", 0.5))
    for side in ('hub', 'shroud'):
        xs = getattr(baseline, f'{side}_x')
        base_step = np.max(np.abs(np.diff(np.rad2deg(beta_curve(xs, getattr(baseline, f'{side}_beta_rad'))))))
        step = np.max(np.abs(np.diff(np.rad2deg(beta_curve(xs, np.array(geom[f'{side}_beta_rad'], dtype=float))))))
        if step > max(requested, base_step + margin) + 1e-9:
            violations.append(f"{side}_beta_step")
    return violations


def output_dir(config: dict[str, Any]) -> Path:
    value = str(config["paths"].get("output_dir") or "").strip()
    if not value:
        # Path('') would silently mean the current directory
        ini = config.get("_local_paths", {}).get("ini", "blade_shape_local.ini")
        raise ValueError(f"paths.output_dir is empty; set it in {ini} (see blade_shape_local.ini.example)")
    return Path(value)


def training_csv_path(config: dict[str, Any]) -> Path:
    return output_dir(config) / "training_data.csv"


def diagnostics_csv_path(config: dict[str, Any]) -> Path:
    return output_dir(config) / "active_learning_diagnostics.csv"


def all_columns(config: dict[str, Any]) -> list[str]:
    return variable_names(config) + RESULT_COLUMNS + SAMPLE_COLUMNS + STATUS_COLUMNS


def diagnostic_columns(config: dict[str, Any]) -> list[str]:
    columns = [
        "iteration",
        "run_id",
        "status",
        "selection_rank",
        "selection_source",
        "candidate_role", "slice_id", "candidate_on_slice", "inactive_distance_norm",
        "surrogate_model", "history_train_count", "slice_train_count", "calibration_count", "challenger_status",
        "hv_before", "hv_after", "hv_gain", "engineering_nondominated",
        "ehvi_samples", "ehvi_base_samples", "ehvi_base_estimate", "ehvi_sampling_change",
        "local_region_count", "local_radius_norm",
        "acquisition_score",
        "ehvi",
        "distance_to_existing",
        "pareto_rows_before",
        "pareto_rows_after",
        "case_dir",
        "failure_stage",
        "message",
    ]
    for objective in OBJECTIVE_COLUMNS:
        columns.extend([f"pred_{objective}", f"raw_std_{objective}", f"std_{objective}",
                        f"calibration_scale_{objective}", f"true_{objective}", f"prediction_error_{objective}",
                        f"challenger_pred_{objective}", f"challenger_std_{objective}", f"delta_best_{objective}"])
    return columns


def load_training(config: dict[str, Any]) -> pd.DataFrame:
    path = training_csv_path(config)
    if not path.exists():
        return pd.DataFrame(columns=all_columns(config))
    return normalize_training_frame(config, pd.read_csv(path))


def normalize_training_frame(config: dict[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    columns = list(dict.fromkeys(all_columns(config) + list(frame.columns)))
    if frame.empty:
        return pd.DataFrame(columns=columns)

    diagnostics = load_existing_diagnostics(config)
    initial_samples = int(config.get("runtime", {}).get("initial_samples", 0))
    batch_size = max(1, int(config.get("runtime", {}).get("batch_size", 1)))

    for column in columns:
        if column not in frame.columns:
            frame[column] = np.nan
    for column in ["sample_phase", "selection_source", "failure_stage", "message", "case_dir", "run_id"]:
        if column in frame.columns:
            frame[column] = frame[column].astype("object")

    for idx, row in frame.iterrows():
        if row.get('sample_phase') == 'boundary':
            continue
        run_number = parse_case_number(row.get("run_id", ""))
        diag = diagnostics.get(str(row.get("run_id", "")))
        if diag:
            inferred_phase = "active_learning"
        elif run_number is not None and run_number < initial_samples:
            inferred_phase = "doe"
        else:
            inferred_phase = "active_learning"

        if (
            pd.isna(frame.at[idx, "sample_phase"])
            or str(frame.at[idx, "sample_phase"]).strip() == ""
        ):
            frame.at[idx, "sample_phase"] = inferred_phase
        if frame.at[idx, "sample_phase"] == "doe":
            if pd.isna(frame.at[idx, "doe_index"]) and run_number is not None:
                frame.at[idx, "doe_index"] = run_number
            frame.at[idx, "al_iteration"] = np.nan
            frame.at[idx, "batch_index"] = np.nan
            frame.at[idx, "selection_rank"] = np.nan
            frame.at[idx, "selection_source"] = ""
        else:
            frame.at[idx, "doe_index"] = np.nan
            al_offset = None if run_number is None else max(0, run_number - initial_samples)
            if pd.isna(frame.at[idx, "al_iteration"]):
                if diag and str(diag.get("iteration", "")).strip() != "":
                    frame.at[idx, "al_iteration"] = diag.get("iteration")
                elif al_offset is not None:
                    frame.at[idx, "al_iteration"] = al_offset // batch_size
            if pd.isna(frame.at[idx, "batch_index"]):
                if diag and str(diag.get("selection_rank", "")).strip() != "":
                    frame.at[idx, "batch_index"] = diag.get("selection_rank")
                elif al_offset is not None:
                    frame.at[idx, "batch_index"] = al_offset % batch_size + 1
            if pd.isna(frame.at[idx, "selection_rank"]):
                if diag and str(diag.get("selection_rank", "")).strip() != "":
                    frame.at[idx, "selection_rank"] = diag.get("selection_rank")
                elif not pd.isna(frame.at[idx, "batch_index"]):
                    frame.at[idx, "selection_rank"] = frame.at[idx, "batch_index"]
            if pd.isna(frame.at[idx, "selection_source"]) or str(frame.at[idx, "selection_source"]).strip() == "":
                frame.at[idx, "selection_source"] = diag.get("selection_source", "unknown_active_learning") if diag else "unknown_active_learning"

    return frame[columns]


def parse_case_number(run_id: Any) -> int | None:
    text = str(run_id)
    if not text.startswith("case_"):
        return None
    try:
        return int(text.split("_", 1)[1])
    except Exception:
        return None


def load_existing_diagnostics(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    path = diagnostics_csv_path(config)
    if not path.exists():
        return {}
    try:
        frame = pd.read_csv(path)
    except Exception:
        return {}
    if "run_id" not in frame.columns:
        return {}
    return {str(row["run_id"]): row.to_dict() for _, row in frame.iterrows()}


def append_compatible_csv(path: Path, row: dict[str, Any], columns: list[str],
                          normalizer: Any = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if normalizer is not None and not existing.empty:
        existing = normalizer(existing)
    order = list(dict.fromkeys(list(existing.columns) + columns + list(row)))
    if 'run_id' in existing and 'status' in existing and row.get('run_id'):
        retry = existing.run_id.eq(row['run_id']) & existing.status.eq('interrupted')
        if int(retry.sum()) == 1:
            row = {**existing.loc[retry].iloc[0].to_dict(), **row}
            existing = existing.loc[~retry]
    frame = pd.concat([existing.reindex(columns=order), pd.DataFrame([row]).reindex(columns=order)], ignore_index=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(temp, index=False)
    temp.replace(path)


def append_row(config: dict[str, Any], row: dict[str, Any]) -> None:
    # The label belongs to the inputs it was computed under; see blade_shape_signature.
    row = {**row, signatures.COLUMN: row.get(signatures.COLUMN) or signatures.remember(config)}
    path = training_csv_path(config)
    if path.exists():
        frame = pd.read_csv(path)
        match = frame.index[frame.run_id.eq(row.get('run_id'))]
        if len(match) == 1 and frame.at[match[0], 'status'] == 'interrupted':
            index = match[0]
            for key, value in row.items():
                if key not in frame:
                    frame[key] = pd.Series(dtype=object)
                frame[key] = frame[key].astype(object)
                frame.at[index, key] = value
            temporary = path.with_suffix('.csv.tmp')
            frame.to_csv(temporary, index=False)
            temporary.replace(path)
            return
    append_compatible_csv(training_csv_path(config), row, all_columns(config),
                          lambda df: normalize_training_frame(config, df))


def append_diagnostic_row(config: dict[str, Any], row: dict[str, Any]) -> None:
    append_compatible_csv(diagnostics_csv_path(config), row, diagnostic_columns(config))


def write_iteration_summary(config: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    path = output_dir(config) / "iteration_summary.csv"
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)


def write_pareto(config: dict[str, Any], df: pd.DataFrame) -> pd.DataFrame:
    success = df[(df["status"] == "success") & signatures.evidence_mask(config, df)].copy()
    # A success row with a missing/non-finite objective (e.g. a hand-edited CSV)
    # is never dominated under NaN comparisons and would leak into both fronts.
    objectives = success[OBJECTIVE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    success = success.loc[np.isfinite(objectives.to_numpy(dtype=float)).all(axis=1)]
    if success.empty:
        pareto = pd.DataFrame(columns=df.columns)
        strict_pareto = pd.DataFrame(columns=df.columns)
    else:
        y = success[OBJECTIVE_COLUMNS].astype(float).to_numpy()
        strict_mask = pareto_mask(y)
        strict_pareto = success.loc[strict_mask].copy()
        mask = pareto_mask(y, objective_tolerances(config))
        pareto = success.loc[mask].copy()
        pareto = pareto.sort_values(OBJECTIVE_COLUMNS, ascending=False)
        strict_pareto = strict_pareto.sort_values(OBJECTIVE_COLUMNS, ascending=False)
    pareto_path = output_dir(config) / "pareto_front.csv"
    strict_pareto_path = output_dir(config) / "pareto_front_strict.csv"
    pareto_path.parent.mkdir(parents=True, exist_ok=True)
    pareto.to_csv(pareto_path, index=False)
    strict_pareto.to_csv(strict_pareto_path, index=False)
    return pareto


def lhs_samples(config: dict[str, Any], count: int, seed: int) -> np.ndarray:
    lb = lower_bounds(config)
    ub = upper_bounds(config)
    if count <= 0:
        return np.empty((0, len(lb)))
    if qmc is not None:
        sampler = qmc.LatinHypercube(d=len(lb), seed=seed)
        unit = sampler.random(count)
    else:
        rng = np.random.default_rng(seed)
        unit = rng.random((count, len(lb)))
    return refinement.enforce_fixed(config, lb + unit * (ub - lb))


def doe_settings(config: dict[str, Any]) -> dict[str, Any]:
    """The optional ``doe`` section, checked. Without it the DOE is the earlier
    one: no baseline point, one Latin hypercube, no shroud rise cap."""
    raw = config.get('doe', {})
    unknown = set(raw) - {'include_baseline', 'lhs_designs', 'max_shroud_front_raise_deg'}
    if unknown:
        raise ValueError(f"Unknown doe settings: {sorted(unknown)}")
    settings = {'include_baseline': raw.get('include_baseline', False),
                'lhs_designs': raw.get('lhs_designs', 1),
                'max_shroud_front_raise_deg': raw.get('max_shroud_front_raise_deg')}
    if not isinstance(settings['include_baseline'], bool):
        raise ValueError('doe.include_baseline must be true or false')
    if type(settings['lhs_designs']) is not int or not 1 <= settings['lhs_designs'] <= 1000:
        raise ValueError('doe.lhs_designs must be an integer in [1, 1000]')
    cap = settings['max_shroud_front_raise_deg']
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(cap)):
        raise ValueError('doe.max_shroud_front_raise_deg must be a number or null')
    return settings


def shroud_front_raise_deg(config: dict[str, Any], baseline: BaselineShape, x: np.ndarray) -> float:
    """Mean rise of the shroud beta(x) curve over the front half chord (x <= 0.5)."""
    change = beta_curve_change_deg(baseline, candidate_geometry(config, baseline, x), 'shroud')
    return float(change[CURVE_GRID <= 0.5].mean())


def doe_samples(config: dict[str, Any], baseline: BaselineShape, count: int, seed: int,
                existing: np.ndarray) -> list[np.ndarray]:
    """Initial design: the baseline first (optional), then a filtered Latin hypercube.

    Each design takes, in order, the points of a Latin hypercube four times the
    request that satisfy the geometry rules, the optional DOE-only shroud
    front-half rise cap and the duplicate distance. Past about 1 deg of rise
    most runs on this impeller stalled with residuals in the high 1e-4 decade,
    so the cap spends fewer initial runs there without forbidding the region
    later. With ``lhs_designs`` > 1 the design whose closest pair (existing
    designs included, active coordinates normalized) is farthest apart wins:
    a maximin choice that keeps the near-uniform one-variable spread of a
    Latin hypercube, unlike point-by-point maximin, which crowds the bounds.
    """
    settings = doe_settings(config)
    out: list[np.ndarray] = []
    anchors = existing.copy() if existing.size else np.empty((0, len(config['variables'])))
    if count <= 0:
        return out
    if settings['include_baseline']:
        zero = refinement.enforce_fixed(config, np.zeros(len(config['variables'])))
        if not constraint_violations(config, baseline, zero) and is_far_enough(config, zero, anchors):
            out.append(zero)
            anchors = np.vstack([anchors, zero[None, :]])
    need, cap = count - len(out), settings['max_shroud_front_raise_deg']
    best: list[np.ndarray] = []
    best_score = -np.inf
    for design in range(settings['lhs_designs']):
        # Design 0 is the Latin hypercube the earlier DOE drew from this seed.
        chosen: list[np.ndarray] = []
        nearby = anchors
        for x in lhs_samples(config, need * 4, seed if design == 0 else stream_seed(seed, 'doe_lhs', design)):
            if len(chosen) >= need:
                break
            if (constraint_violations(config, baseline, x) or not is_far_enough(config, x, nearby)
                    or (cap is not None and shroud_front_raise_deg(config, baseline, x) > cap + 1e-9)):
                continue
            chosen.append(x)
            nearby = np.vstack([nearby, x[None, :]]) if nearby.size else x[None, :]
        if not chosen:
            continue
        points = np.array(chosen)
        score = min([refinement.active_distances(config, points[i:i + 1], np.delete(nearby, len(anchors) + i, 0))[0]
                     for i in range(len(points))]) if len(nearby) > 1 else np.inf
        # More points always beat a wider spread of fewer points.
        if (len(chosen), score) > (len(best), best_score):
            best, best_score = chosen, score
    return out + best


def normalize_x(config: dict[str, Any], x: np.ndarray) -> np.ndarray:
    lb = lower_bounds(config)
    ub = upper_bounds(config)
    return (x - lb) / np.maximum(ub - lb, 1e-12)


def existing_vectors(config: dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    names = variable_names(config)
    if df.empty:
        return np.empty((0, len(names)))
    present = df.dropna(subset=names)
    if present.empty:
        return np.empty((0, len(names)))
    return present[names].astype(float).to_numpy()


def is_far_enough(config: dict[str, Any], x: np.ndarray, existing: np.ndarray) -> bool:
    if existing.size == 0:
        return True
    distance_limit = float(config["constraints"].get("duplicate_distance_norm", 0.02))
    return float(refinement.active_distances(config, x[None, :], existing)[0]) >= distance_limit


def valid_random_samples(
    config: dict[str, Any],
    baseline: BaselineShape,
    count: int,
    seed: int,
    existing: np.ndarray,
    *,
    predicate: Callable[[np.ndarray], bool] | None = None,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    lb = lower_bounds(config)
    ub = upper_bounds(config)
    out: list[np.ndarray] = []
    attempts = 0
    while len(out) < count and attempts < count * 500:
        attempts += 1
        x = refinement.enforce_fixed(config, lb + rng.random(len(lb)) * (ub - lb))
        if constraint_violations(config, baseline, x):
            continue
        if predicate is not None and not predicate(x):
            continue
        if not is_far_enough(config, x, existing):
            continue
        if out and not is_far_enough(config, x, np.vstack(out)):
            continue
        out.append(x)
    return out


class RbfRidgeEnsemble:
    def __init__(self, config: dict[str, Any], n_models: int = 16, ridge: float = 1e-6, seed: int = 42):
        self.config = config
        self.n_models = n_models
        self.ridge = ridge
        self.seed = seed
        self.models: list[dict[str, np.ndarray]] = []
        self.y_mean: np.ndarray | None = None
        self.y_std: np.ndarray | None = None

    def fit(self, x_raw: np.ndarray, y_raw: np.ndarray, noise_sd: np.ndarray | None = None) -> "RbfRidgeEnsemble":
        # The bootstrap fallback has no per-row noise term: provisional labels
        # (noise_sd > 0) are fitted like accepted ones.
        rng = np.random.default_rng(self.seed)
        x = normalize_x(self.config, x_raw)
        self.y_mean = y_raw.mean(axis=0)
        self.y_std = y_raw.std(axis=0)
        self.y_std[self.y_std < 1e-9] = 1.0
        y = (y_raw - self.y_mean) / self.y_std
        n = len(x)
        center_count = min(max(4, n), 32)
        self.models.clear()
        for _ in range(self.n_models):
            idx = rng.integers(0, n, size=n)
            center_idx = rng.choice(n, size=center_count, replace=n < center_count)
            centers = x[center_idx]
            sigma = float(np.median(pairwise_distances(centers, centers)))
            if not np.isfinite(sigma) or sigma < 1e-6:
                sigma = 0.35
            phi = rbf_features(x[idx], centers, sigma)
            a = phi.T @ phi + self.ridge * np.eye(phi.shape[1])
            b = phi.T @ y[idx]
            weights = np.linalg.solve(a, b)
            self.models.append({"centers": centers, "sigma": np.array([sigma]), "weights": weights})
        return self

    def predict(self, x_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.y_mean is None or self.y_std is None or not self.models:
            raise RuntimeError("Surrogate has not been fitted.")
        x = normalize_x(self.config, x_raw)
        preds = []
        for model in self.models:
            phi = rbf_features(x, model["centers"], float(model["sigma"][0]))
            pred = phi @ model["weights"]
            preds.append(pred * self.y_std + self.y_mean)
        stack = np.stack(preds, axis=0)
        return stack.mean(axis=0), stack.std(axis=0)


class GpKrigingSurrogate:
    """Independent-output Gaussian-process surrogate for EGO/MOEGO sampling."""

    def __init__(self, config: dict[str, Any], seed: int = 42):
        if GaussianProcessRegressor is None:
            raise RuntimeError("scikit-learn is not available.")
        self.config = config
        self.seed = seed
        self.models: list[Any] = []
        self.y_mean: np.ndarray | None = None
        self.y_std: np.ndarray | None = None

    def fit(self, x_raw: np.ndarray, y_raw: np.ndarray, noise_sd: np.ndarray | None = None) -> "GpKrigingSurrogate":
        """``noise_sd`` (rows x objectives, objective units) adds known per-row
        noise on top of the fitted white noise, e.g. for provisional labels."""
        x = normalize_x(self.config, x_raw)
        self.y_mean = y_raw.mean(axis=0)
        self.y_std = y_raw.std(axis=0)
        self.y_std[self.y_std < 1e-9] = 1.0
        y = (y_raw - self.y_mean) / self.y_std
        if noise_sd is not None and np.shape(noise_sd) != y.shape:
            raise ValueError(f'noise_sd must have shape {y.shape}, got {np.shape(noise_sd)}')
        self.models.clear()
        for target_idx in range(y.shape[1]):
            # sklearn's default jitter, plus each row's known variance in standardized units.
            alpha = 1e-10 if noise_sd is None else 1e-10 + (np.asarray(noise_sd, float)[:, target_idx]
                                                           / self.y_std[target_idx]) ** 2
            kernel = (
                ConstantKernel(1.0, (1e-3, 1e3))
                * Matern(length_scale=np.ones(x.shape[1]), length_scale_bounds=(1e-2, 1e2), nu=2.5)
                + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-8, 1e-1))
            )
            model = GaussianProcessRegressor(
                kernel=kernel,
                alpha=alpha,
                normalize_y=False,
                n_restarts_optimizer=3,
                random_state=self.seed + target_idx,
            )
            model.fit(x, y[:, target_idx])
            self.models.append(model)
        return self

    def predict(self, x_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.y_mean is None or self.y_std is None or not self.models:
            raise RuntimeError("Surrogate has not been fitted.")
        x = normalize_x(self.config, x_raw)
        means = []
        stds = []
        for model_idx, model in enumerate(self.models):
            mean, std = model.predict(x, return_std=True)
            means.append(mean * self.y_std[model_idx] + self.y_mean[model_idx])
            stds.append(np.maximum(std * self.y_std[model_idx], 1e-12))
        return np.column_stack(means), np.column_stack(stds)


SURROGATE_MODELS = {
    "gp": "gp", "kriging": "gp", "gaussian_process": "gp",
    "rbf": "rbf_ridge_ensemble", "rbf_ridge_ensemble": "rbf_ridge_ensemble",
}
NO_FALLBACK = "none"


def surrogate_choice(config: dict[str, Any]) -> tuple[str, str]:
    """Canonical (model, fallback_model); unknown names are errors, not silent RBF."""
    settings = config.get("surrogate", {})
    model = str(settings.get("model", "gp")).lower()
    fallback = str(settings.get("fallback_model", "rbf_ridge_ensemble")).lower()
    if model not in SURROGATE_MODELS:
        raise ValueError(f"surrogate.model must be one of {sorted(SURROGATE_MODELS)}, got {model!r}")
    if fallback != NO_FALLBACK and fallback not in SURROGATE_MODELS:
        raise ValueError(f"surrogate.fallback_model must be one of {sorted(SURROGATE_MODELS)} "
                         f"or {NO_FALLBACK!r}, got {fallback!r}")
    return SURROGATE_MODELS[model], fallback if fallback == NO_FALLBACK else SURROGATE_MODELS[fallback]


def _gp_unavailable(x_train: np.ndarray) -> str:
    if GaussianProcessRegressor is None:
        return "scikit-learn is unavailable"
    if len(x_train) < 3:
        return f"GP needs at least 3 samples, got {len(x_train)}"
    return ""


def fit_surrogate(config: dict[str, Any], x_train: np.ndarray, y_train: np.ndarray, seed: int,
                  noise_sd: np.ndarray | None = None) -> Any:
    model, fallback = surrogate_choice(config)
    reason = _gp_unavailable(x_train) if model == "gp" else ""
    if not reason:
        return (GpKrigingSurrogate(config, seed=seed) if model == "gp"
                else RbfRidgeEnsemble(config, seed=seed)).fit(x_train, y_train, noise_sd)
    if fallback == NO_FALLBACK or (fallback == "gp" and _gp_unavailable(x_train)):
        raise RuntimeError(f"Surrogate {model} unavailable ({reason}) and fallback_model={fallback!r} cannot replace it.")
    print(f"[surrogate] {reason}; using fallback_model {fallback}.")
    return (GpKrigingSurrogate(config, seed=seed) if fallback == "gp"
            else RbfRidgeEnsemble(config, seed=seed)).fit(x_train, y_train, noise_sd)


def pairwise_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    diff = a[:, None, :] - b[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2))


def rbf_features(x: np.ndarray, centers: np.ndarray, sigma: float) -> np.ndarray:
    d = pairwise_distances(x, centers)
    phi = np.exp(-(d * d) / (2.0 * sigma * sigma))
    return np.column_stack([np.ones(len(x)), phi])


def objective_tolerances(config: dict[str, Any]) -> np.ndarray:
    pareto_settings = config.get("pareto", {})
    if not bool(pareto_settings.get("use_engineering_tolerance", False)):
        return np.zeros(len(OBJECTIVE_COLUMNS), dtype=float)
    values = pareto_settings.get("tolerances", {})
    return np.array([float(values.get(name, 0.0)) for name in OBJECTIVE_COLUMNS], dtype=float)


def pareto_mask(objectives: np.ndarray, eps: np.ndarray | None = None) -> np.ndarray:
    n = len(objectives)
    mask = np.ones(n, dtype=bool)
    tolerance = np.zeros(objectives.shape[1], dtype=float) if eps is None else np.array(eps, dtype=float)
    for i in range(n):
        if not mask[i]:
            continue
        dominates_i = np.all(objectives >= objectives[i] - tolerance, axis=1) & np.any(
            objectives > objectives[i] + tolerance, axis=1
        )
        dominates_i[i] = False
        if np.any(dominates_i):
            mask[i] = False
    return mask


def non_dominated_sort(objectives: np.ndarray) -> list[list[int]]:
    n = len(objectives)
    dominates = [set() for _ in range(n)]
    dominated_count = np.zeros(n, dtype=int)
    fronts: list[list[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if np.all(objectives[p] >= objectives[q]) and np.any(objectives[p] > objectives[q]):
                dominates[p].add(q)
            elif np.all(objectives[q] >= objectives[p]) and np.any(objectives[q] > objectives[p]):
                dominated_count[p] += 1
        if dominated_count[p] == 0:
            fronts[0].append(p)
    current = 0
    while current < len(fronts) and fronts[current]:
        next_front: list[int] = []
        for p in fronts[current]:
            for q in dominates[p]:
                dominated_count[q] -= 1
                if dominated_count[q] == 0:
                    next_front.append(q)
        current += 1
        if next_front:
            fronts.append(next_front)
    return fronts


def crowding_distance(objectives: np.ndarray, front: list[int]) -> dict[int, float]:
    if not front:
        return {}
    distance = {idx: 0.0 for idx in front}
    values = objectives[front]
    for j in range(values.shape[1]):
        order = np.argsort(values[:, j])
        distance[front[order[0]]] = float("inf")
        distance[front[order[-1]]] = float("inf")
        span = values[order[-1], j] - values[order[0], j]
        if abs(span) < 1e-12:
            continue
        for k in range(1, len(order) - 1):
            distance[front[order[k]]] += float((values[order[k + 1], j] - values[order[k - 1], j]) / span)
    return distance


def nsga2_candidates(
    config: dict[str, Any],
    baseline: BaselineShape,
    surrogate: Any,
    existing: np.ndarray,
    seed: int,
    regions: list[dict[str, Any]] | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lb = lower_bounds(config)
    ub = upper_bounds(config)
    pop_size = int(config["runtime"]["nsga2_pop_size"])
    generations = int(config["runtime"]["nsga2_generations"])
    pop = np.array(refinement.local_samples(config,baseline,pop_size,seed,existing,regions) if regions
                   else valid_random_samples(config, baseline, pop_size, seed, existing))
    if len(pop) < pop_size:
        if not len(pop):
            return np.empty((0, len(lb)))
        pop_size = len(pop)

    for _ in range(generations):
        mean, _ = surrogate.predict(pop)
        fronts = non_dominated_sort(mean)
        rank = np.full(len(pop), 9999, dtype=int)
        crowd = np.zeros(len(pop), dtype=float)
        for r, front in enumerate(fronts):
            rank[front] = r
            cd = crowding_distance(mean, front)
            for idx, value in cd.items():
                crowd[idx] = value

        children = []
        attempts = 0
        while len(children) < pop_size and attempts < pop_size * 100:
            attempts += 1
            p1 = tournament(pop, rank, crowd, rng)
            p2 = tournament(pop, rank, crowd, rng)
            alpha = rng.random(len(lb))
            c1 = alpha * p1 + (1.0 - alpha) * p2
            c2 = alpha * p2 + (1.0 - alpha) * p1
            for child in [c1, c2]:
                mutation = rng.normal(0.0, 0.08, size=len(lb)) * (ub - lb)
                mask = rng.random(len(lb)) < 0.25
                mask[[i for i in range(len(lb)) if i not in refinement.active_indices(config)]] = False
                child = refinement.enforce_fixed(config, np.clip(child + mask * mutation, lb, ub))
                if regions:
                    idx=refinement.active_indices(config)
                    region=min(regions,key=lambda q:np.linalg.norm((child[idx]-q['center'][idx])/(ub-lb)[idx]))
                    child=np.clip(child,region['lower'],region['upper'])
                if not constraint_violations(config, baseline, child):
                    children.append(child)
                if len(children) >= pop_size:
                    break
        if not children:
            break
        combined = np.vstack([pop, np.array(children)])
        combined_mean, _ = surrogate.predict(combined)
        fronts = non_dominated_sort(combined_mean)
        next_pop = []
        for front in fronts:
            if len(next_pop) + len(front) <= pop_size:
                next_pop.extend(front)
            else:
                cd = crowding_distance(combined_mean, front)
                ordered = sorted(front, key=lambda idx: cd.get(idx, 0.0), reverse=True)
                next_pop.extend(ordered[: pop_size - len(next_pop)])
                break
        pop = combined[next_pop]
    return pop


def tournament(pop: np.ndarray, rank: np.ndarray, crowd: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    a, b = rng.integers(0, len(pop), size=2)
    if rank[a] < rank[b]:
        return pop[a]
    if rank[b] < rank[a]:
        return pop[b]
    return pop[a] if crowd[a] >= crowd[b] else pop[b]


def select_acquisition(
    config: dict[str, Any],
    baseline: BaselineShape,
    candidates: np.ndarray,
    candidate_sources: list[str],
    surrogate: Any,
    existing: np.ndarray,
    observed_objectives: np.ndarray,
    count: int,
) -> list[SelectedCandidate]:
    if len(candidates) == 0:
        return []
    if len(candidate_sources) != len(candidates):
        raise ValueError("candidate_sources must have the same length as candidates.")
    mean, std = surrogate.predict(candidates)
    acquisition = expected_hvi(config, observed_objectives, mean, std)
    ehvi = acquisition['scores']
    selected: list[SelectedCandidate] = []
    selected_existing = existing.copy()
    available = np.ones(len(candidates), dtype=bool)
    roles = config.get('refinement', {}).get('candidate_roles', ['ehvi', 'uncertainty', 'diversity'])
    if not roles or set(roles) - {'ehvi','uncertainty','diversity'}:
        raise ValueError('Unknown or empty candidate roles.')
    for rank in range(count):
        role = roles[rank % len(roles)]
        dist = refinement.active_distances(config, candidates, selected_existing)
        if role == 'ehvi':
            score = ehvi
        elif role == 'uncertainty':
            tolerance = np.maximum(objective_tolerances(config), 1e-12)
            score = (std / tolerance).mean(axis=1)
        else:
            score = dist
        for idx in np.argsort(score)[::-1]:
            if not available[idx]:
                continue
            available[idx] = False
            x = candidates[idx]
            if constraint_violations(config, baseline, x) or not is_far_enough(config, x, selected_existing):
                continue
            selected.append(SelectedCandidate(
                x=x, selection_rank=len(selected)+1, selection_source=candidate_sources[idx],
                candidate_role=role, acquisition_score=float(score[idx]), ehvi=float(ehvi[idx]),
                distance_to_existing=float(dist[idx]), pred_mean=mean[idx].copy(), pred_std=std[idx].copy(),
                metadata={**(surrogate.metadata(x) if hasattr(surrogate,'metadata') else {}),
                          'ehvi_samples':acquisition['samples'], 'ehvi_base_samples':acquisition['base_samples'],
                          'ehvi_base_estimate':float(acquisition['base_scores'][idx]),
                          'ehvi_sampling_change':float(acquisition['sampling_change'][idx])}))
            selected_existing = np.vstack([selected_existing, x[None,:]]) if selected_existing.size else x[None,:]
            break

    return selected


def fallback_selections(samples: list[np.ndarray], source: str, start_rank: int = 1) -> list[SelectedCandidate]:
    return [
        SelectedCandidate(x=x, selection_rank=start_rank + idx, selection_source=source, candidate_role="fallback")
        for idx, x in enumerate(samples)
    ]


def build_diagnostic_row(
    config: dict[str, Any],
    *,
    iteration: int,
    selected: SelectedCandidate,
    result: CaseResult,
    pareto_rows_before: int,
    pareto_rows_after: int,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "iteration": iteration,
        "run_id": result.row.get("run_id", ""),
        "status": result.row.get("status", ""),
        "selection_rank": selected.selection_rank,
        "selection_source": selected.selection_source,
        "candidate_role": selected.candidate_role,
        **selected.metadata,
        "acquisition_score": selected.acquisition_score,
        "ehvi": selected.ehvi,
        "distance_to_existing": selected.distance_to_existing,
        "pareto_rows_before": pareto_rows_before,
        "pareto_rows_after": pareto_rows_after,
        "case_dir": result.row.get("case_dir", ""),
        "failure_stage": result.row.get("failure_stage", ""),
        "message": result.row.get("message", ""),
    }
    for idx, objective in enumerate(OBJECTIVE_COLUMNS):
        pred = float(selected.pred_mean[idx]) if selected.pred_mean is not None else np.nan
        std = float(selected.pred_std[idx]) if selected.pred_std is not None else np.nan
        true = float(result.row.get(objective, np.nan))
        row[f"pred_{objective}"] = pred
        row[f"std_{objective}"] = std
        row[f"true_{objective}"] = true
        row[f"prediction_error_{objective}"] = true - pred if np.isfinite(true) and np.isfinite(pred) else np.nan
    return row


def next_case_index(config: dict[str, Any], df: pd.DataFrame) -> int:
    names = []
    if not df.empty and "run_id" in df.columns:
        names.extend(df["run_id"].dropna().astype(str))
    names.extend(case_reservations(output_dir(config)))
    names.extend(entry['run_id'] for entry in pending.load(config)['entries'])
    names.extend(path.name for path in (output_dir(config) / "cases").glob("case_*"))
    # The first numeric token counts, so suffixed names such as
    # ``case_000007_archive`` still block their number from reuse.
    ids = []
    for name in map(str, names):
        if not name.startswith("case_"):
            continue
        try:
            ids.append(int(name.split("_")[1]))
        except ValueError:
            pass
    return max(ids) + 1 if ids else 0


def write_candidate_files(
    config: dict[str, Any],
    baseline: BaselineShape,
    x: np.ndarray,
    run_id: str,
) -> Path:
    case_dir = output_dir(config) / "cases" / run_id
    case_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "variables": vector_to_sample(config, x),
        "geometry": candidate_geometry(config, baseline, x),
        "constraints": config["constraints"],
    }
    candidate_path = case_dir / "candidate.json"
    candidate_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame([vector_to_sample(config, x)]).to_csv(case_dir / "blade_shape_params.csv", index=False)
    return candidate_path


class GeometryScriptOutdated(RuntimeError):
    """The configured geometry script copy predates a parameter the CLI passes."""


class TipClearanceUnavailable(RuntimeError):
    """The tip slip correction is on but this machine cannot build its definitions."""


def script_parameters(text: str) -> set[str]:
    """Lower-case names declared in a PowerShell script's top-level ``param(...)`` block."""
    code = re.sub(r"<#.*?#>", "", text, flags=re.S)
    code = "\n".join(line.split("#", 1)[0] for line in code.splitlines()).lstrip("\ufeff \t\r\n")
    # The script-level param block is the first statement, optionally after [CmdletBinding()].
    code = re.sub(r"^(\[\s*CmdletBinding\s*\([^)]*\)\s*\]\s*)", "", code, flags=re.I)
    match = re.match(r"param\s*\(", code, flags=re.I)
    if not match:
        return set()
    depth, start = 1, match.end()
    for end in range(start, len(code)):
        depth += {"(": 1, ")": -1}.get(code[end], 0)
        if depth == 0:
            return {name.lower() for name in re.findall(r"\$(\w+)", code[start:end])}
    return set()


def check_geometry_script(config: dict[str, Any]) -> None:
    """Refuse a geometry script copy that cannot take -BladeCount before any case starts.

    A missing or unreadable script is left to run_geometry, which records it as
    an environment failure as before. With the tip slip correction on, a
    machine without a Python that can split the mesh (or without the configured
    casing profile) is refused here too, instead of failing every case after
    its geometry has been built.
    """
    problems = tip_clearance.check_prerequisites(config)
    if problems:
        raise TipClearanceUnavailable('Tip clearance slip correction cannot run: ' + '; '.join(problems))
    path = Path(str(config["paths"].get("geometry_script_path") or ""))
    if not path.is_file():
        return
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return
    if "bladecount" not in script_parameters(text):
        raise GeometryScriptOutdated(
            f"{path} does not declare a BladeCount parameter: this script copy is older than the repository. "
            "Copy Run-BladeShapeGeometryMeshing.ps1 from the repository to paths.geometry_script_path. "
            "The script content is part of the physical signature, so records created with the old copy "
            "then stop the run until you accept the change with --accept-input-change; inspect them first.")


def run_geometry(config: dict[str, Any], candidate_path: Path, dry_run: bool = False) -> tuple[bool, str]:
    check_geometry_script(config)
    paths = config["paths"]
    cmd = [
        str(paths["powershell_exe"]),
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(paths["geometry_script_path"]),
        "-CandidateJson",
        str(candidate_path),
        "-WorkingDir",
        str(candidate_path.parent),
        "-CFturboExe",
        str(paths["cfturbo_exe"]),
        "-TurboGridExe",
        str(paths["turbogrid_exe"]),
        "-CftBatchTemplate",
        str(paths["cft_batch_template"]),
        "-BaseCft",
        str(paths["base_cft"]),
        "-TurboGridTemplate",
        # A manual tip layer count goes into a case-local copy of the state, so
        # the signed template and geometry script stay as they are.
        str(tip_clearance.effective_turbogrid_template(
            paths["turbogrid_template"], tip_clearance.TipClearanceSettings.from_config(config).shroud_tip_layers,
            candidate_path.parent)),
    ]
    # The mesh periodicity must match the count CFX uses to scale MassFlow/Power;
    # check_geometry_script has refused script copies without this parameter.
    cmd += ["-BladeCount", str(int(config["runtime"]["n_blades"]))]
    if dry_run:
        cmd.append("-DryRun")
    log_path = candidate_path.parent / ("geometry_dry_run.log" if dry_run else "geometry.log")
    code = interruption.run_logged(cmd, candidate_path.parent, log_path)
    if code != 0:
        return False, f"geometry failed with exit code {code}; see {log_path}"
    return True, "geometry success"


def recover_recorded_case(config: dict[str, Any], baseline: BaselineShape, x: np.ndarray,
                          case_index: int, *, producing_signature: str | None = None,
                          **metadata: Any) -> CaseResult | None:
    """Commit a recorded terminal result without beginning or charging a CFD attempt."""
    run_id = f'case_{case_index:06d}'
    rows = load_training(config).loc[lambda frame: frame.run_id.eq(run_id)]
    if len(rows) > 1:
        raise ValueError('Duplicate recorded run_id; resolve before recovery.')
    if len(rows) and rows.iloc[0]['status'] in {'success', 'failed', 'review'}:
        row = rows.iloc[0]
        if (not np.allclose(row[variable_names(config)].to_numpy(float), x, rtol=0, atol=1e-10)
                or str(row.get(signatures.COLUMN)) not in signatures.compatible(config)
                or any(row.get(key) != metadata[key] for key in ('sample_phase', 'experiment_id', 'design_role') if key in metadata)):
            raise ValueError('Committed row differs from the requested design or experiment.')
        return CaseResult(rows.iloc[0].to_dict(), rows.iloc[0]['status'] == 'success')
    case = output_dir(config) / 'cases' / run_id
    if not case.exists():
        return None
    with output_lock(case):
        state_path = case / 'cfx_state.json'
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        stages = state.get('stages', {})
        failure = interruption.recorded_failure(case)
        if not failure and not (stages.get('solve', {}).get('status') in {'complete', 'review'}
                                and stages.get('post', {}).get('status') == 'complete'):
            return None
        interruption.assert_idle(case)
        attempt_path = case / interruption.ATTEMPT
        if attempt_path.exists():
            attempt = json.loads(attempt_path.read_text())
            if (attempt.get('run_id') != run_id or attempt.get('signature') not in signatures.compatible(config)
                    or not np.allclose(attempt.get('x', []), x, rtol=0, atol=1e-10)):
                raise ValueError('Recorded attempt inputs changed; inspect before recovery.')
            producing_signature = attempt['signature']
        elif len(rows):
            producing_signature = str(rows.iloc[0].get(signatures.COLUMN))
        if producing_signature is not None and producing_signature not in signatures.compatible(config):
            raise ValueError('Recorded producing signature is incompatible; inspect before recovery.')
        candidate = case / 'candidate.json'
        if candidate.exists():
            stored = json.loads(candidate.read_text())
            if (stored.get('run_id') != run_id or not np.allclose(
                    [stored['variables'][n] for n in variable_names(config)], x, rtol=0, atol=1e-10)
                    or stored.get('geometry') != candidate_geometry(config, baseline, x)):
                raise ValueError('Recorded candidate differs from the tracked design.')
        result = _evaluate_true_cfd(config, baseline, x, case_index, recover_only=True,
                                    producing_signature=producing_signature, **metadata)
        if result is not None and attempt_path.exists():
            interruption.finish_case(case, 'complete')
        return result


def evaluate_true_cfd(config: dict[str, Any], baseline: BaselineShape, x: np.ndarray,
                      case_index: int, **metadata: Any) -> CaseResult:
    """Only explicit operator cancellation makes the same case retryable."""
    signatures.ensure_pinned(config)
    run_id = f'case_{case_index:06d}'
    case = output_dir(config) / 'cases' / run_id
    with output_lock(case):
        recovered = recover_recorded_case(config, baseline, x, case_index, **metadata)
        if recovered is not None:
            return recovered
        interruption.check_run_stop()
        interruption.begin_case(case, run_id, signatures.remember(config), x.tolist(),
                                accepted=signatures.compatible(config),
                                unchanged_signatures=signatures.unchanged_signatures(config))
        try:
            interruption.check_stop(case)
            result = _evaluate_true_cfd(config, baseline, x, case_index, **metadata)
            interruption.finish_case(case, 'complete')
            return result
        except KeyboardInterrupt:
            if interruption.completed_result_available(case) or interruption.recorded_failure(case):
                # Persist terminal precedence even if another interrupt prevents CSV repair.
                interruption.finish_case(case, 'complete')
            recovered = recover_recorded_case(config, baseline, x, case_index, **metadata)
            if recovered is not None:
                # A committed terminal row or verified result outranks a late stop.
                interruption.finish_case(case, 'complete')
                raise
            attempt = json.loads((case / interruption.ATTEMPT).read_text())
            interruption.request_stop(attempt['owner'], 'operator interrupt')
            interruption.finish_case(case, 'interrupted')
            row = {**vector_to_sample(config, x), **{k: np.nan for k in RESULT_COLUMNS}, **metadata,
                   'run_id': run_id, 'case_dir': str(case), 'status': 'interrupted',
                   'failure_stage': 'interrupted', 'message': 'Operator stopped this attempt; --resume will recompute it.'}
            append_row(config, row)
            raise


def geometry_receipt_signature(config: dict[str, Any], x: np.ndarray,
                               candidate_path: Path, *, legacy: bool = False) -> str:
    inputs = ({'physical': signatures.legacy_physical_signature(config)} if legacy else
              {'geometry': signatures.geometry_signature(config)})
    return refinement.digest({**inputs, 'x': x.tolist(), 'candidate': file_identity(candidate_path)})


def _evaluate_true_cfd(
    config: dict[str, Any],
    baseline: BaselineShape,
    x: np.ndarray,
    case_index: int,
    *,
    sample_phase: str,
    doe_index: int | float = np.nan,
    al_iteration: int | float = np.nan,
    batch_index: int | float = np.nan,
    selection_rank: int | float = np.nan,
    selection_source: str = "",
    experiment_id: str = "",
    design_role: str = "",
    recover_only: bool = False,
    producing_signature: str | None = None,
) -> CaseResult | None:
    signatures.ensure_pinned(config)
    input_signature = signatures.remember(config)
    run_id = f"case_{case_index:06d}"
    sample = vector_to_sample(config, x)
    row: dict[str, Any] = {**sample, **{col: np.nan for col in RESULT_COLUMNS}}
    row.update(
        {
            "sample_phase": sample_phase,
            "doe_index": doe_index,
            "al_iteration": al_iteration,
            "batch_index": batch_index,
            "selection_rank": selection_rank,
            "selection_source": selection_source,
            "experiment_id": experiment_id,
            "design_role": design_role,
            "status": "failed",
            "failure_stage": "",
            "message": "",
            "case_dir": "",
            "run_id": run_id,
            # Recovery retains the producing inputs; current inputs are checked separately below.
            signatures.COLUMN: producing_signature or input_signature,
        }
    )

    if recover_only:
        failure = interruption.recorded_failure(output_dir(config) / 'cases' / run_id)
        if failure:
            row.update(failure_stage=failure[0], message=failure[1], case_dir=str(output_dir(config) / 'cases' / run_id))
            append_row(config, row)
            return CaseResult(row, False)

    violations = constraint_violations(config, baseline, x)
    if violations:
        if recover_only:
            raise ValueError('Recorded design no longer passes the current geometry rules.')
        row["failure_stage"] = "geometry_rules"
        row["message"] = ";".join(violations)
        append_row(config, row)
        return CaseResult(row, False)

    case_dir = output_dir(config) / 'cases' / run_id
    candidate_path = case_dir / 'candidate.json'
    if candidate_path.exists():
        previous = json.loads(candidate_path.read_text())
        if not np.allclose([previous['variables'][n] for n in variable_names(config)],x,rtol=0,atol=1e-10):
            raise ValueError('Refusing to overwrite a different existing candidate.')
        if previous.get('run_id') != run_id or previous.get('geometry') != candidate_geometry(config,baseline,x):
            raise ValueError('Existing candidate geometry does not match its parameter vector and baseline.')
    else:
        if recover_only:
            raise ValueError('Recorded candidate is missing; completed evidence cannot be recovered.')
        candidate_path = write_candidate_files(config, baseline, x, run_id)
    row['case_dir'] = str(case_dir)
    receipt_path = case_dir / 'geometry_state.json'
    # Only inputs that shape the mesh: an accepted change of, e.g., the CFturbo
    # template must not reuse a mesh made from the old one.
    signature = geometry_receipt_signature(config, x, candidate_path)
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else None
    if receipt is not None:
        # receipts written before 2026-10 signed the whole old-formula physical signature
        legacy = geometry_receipt_signature(config, x, candidate_path, legacy=True)
        if receipt.get('signature') not in {signature, legacy} or receipt.get('status') != 'complete' or receipt.get('mesh') != file_identity(case_dir/'Impeller_Mesh.gtm'):
            if recover_only:
                raise ValueError('Geometry completion evidence changed or is incomplete.')
            row.update(failure_stage='geometry',message='Geometry receipt is incomplete or inputs/mesh changed. Inspect this case.')
            append_row(config,row)
            return CaseResult(row,False)
    else:
        if recover_only:
            raise ValueError('Geometry completion receipt is missing.')
        if (case_dir/'cfx_state.json').exists() or (case_dir/'CFX_Results.txt').exists() or list(case_dir.glob('*.res')):
            row.update(failure_stage='geometry',message='Unverified legacy geometry/CFX artifacts; no geometry completion receipt.')
            append_row(config,row)
            return CaseResult(row,False)
        check_geometry_script(config)
        atomic_json(receipt_path,{'signature':signature,'status':'running'})
        try:
            ok,msg = run_geometry(config,candidate_path,dry_run=False)
        except OSError as exc:
            ok,msg=False,str(exc)
            row['failure_stage']='environment'
            (case_dir/'environment.log').write_text(msg,encoding='utf-8')
        if not ok:
            row['failure_stage']=row['failure_stage'] or 'geometry'
            row['message']=msg
            atomic_json(receipt_path,{'signature':signature,'status':'failed','message':msg})
            append_row(config,row)
            return CaseResult(row,False)
        mesh = file_identity(case_dir/'Impeller_Mesh.gtm')
        if mesh is None:
            row.update(failure_stage='mesh',message='Geometry layer returned success without a mesh.')
            atomic_json(receipt_path,{'signature':signature,'status':'failed','message':row['message']})
            append_row(config,row)
            return CaseResult(row,False)
        atomic_json(receipt_path,{'signature':signature,'status':'complete','mesh':mesh})

    try:
        if recover_only:
            from blade_shape_cfx_runner import recover_cfx_result
        cfx = (recover_cfx_result if recover_only else run_cfx_pipeline)(
            candidate_path.parent, run_id, **pipeline_options(config))
    except OSError as exc:
        if recover_only:
            raise ValueError(f'Cannot verify completed CFX evidence: {exc}') from exc
        row['failure_stage'] = 'environment'
        row['message'] = str(exc)
        (candidate_path.parent / 'environment.log').write_text(str(exc), encoding='utf-8')
        append_row(config, row)
        return CaseResult(row, False)
    if cfx is None:
        return None
    review = getattr(cfx, 'review', False)  # stand-ins for CfxResult may omit it
    if not cfx.success and not review:
        if recover_only:
            raise ValueError(f'Completed CFX evidence could not be verified: {cfx.message}')
        row["failure_stage"] = cfx.failure_stage or "cfx"
        row["message"] = cfx.message
        append_row(config, row)
        return CaseResult(row, False)

    for col in RESULT_COLUMNS:
        row[col] = float(cfx.metrics.get(col, np.nan))
    if not np.isfinite([row[o] for o in OBJECTIVE_COLUMNS]).all():
        row['failure_stage'] = 'post'
        row['message'] = 'Non-finite objective returned by CFX-Post.'
        append_row(config, row)
        return CaseResult(row, False)
    if signatures.physical_signature(config) != input_signature:
        row['failure_stage'] = 'environment'
        row['message'] = ('Physical inputs changed on disk during this evaluation (template, geometry script or '
                          'CFX installation); the result is not recorded as a label. Inspect this case.')
        append_row(config, row)
        return CaseResult(row, False)
    # A review row carries real metrics; it reaches the Pareto fronts only after a
    # person accepts it. Evidence within cfx_review.auto_accept_rms was accepted
    # by that policy when the solve was classified, and the row says so.
    auto = bool(review and getattr(cfx, 'auto_accepted', False))
    row["status"] = "review" if review and not auto else "success"
    row["failure_stage"] = ""
    row["message"] = cfx.message
    if auto:
        row.update(review_decision='auto_accepted', review_reason='cfx_review.auto_accept_rms')
    append_row(config, row)
    return CaseResult(row, not review or auto)


def run_loop(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    check_geometry_script(config)
    with output_lock(output_dir(config)):
        _run_loop(args, config)


def _run_loop(args: argparse.Namespace, config: dict[str, Any]) -> None:
    runtime = config['runtime']
    for name in ['initial_samples', 'iterations', 'batch_size', 'max_new_cfd', 'seed']:
        value = getattr(args, name, None)
        if value is not None:
            runtime[name] = int(value)
    if runtime['max_new_cfd'] < 0 or runtime['batch_size'] < 1 or runtime['iterations'] < 0:
        raise ValueError('Invalid run budget or batch size.')
    out = output_dir(config)
    out.mkdir(parents=True, exist_ok=True)
    df = load_training(config)
    if not args.resume and (not df.empty or pending.load(config)['entries']):
        raise SystemExit('Existing training/pending data found. Use --resume.')
    pending.check_orphans(config, df)
    try:
        signatures.check(config, signatures.merge(signatures.training_records(config, df), pending.records(config)),
                         getattr(args, 'accept_input_change', None))
    except signatures.InputsChanged:
        # Leave fronts on disk that hold only current-input rows, even when stopping here.
        write_pareto(config, df)
        raise
    signatures.pin(config)
    baseline = extract_baseline(config)
    seed, max_new = int(runtime['seed']), int(runtime['max_new_cfd'])
    recovered = pending.run(config, baseline, max_new)
    used_new, failures, summary = recovered['new_attempts'], recovered['failures'], recovered['summary']
    df = load_training(config)
    if len(df) < runtime['initial_samples'] and used_new < max_new:
        needed = min(runtime['initial_samples']-len(df), max_new-used_new)
        existing = existing_vectors(config, df)
        initial = doe_samples(config, baseline, needed, seed, existing)
        if initial:
            existing = np.vstack([existing, np.array(initial)]) if existing.size else np.array(initial)
        if len(initial) < needed:
            cap = doe_settings(config)['max_shroud_front_raise_deg']
            predicate = None if cap is None else lambda x: shroud_front_raise_deg(config, baseline, x) <= cap + 1e-9
            initial.extend(valid_random_samples(config, baseline, needed-len(initial),
                                                stream_seed(seed, 'doe_fallback'), existing, predicate=predicate))
            if cap is not None and len(initial) < needed:
                raise RuntimeError(f'Only {len(initial)} of {needed} DOE points satisfy the configured constraints '
                                   f'and max_shroud_front_raise_deg={cap}; no new DOE points were queued.')
        candidates = fallback_selections(initial, 'doe')
        index = next_case_index(config,df)
        pending.enqueue(config,candidates,[{'sample_phase':'doe','doe_index':index+i} for i in range(len(candidates))])
        result=pending.run(config,baseline,max_new-used_new)
        used_new+=result['new_attempts'];failures+=result['failures'];summary.extend(result['summary'])
    df=load_training(config)
    iterations=pd.to_numeric(df.loc[df.sample_phase.eq('active_learning'),'al_iteration'],errors='coerce')
    first=int(iterations.max())+1 if iterations.notna().any() else 0
    for iteration in range(first,first+runtime['iterations']):
        if used_new>=max_new:break
        df=load_training(config)
        success,_=refinement.training_partition(config,df)
        existing=existing_vectors(config,df)
        batch=min(runtime['batch_size'],max_new-used_new)
        if len(success)>=4:
            reference=refinement.hv_reference(config,df)
            config['_ehvi_reference']=reference.tolist()
            diagnostics=pd.read_csv(diagnostics_csv_path(config)) if diagnostics_csv_path(config).exists() else pd.DataFrame()
            surrogate=refinement.ConditionalSurrogate(config,success,fit_surrogate,stream_seed(seed,'surrogate',iteration),diagnostics)
            regions=refinement.local_regions(config,df)
            nsga=nsga2_candidates(config,baseline,surrogate,existing,stream_seed(seed,'nsga2',iteration),regions=regions)
            pool,sources=refinement.candidate_pool(config,baseline,df,stream_seed(seed,'candidate_pool',iteration),regions)
            candidates=np.vstack([nsga,pool]) if len(pool) else nsga
            selected=select_acquisition(config,baseline,candidates,['nsga_local' if regions else 'nsga']*len(nsga)+sources,
                                          surrogate,existing,success[OBJECTIVE_COLUMNS].to_numpy(float),batch)
            if len(selected)<batch:
                extra=valid_random_samples(config,baseline,batch-len(selected),stream_seed(seed,'fallback_random',iteration),existing)
                selected.extend(fallback_selections(extra,'fallback_random',len(selected)+1))
        else:
            selected=fallback_selections(valid_random_samples(config,baseline,batch,stream_seed(seed,'fallback_random',iteration),existing),'fallback_random')
        if not selected:
            raise RuntimeError('No feasible candidates could be generated; no CFD was started.')
        if len(success)>=4:
            for item in selected:
                item.metadata.update(local_region_count=len(regions),local_radius_norm=regions[0]['radius_norm'] if regions else 0.)
        arguments=[{'sample_phase':'active_learning','al_iteration':iteration,'batch_index':c.selection_rank,
                    'selection_rank':c.selection_rank,'selection_source':c.selection_source} for c in selected]
        pending.enqueue(config,selected,arguments)
        result=pending.run(config,baseline,max_new-used_new)
        used_new+=result['new_attempts'];failures+=result['failures'];summary.extend(result['summary'])
    write_iteration_summary(config,summary)
    final=load_training(config)
    front=write_pareto(config,final)
    reviews=final.loc[final.status.eq('review'),'run_id'].astype(str).tolist()
    print(f'Done. New CFD attempts: {used_new}. Failed outcomes: {failures}. Awaiting review: {len(reviews)}. '
          f'Pareto rows: {len(front)}. Output: {out}')
    if reviews:
        use = ('provisional training labels' if 'review' in refinement.label_statuses(config)
               else 'not training labels yet')
        print(f"Awaiting manual review ({use}; never in the Pareto fronts until accepted): {', '.join(reviews)}. "
              "Inspect each case, then run: review --run-id <case> --accept \"reason\" | --reject \"reason\"")
    if failures:
        raise SystemExit(1)


def write_candidate_command(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    baseline = extract_baseline(config)
    seed = int(args.seed if args.seed is not None else config["runtime"]["seed"])
    count = max(1, int(args.index) + 1)
    samples = lhs_samples(config, count, seed)
    x = samples[int(args.index)]
    if constraint_violations(config, baseline, x):
        alternatives = valid_random_samples(config, baseline, 1, stream_seed(seed, 'write_candidate', int(args.index)),
                                            np.empty((0, len(x))))
        if not alternatives:
            raise SystemExit("Could not generate a valid candidate.")
        x = alternatives[0]
    run_id = f"dry_candidate_{int(args.index):03d}"
    candidate_path = write_candidate_files(config, baseline, x, run_id)
    if args.dry_run and not args.offline:
        ok, msg = run_geometry(config, candidate_path, dry_run=True)
        if not ok:
            raise SystemExit(msg)
    if args.offline:
        print('OFFLINE: Python candidate/geometry rules only; CFturbo XML and external programs not validated.')
    print(candidate_path)


def refinement_command(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if args.command == 'diagnose':
        frame = load_training(config)
        history, local = refinement.training_partition(config, frame)
        other_inputs = int((~signatures.evidence_mask(config, frame)).sum())
        report = history.copy()
        report['inactive_distance_norm'] = refinement.slice_distance(config, report[variable_names(config)].to_numpy())
        report['on_current_slice'] = refinement.same_slice_mask(config, report[variable_names(config)].to_numpy())
        output_dir(config).mkdir(parents=True, exist_ok=True)
        report.to_csv(output_dir(config) / 'training_slice_audit.csv', index=False)
        print(json.dumps({'history_successes':len(history), 'same_slice_successes':len(local),
                          'provisional_review_labels':int(history.status.ne('success').sum()),
                          'rows_from_other_inputs':other_inputs,
                          'gate':refinement.write_diagnostics(config)}, indent=2))
    elif args.command == 'write-boundary-plan':
        plan = refinement.write_boundary_plan(config, args.center_run_id, Path(args.plan))
        print(json.dumps({'plan':args.plan, 'plan_id':plan['plan_id'], 'points':len(plan['points']), 'stages':plan['stages']}, indent=2))
    else:
        result = refinement.run_boundary(config, Path(args.plan), args.stage, args.max_new_cfd, args.resume,
                                         args.accept_input_change)
        print(json.dumps(result, indent=2))
        if result['stage_status'] == 'failed':
            raise SystemExit(1)
        if result['stage_status'] == 'awaiting_review':
            waiting = [p['run_id'] for p in result['points'].values() if p.get('status') == 'review']
            print(f"Stage paused: {', '.join(waiting)} awaiting manual review. Accept to continue the stage "
                  "(review --run-id <case> --accept \"reason\"); a rejection fails it.")
            raise SystemExit(REVIEW_EXIT)


def review_command(args: argparse.Namespace) -> None:
    import blade_shape_review as review
    config = load_config(args.config)
    if args.run_id is None:
        if args.accept or args.reject:
            raise SystemExit('review: --accept/--reject need --run-id')
        print(json.dumps(review.awaiting(config), indent=2, ensure_ascii=False))
        return
    if not (args.accept or args.reject):
        raise SystemExit('review: give --accept "reason" or --reject "reason"')
    record = review.decide(config, args.run_id, 'accepted' if args.accept else 'rejected', args.accept or args.reject)
    print(json.dumps(record, indent=2, ensure_ascii=False))


def recovery_command(args: argparse.Namespace) -> None:
    import blade_shape_recovery as recovery
    config = load_config(args.config)
    if args.command == 'retry-interrupted':
        result = recovery.retry_interrupted(config, args.run_id, args.reason)
    elif args.apply_plan:
        if args.run_id or args.plan or not args.reason:
            raise SystemExit('Use reassess --apply-plan FILE --reason REASON.')
        result = recovery.apply_plan(config, json.loads(Path(args.apply_plan).read_text()), args.reason)
    else:
        if not args.run_id or not args.plan or args.reason:
            raise SystemExit('Use reassess --run-id CASE --plan FILE (read-only source inspection).')
        result = recovery.make_plan(config, args.run_id)
        destination = Path(args.plan)
        if destination.exists() or destination.resolve().is_relative_to((output_dir(config)/'cases').resolve()):
            raise ValueError('Choose a new plan file outside cases/; existing files are never overwritten.')
        atomic_json(destination, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


#: Exit status of a boundary stage paused for manual review (1 is a failed stage).
REVIEW_EXIT = 3


ACCEPT_HELP = ("Declare that records produced under other physical inputs stay valid under the current "
               "inputs; the reason is recorded in input_signatures.json.")


def _reason(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("a reason is required")
    return value.strip()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Blade-shape active learning with real CFD feedback.")
    parser.add_argument("--config", default="blade_shape_config.json")
    sub = parser.add_subparsers(dest="command")
    # Sub-parser defaults overwrite a value parsed before the sub-command, so a
    # leading ``--config other.json run`` used to fall back silently to the
    # default file. SUPPRESS keeps the top-level value unless repeated here.
    config_default = argparse.SUPPRESS

    run = sub.add_parser("run", help="Run the active-learning CFD loop.")
    run.add_argument("--config", default=config_default)
    run.add_argument("--initial-samples", type=int)
    run.add_argument("--iterations", type=int)
    run.add_argument("--batch-size", type=int)
    run.add_argument("--max-new-cfd", type=int)
    run.add_argument("--seed", type=int)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--accept-input-change", type=_reason, metavar="REASON", help=ACCEPT_HELP)
    run.set_defaults(func=run_loop)

    wc = sub.add_parser("write-candidate", help="Write one candidate JSON and optionally dry-run XML generation.")
    wc.add_argument("--config", default=config_default)
    wc.add_argument("--index", type=int, default=0)
    wc.add_argument("--seed", type=int)
    wc.add_argument("--dry-run", action="store_true")
    wc.add_argument("--offline", action="store_true", help="Validate Python candidate rules only; skip PowerShell.")
    wc.set_defaults(func=write_candidate_command)
    for name in ['diagnose', 'write-boundary-plan', 'run-boundary']:
        command = sub.add_parser(name)
        command.add_argument('--config', default=config_default)
        if name != 'diagnose':
            command.add_argument('--plan', required=True)
        if name == 'write-boundary-plan':
            command.add_argument('--center-run-id', required=True)
        if name == 'run-boundary':
            command.add_argument('--stage', choices=['singles','pairs','extension'], required=True)
            command.add_argument('--max-new-cfd', type=int, required=True)
            command.add_argument('--resume', action='store_true')
            command.add_argument('--accept-input-change', type=_reason, metavar='REASON', help=ACCEPT_HELP)
        command.set_defaults(func=refinement_command)

    review = sub.add_parser("review", help="List results awaiting manual review, or accept/reject one of them.")
    review.add_argument("--config", default=config_default)
    review.add_argument("--run-id", help="The result to decide on; omit to list results awaiting review.")
    decision = review.add_mutually_exclusive_group()
    decision.add_argument("--accept", type=_reason, metavar="REASON",
                          help="Accept it as a result (Pareto fronts and accepted training); the reason is "
                               "recorded in review_decisions.json.")
    decision.add_argument("--reject", type=_reason, metavar="REASON", help="Reject it; it is recorded as failed.")
    review.set_defaults(func=review_command)
    retry = sub.add_parser('retry-interrupted', help='Confirm an old stopped case for recomputation on --resume.')
    retry.add_argument('--config', default=config_default)
    retry.add_argument('--run-id', required=True)
    retry.add_argument('--reason', required=True, type=_reason)
    retry.set_defaults(func=recovery_command)
    reassess = sub.add_parser('reassess', help='Plan/apply a verified policy reassessment; never runs a solver.')
    reassess.add_argument('--config', default=config_default)
    reassess.add_argument('--run-id')
    reassess.add_argument('--plan')
    reassess.add_argument('--apply-plan')
    reassess.add_argument('--reason', type=_reason)
    reassess.set_defaults(func=recovery_command)
    return parser


def main() -> None:
    parser = build_parser()
    argv = sys.argv[1:]
    args = parser.parse_args(argv)
    if args.command is None:
        # Keep any top-level options (notably --config) when defaulting to run.
        args = parser.parse_args([*argv, "run"])
    config = load_config(args.config)
    with output_lock(output_dir(config)):
        args.func(args)


if __name__ == "__main__":
    main()
