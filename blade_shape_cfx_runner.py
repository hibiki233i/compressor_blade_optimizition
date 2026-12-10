from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from blade_shape_runtime import atomic_json, digest, file_identity, output_lock
from blade_shape_signature import solver_identity
from blade_shape_convergence import ConvergencePolicy, ReviewPolicy, assess_out, convergence_ccl, review_evidence
from blade_shape_interrupt import run_logged
import blade_shape_tip_clearance as tipband


CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
#: Release whose command syntax the generated CFX-Pre/CFD-Post files use and were run with.
COMMAND_FILE_VERSION = "25.1"


def ansys_release(version: str) -> tuple[int, int]:
    """``251``, ``v251`` or ``25.1`` -> ``(25, 1)`` (the AWP_ROOT<ver> spelling included)."""
    text = str(version).strip().lower().removeprefix("v")
    major, dot, minor = text.partition(".")
    if not dot:
        major, minor = text[:-1], text[-1:]
    if not (major.isdigit() and minor.isdigit() and len(minor) == 1):
        raise ValueError(f"Unrecognised ANSYS version {version!r}; expected e.g. 251 or 25.1")
    return int(major), int(minor)


def command_file_version(ansys_version: str | None = None) -> str:
    """Version for the ``COMMAND FILE:`` header of generated session files.

    The header declares which release's syntax the file is written in; a newer
    release replays an older-version file with its backward-compatibility
    handling. It therefore names the release these commands were verified with,
    not the installed one. An installation older than that is refused because it
    cannot be assumed to read the newer syntax. ``None`` means "unknown".
    """
    if ansys_version not in (None, "") and ansys_release(ansys_version) < ansys_release(COMMAND_FILE_VERSION):
        raise ValueError(f"ANSYS {ansys_version} is older than the {COMMAND_FILE_VERSION} command syntax "
                         "these scripts were written for; verify them on that release first.")
    return COMMAND_FILE_VERSION


@dataclass
class CfxResult:
    success: bool
    metrics: dict[str, float]
    message: str
    failure_stage: str = ""
    #: Post ran and ``metrics`` are real, but the residuals need a person's decision.
    review: bool = False
    #: A review result whose recorded evidence met ``cfx_review.auto_accept_rms``;
    #: the caller decides whether that policy applies (reassessment ignores it).
    auto_accepted: bool = False


def _cfx_path(path: str | Path) -> str:
    return str(path).replace("\\", "/")


def _run_logged(cmd: list[str], cwd: Path, log_path: Path) -> int:
    return run_logged(cmd, cwd, log_path)


def _parse_results(output_txt: Path, n_blades: int) -> dict[str, float]:
    values = output_txt.read_text(encoding="utf-8", errors="ignore").strip().split(",")
    if len(values) < 5:
        raise ValueError(f"Expected at least 5 comma-separated CFX values, got {len(values)}")
    metrics = {
        "Efficiency": float(values[0]),
        "PressureRatio": float(values[1]),
        "Power": float(values[2]) * n_blades,
        "MassFlow": float(values[3]) * n_blades,
        "totalpressureratio": float(values[4]),
    }
    if not all(math.isfinite(v) for v in metrics.values()):
        raise ValueError("CFX-Post returned non-finite values.")
    return metrics


def write_cfx_pre_inputs(
    working_dir: str | Path,
    *,
    p_out_pa: float,
    template_cfx: str | Path,
    ansys_version: str | None = None,
    def_name: str = "Impeller.def",
) -> dict[str, Path]:
    """``def_name``: the tip correction lets CFX-Pre write a base definition it then rebinds."""
    work = Path(working_dir)
    work.mkdir(parents=True, exist_ok=True)
    gtm_file = work / "Impeller_Mesh.gtm"
    def_file = work / def_name
    pre_script = work / "Update_Mesh.pre"
    ccl_file = work / "update_bc.ccl"

    ccl_file.write_text(
        "\n".join(
            [
                "LIBRARY:",
                "  CEL:",
                "    EXPRESSIONS:",
                f"      MyBackPressure = {p_out_pa} [Pa]",
                "    END",
                "  END",
                "END",
                "",
            ]
        ),
        encoding="utf-8",
    )

    pre_script.write_text(
        f"""COMMAND FILE:
  CFX Pre Version = {command_file_version(ansys_version)}
END
>load filename={_cfx_path(template_cfx)}
>update
>gtmImport filename={_cfx_path(gtm_file)}, type=GTM, \
units=m, nameStrategy=Assembly
>update
>writeCaseFile filename={_cfx_path(def_file)}, operation=\
write def file
>update
>quit
""",
        encoding="utf-8",
    )
    return {
        "gtm_file": gtm_file,
        "def_file": def_file,
        "pre_script": pre_script,
        "ccl_file": ccl_file,
    }


def pipeline_options(config: dict) -> dict:
    """Keyword arguments of run_cfx_pipeline / recover_cfx_result for this config.

    Every caller that runs or verifies a case uses this, so a recovery checks a
    receipt against exactly the inputs the run recorded (tip correction included).
    """
    runtime, paths = config['runtime'], config['paths']
    return dict(p_out_pa=float(runtime['p_out_pa']), cfx_bin_dir=paths['cfx_bin_dir'],
                template_cfx=paths['template_cfx'], template_cse=paths['template_cse'],
                cores=int(runtime['cfx_cores']), n_blades=int(runtime['n_blades']),
                convergence=ConvergencePolicy.from_config(config), review=ReviewPolicy.from_config(config),
                tip_clearance=tipband.correction_for(config))


def run_cfx_pipeline(
    working_dir: str | Path, run_id: str, *, p_out_pa: float,
    cfx_bin_dir: str | Path, template_cfx: str | Path, template_cse: str | Path,
    cores: int = 8, n_blades: int = 10,
    convergence: ConvergencePolicy | None = None,
    review: ReviewPolicy | None = None,
    tip_clearance: tipband.TipCorrection | None = None,
) -> CfxResult:
    """``review`` None keeps the strict criterion: nothing is offered for review.

    ``tip_clearance`` (None: the template as it is) rebinds the CFX-Pre
    definition to the Shroud_TipBand split with the tip slip correction.
    """
    with output_lock(working_dir):
        return _run_cfx_pipeline(working_dir, run_id, p_out_pa=p_out_pa,
                                 cfx_bin_dir=cfx_bin_dir, template_cfx=template_cfx,
                                 template_cse=template_cse, cores=cores, n_blades=n_blades,
                                 convergence=convergence or ConvergencePolicy(),
                                 review=review or ReviewPolicy(max_equations_above_target=0),
                                 tip_clearance=tip_clearance)


def _review_message(solve: dict) -> str:
    review = solve['review']
    above = ', '.join(f'{name} {value:.2g}' for name, value in sorted(review['equations_above_target'].items()))
    if review.get('auto_accepted'):
        return (f"Accepted by residual policy: RMS above {review['rms_target']:g} on {above}, every equation "
                f"within auto_accept_rms {review['auto_accept_rms']:g}")
    return (f"Awaiting manual review: RMS above {review['rms_target']:g} on {above} "
            f"(each within {review['rms_limit']:g}); not in the Pareto front until accepted")


def _outcome(solve: dict, metrics: dict[str, float], message: str) -> CfxResult:
    if solve.get('status') == 'review':
        # The classification recorded at solve time stands, auto-acceptance included.
        return CfxResult(False, metrics, _review_message(solve), 'review', review=True,
                         auto_accepted=bool(solve['review'].get('auto_accepted')))
    return CfxResult(True, metrics, message)


def final_solve_recorded(state: dict) -> bool:
    """The selected evidence must belong to the last actual solver invocation."""
    stages = state.get('stages', {})
    solve = stages.get('solve', {})
    if any(not isinstance(solve.get(key), str) or not solve[key] or Path(solve[key]).name != solve[key]
           for key in ('result_file', 'out_file')):
        return False
    restart = stages.get('solve_restart')
    if state.get('restart') or restart is not None:
        if not restart or restart.get('status') not in {'returned', 'complete', 'review'} or restart.get('exit_code') != 0:
            return False
    attempts = state.get('solve_attempts', [])
    if attempts:
        final_attempt = 1 if state.get('restart') or restart is not None else 0
        return attempts[-1].get('attempt') == final_attempt and all(solve.get(key) and solve.get(key) == attempts[-1].get(key)
                   for key in ('result_file', 'result_identity', 'out_file', 'out_identity'))
    return not state.get('restart') and restart is None


def recover_cfx_result(working_dir: str | Path, run_id: str, **kwargs) -> CfxResult | None:
    """Verify recorded results without starting tools or changing stage receipts."""
    if not (Path(working_dir) / 'cfx_state.json').exists():
        return None
    with output_lock(working_dir):
        return _run_cfx_pipeline(working_dir, run_id, **kwargs, recover_only=True)


def _run_cfx_pipeline(
    working_dir: str | Path, run_id: str, *, p_out_pa: float,
    cfx_bin_dir: str | Path, template_cfx: str | Path, template_cse: str | Path,
    cores: int, n_blades: int, convergence: ConvergencePolicy, review: ReviewPolicy,
    recover_only: bool = False, tip_clearance: tipband.TipCorrection | None = None,
) -> CfxResult | None:
    """Accept only results linked to a recorded, successful Solve and matching inputs.

    Final RMS acceptance is mandatory; conservation and mesh checks remain separate.
    Only a normally exhausted first solve may receive one bounded continuation. A
    continuation that exhausts its budget close to the target (``review``) is
    post-processed and handed to a person instead of being discarded.
    """
    work = Path(working_dir)
    mesh, definition = work / 'Impeller_Mesh.gtm', work / 'Impeller.def'
    output, receipt = work / 'CFX_Results.txt', work / 'cfx_state.json'
    mesh_id = file_identity(mesh)
    if not mesh_id:
        return CfxResult(False, {}, f'Mesh missing: {mesh}', 'mesh')
    inputs = {'run_id': run_id, 'mesh': mesh_id,
              'candidate': file_identity(work / 'candidate.json'),
              'template_cfx': file_identity(template_cfx), 'template_cse': file_identity(template_cse),
              'p_out_pa': p_out_pa, 'n_blades': n_blades, 'convergence': convergence.to_dict(),
              'solver': solver_identity(cfx_bin_dir)}
    # Signed only when on, so receipts of uncorrected cases keep their identity.
    if tip_clearance is not None:
        inputs['tip_clearance'] = tip_clearance.receipt_inputs()
    # Core count and install location do not change the answer; they are recorded, not signed.
    environment = {'cores': cores, 'cfx_bin_dir': str(cfx_bin_dir)}
    if inputs['template_cfx'] is None or inputs['template_cse'] is None:
        return CfxResult(False, {}, 'CFX templates are missing; cannot verify result identity.', 'environment')
    state = json.loads(receipt.read_text()) if receipt.exists() else None
    recorded = dict(state.get('inputs', {})) if state is not None else {}
    if 'solver' not in recorded and recorded.get('cfx_bin_dir') == str(cfx_bin_dir):
        # Receipts written before 2026-10 signed the install path instead of the
        # release; the same path still means the same solver.
        recorded['solver'] = inputs['solver']
    # Compare the signed keys only: those receipts also stored cores and cfx_bin_dir.
    # The tip correction is compared both ways: a corrected result is not a plain one.
    if state is not None and (state.get('version') != 2
                              or {key: recorded.get(key) for key in inputs} != inputs
                              or recorded.get('tip_clearance') != inputs.get('tip_clearance')):
        return CfxResult(False, {}, 'CFX input identity changed; existing results were not reused.', 'environment')
    if state is None:
        if output.exists() or list(work.glob('*.res')) or definition.exists():
            return CfxResult(False, {}, 'Unverified legacy CFX artifacts: no completion receipt. Inspect/archive or use a fresh case.', 'solve')
        state = {'version': 2, 'signature': digest(inputs), 'inputs': inputs, 'stages': {}}
    environments = state.setdefault('environments', [])
    if not recover_only and environment not in environments:
        environments.append(environment)
        atomic_json(receipt, state)
    stages = state['stages']
    solve = stages.get('solve', {})
    if solve.get('status') in {'running', 'failed', 'needs_restart'}:
        if recover_only:
            return None
        return CfxResult(False, {}, 'Previous Solve is incomplete or failed; its .res is not an accepted final result. Inspect the case before a new attempt.', 'solve')
    if solve.get('status') in {'complete', 'review'}:
        if not final_solve_recorded(state):
            return CfxResult(False, {}, 'The final solver invocation does not match the recorded result.', 'solve')
        res_file = work / solve['result_file']
        if solve.get('exit_code') != 0 or file_identity(res_file) != solve.get('result_identity'):
            return CfxResult(False, {}, 'Completed Solve result is missing or changed.', 'solve')
        pre = stages.get('pre', {})
        controls_valid = (pre.get('status') == 'complete' and bool(pre.get('definition_identity'))
                          and bool(pre.get('ccl_identity')) and bool(state.get('convergence_control_identity'))
                          and file_identity(definition) == pre.get('definition_identity')
                          and file_identity(work/'update_bc.ccl') == pre.get('ccl_identity')
                          and file_identity(work/'convergence.ccl') == state.get('convergence_control_identity'))
        if state.get('restart'):
            controls_valid = controls_valid and file_identity(work/'restart_convergence.ccl') == state['restart'].get('ccl_identity')
        if not controls_valid:
            return CfxResult(False, {}, 'Recorded solver definition/controls changed.', 'solve')
        out_file = work / solve.get('out_file', '')
        if solve['status'] == 'review':
            # The classification recorded at solve time stands; a later policy change does not redo it.
            accepted = bool(solve.get('review'))
        else:
            accepted = bool(solve.get('convergence', {}).get('converged'))
        if not accepted or not out_file.is_file() or file_identity(out_file) != solve.get('out_identity'):
            return CfxResult(False, {}, 'Final RMS acceptance evidence is missing or changed.', 'solve')
        if solve['status'] == 'complete':
            try:
                if not assess_out(out_file.read_text(encoding='utf-8', errors='replace'), convergence)['converged']:
                    return CfxResult(False, {}, 'Final RMS criterion is not satisfied.', 'solve')
            except ValueError as exc:
                return CfxResult(False, {}, str(exc), 'solve')
        post = stages.get('post', {})
        if recover_only and post.get('status') == 'complete' and file_identity(output) != post.get('result_identity'):
            return CfxResult(False, {}, 'Recorded Post output changed or is missing.', 'post')
        if post.get('status') == 'complete' and file_identity(output) == post.get('result_identity'):
            try:
                return _outcome(solve, _parse_results(output, n_blades), 'Recovered verified completed CFD result')
            except (ValueError, OSError) as exc:
                return CfxResult(False, {}, f'Cannot parse verified post result: {exc}', 'post')
    else:
        res_file = None

    if recover_only:
        return None
    binary = Path(cfx_bin_dir)
    executables = {name: binary / f'cfx5{name}.exe' for name in ['pre', 'solve', 'post']}
    needed = ['post'] if res_file is not None else ['pre', 'solve', 'post']
    for name in needed:
        if not executables[name].is_file():
            return CfxResult(False, {}, f'Missing CFX executable: {executables[name]}', 'environment')

    def invoke(stage: str, command: list[str]) -> int:
        stages[stage] = {'status': 'running', 'command': command}
        atomic_json(receipt, state)
        try:
            code = _run_logged(command, work, work / f'cfx_{stage}.log')
        except OSError as exc:
            stages[stage].update(status='failed', message=str(exc))
            atomic_json(receipt, state)
            raise
        stages[stage].update(status='returned' if code == 0 else 'failed', exit_code=code)
        atomic_json(receipt, state)
        return code

    if res_file is None:
        pre = stages.get('pre', {})
        if pre.get('status') in {'running', 'failed', 'returned'}:
            return CfxResult(False, {}, 'Previous Pre was not recorded as complete; inspect the case.', 'pre')
        if pre.get('status') != 'complete':
            # CFX-Pre may save the loaded project after updating its mesh. Load
            # a case-local copy so the signed source template stays unchanged.
            template_copy = work / 'cfx_pre_template.cfx'
            shutil.copyfile(template_cfx, template_copy)
            if file_identity(template_copy) != inputs['template_cfx']:
                return CfxResult(False, {}, 'CFX template changed while copying the Pre input.', 'environment')
            # With the tip correction CFX-Pre writes a base definition; the
            # solver definition is then rebuilt from it on the split mesh.
            paths = write_cfx_pre_inputs(work, p_out_pa=p_out_pa, template_cfx=template_copy,
                                         def_name='Impeller_base.def' if tip_clearance else 'Impeller.def')
            ret = invoke('pre', [str(executables['pre']), '-batch', str(paths['pre_script'])])
            if ret != 0 or not paths['def_file'].is_file():
                stages['pre']['status'] = 'failed'; atomic_json(receipt, state)
                return CfxResult(False, {}, f'CFX-Pre failed, exit={ret}', 'pre')
            if tip_clearance is not None:
                try:
                    stages['pre']['tip_clearance'] = tipband.prepare_tip_definition(
                        work, base_def=paths['def_file'], mesh=mesh, final_def=definition, cfx_bin_dir=cfx_bin_dir,
                        correction=tip_clearance, run=lambda command, cwd, log: _run_logged(command, cwd, log))
                except (tipband.TipCorrectionError, OSError, ValueError) as exc:
                    stages['pre'].update(status='failed', message=f'Tip clearance correction: {exc}')
                    atomic_json(receipt, state)
                    return CfxResult(False, {}, f'Tip clearance correction failed: {exc}', 'pre')
            stages['pre'].update(status='complete', definition_identity=file_identity(definition),
                                 ccl_identity=file_identity(work/'update_bc.ccl'),
                                 template_copy=template_copy.name, loaded_template_identity=inputs['template_cfx'])
            atomic_json(receipt, state)
        elif file_identity(definition) != pre.get('definition_identity') or file_identity(work/'update_bc.ccl') != pre.get('ccl_identity'):
            return CfxResult(False, {}, 'Recorded .def/CCL is missing or changed.', 'pre')
        if list(work.glob('*.res')):
            return CfxResult(False, {}, 'Unexpected .res without a completed Solve receipt.', 'solve')
        controls = work / 'convergence.ccl'
        controls.write_text(convergence_ccl(convergence), encoding='utf-8')
        state['convergence_control_identity'] = file_identity(controls)
        state['solve_attempts'] = []
        previous_result = None
        for attempt in range(2):
            stage = 'solve' if attempt == 0 else 'solve_restart'
            command = [str(executables['solve']), '-def', str(definition),
                       '-ccl', str(work/'update_bc.ccl'), '-ccl', str(controls),
                       '-double', '-par-local', '-part', str(cores), '-batch']
            if previous_result is not None:
                # Continue the run history, not just the flow field: expressions
                # ramped on the accumulated iteration (aitern), such as the tip
                # slip correction, must not start their ramp again. The budget is
                # counted on this run's iterations, the number in parentheses.
                controls = work / 'restart_convergence.ccl'
                controls.write_text(convergence_ccl(convergence, restart=True), encoding='utf-8')
                command[command.index(str(work/'convergence.ccl'))] = str(controls)
                command += ['-continue-from-file', str(previous_result)]
                state['restart'] = {'iterations': convergence.restart_iterations,
                                    'method': 'continue_from_file',
                                    'source': previous_result.name,
                                    'source_identity': file_identity(previous_result),
                                    'ccl_identity': file_identity(controls)}
            before = set(work.glob('*.res'))
            old_outputs = {p.name: file_identity(p) for p in work.glob('*.out')}
            ret = invoke(stage, command)
            files = [p for p in work.glob('*.res') if p not in before and p.stat().st_size > 0]
            if ret != 0 or len(files) != 1:
                stages['solve'].update(status='failed', exit_code=ret, reason_code='solver_execution',
                                       message='Solver failed or did not create one unambiguous new result')
                atomic_json(receipt, state)
                return CfxResult(False, {}, f'CFX-Solve failed or ambiguous new result, exit={ret}', 'solve')
            res_file = files[0]
            out_file = res_file.with_suffix('.out')
            try:
                if not out_file.is_file() or file_identity(out_file) == old_outputs.get(out_file.name):
                    raise ValueError('Matching .out is missing or was not updated by this Solve')
                report = assess_out(out_file.read_text(encoding='utf-8', errors='replace'), convergence,
                                    history_window=review.history_window)
                if attempt and report['run_iteration'] > convergence.restart_iterations:
                    raise ValueError('Restart exceeded the configured iteration budget')
            except (ValueError, OSError) as exc:
                stages['solve'].update(status='failed', reason_code='solver_output', message=str(exc))
                atomic_json(receipt, state)
                return CfxResult(False, {}, f'CFX RMS check failed: {exc}', 'solve')
            evidence = dict(result_file=res_file.name, result_identity=file_identity(res_file),
                            out_file=out_file.name, out_identity=file_identity(out_file), convergence=report)
            state['solve_attempts'].append(dict(attempt=attempt, **evidence))
            if report['converged']:
                stages['solve'].update(status='complete', exit_code=0, **evidence)
                atomic_json(receipt, state)
                break
            if attempt == 0 and report['iteration_limit_reached']:
                stages['solve'].update(status='needs_restart', **evidence)
                atomic_json(receipt, state)
                previous_result = res_file
                continue
            reviewable = review_evidence(report, convergence, review) if report['iteration_limit_reached'] else None
            if attempt and reviewable is not None:
                stages['solve'].update(status='review', exit_code=0, review=reviewable, **evidence)
                atomic_json(receipt, state)
                break
            limit = report['declared_iteration_limit']
            if not attempt:
                reason = 'not a normal iteration-limit stop'
            elif report['iteration_limit_reached']:
                reason = 'extra iteration budget exhausted'
            elif (report['iteration_limit_stop'] and limit is not None
                  and report['iteration'] >= limit > report['run_iteration']):
                # The CFX documentation does not say whether the limit counts the
                # continued history. A converged run is accepted either way; an
                # unconverged one must not read as an exhausted budget.
                reason = (f"continued run stopped at its iteration limit after {report['run_iteration']} "
                          f"iterations of this run (accumulated {report['iteration']}): CFX counted "
                          "Maximum Number of Iterations over the continued history, so the restart "
                          "budget was not applied")
            else:
                reason = (f"continued run stopped after {report['run_iteration']} of its "
                          f"{convergence.restart_iterations} iterations without a normal iteration-limit stop")
            message = f"RMS {report['max_rms']:.6g} exceeds {convergence.rms_target:.6g}; {reason}; point discarded"
            reason_code = ('non_iteration_stop' if not report['iteration_limit_reached'] else
                           'review_disabled' if not review.max_equations_above_target else
                           'rms_limit' if any(v > review.rms_limit for v in report['rms'].values()) else
                           'review_equation_count')
            stages['solve'].update(status='failed', message=message, reason_code=reason_code,
                                   review_policy=review.to_dict(), **evidence)
            atomic_json(receipt, state)
            return CfxResult(False, {}, message, 'solve')
    if output.exists():
        # Preserve an uncommitted/failed Post output, never accept it as the new output.
        output.rename(work / f'CFX_Results.unverified_{time.time_ns()}.txt')
    ret = invoke('post', [str(executables['post']), '-batch', str(template_cse), '-res', str(res_file)])
    if ret != 0 or not output.is_file():
        stages['post']['status'] = 'failed'; atomic_json(receipt, state)
        return CfxResult(False, {}, f'CFX-Post failed, exit={ret}', 'post')
    try:
        metrics = _parse_results(output, n_blades)
    except (ValueError, OSError) as exc:
        stages['post'].update(status='failed', message=str(exc)); atomic_json(receipt, state)
        return CfxResult(False, {}, f'CFX result parsing failed: {exc}', 'post')
    stages['post'].update(status='complete', result_identity=file_identity(output))
    atomic_json(receipt, state)
    return _outcome(stages['solve'], metrics, 'Success (final RMS accepted; recorded Pre/Solve/Post completion)')


# runtime.rpm / mass_flow / alpha0 are declared operating-point metadata: they
# enter the physical signature but are never written to CFX. The template owns
# the real boundary conditions, so check-pre can compare the rotor speed in a
# solver definition against the declared rpm (MassFlow is an objective under the
# back-pressure outlet, so it cannot be compared to an input).
RPM_PER_UNIT = {'rev min^-1': 1.0, 'rev s^-1': 60.0,
                'radian s^-1': 30.0 / math.pi, 'rad s^-1': 30.0 / math.pi, 's^-1': 30.0 / math.pi}
_QUANTITY = re.compile(r'^([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*\[\s*([^\]]+?)\s*\]$')
_BLOCK = re.compile(r'^[A-Z][A-Z0-9 _]*:')  # "DOMAIN: R1", "EXPRESSIONS:"
_ASSIGNMENT = re.compile(r'^\s*([^=:]+?)\s*=\s*(.*?)\s*$')


def extract_def_ccl(cfx_bin_dir: str | Path, definition: str | Path, output: str | Path) -> Path:
    """Read-only: ``cfx5cmds -read -def <def> -text <ccl>`` writes the definition's CCL."""
    tool, output = Path(cfx_bin_dir) / 'cfx5cmds.exe', Path(output)
    if not tool.is_file():
        raise FileNotFoundError(f'Missing CFX executable: {tool}')
    if not Path(definition).is_file():
        raise FileNotFoundError(f'Definition file not found: {definition}')
    if output.exists():
        output.unlink()
    code = _run_logged([str(tool), '-read', '-def', str(definition), '-text', str(output)],
                       output.parent, output.with_suffix('.log'))
    if code != 0 or not output.is_file():
        raise RuntimeError(f'cfx5cmds failed (exit {code}); see {output.with_suffix(".log")}')
    return output


def _ccl_expressions(text: str) -> dict[str, str]:
    expressions, depth, inside = {}, 0, None
    for line in text.splitlines():
        stripped = line.strip()
        if _BLOCK.match(stripped) and '=' not in stripped:
            depth += 1
            if stripped.upper() == 'EXPRESSIONS:':
                inside = depth
        elif stripped.upper() == 'END':
            inside = None if inside == depth else inside
            depth -= 1
        elif inside == depth and (match := _ASSIGNMENT.match(line)):
            expressions[match[1]] = match[2]
    return expressions


def _rpm_value(text: str, expressions: dict[str, str]) -> float | None:
    for _ in range(8):  # follow "Angular Velocity = Speed" through named expressions
        if (match := _QUANTITY.match(text.strip())):
            factor = RPM_PER_UNIT.get(' '.join(match[2].split()))
            return None if factor is None else abs(float(match[1])) * factor
        if text.strip() not in expressions:
            return None
        text = expressions[text.strip()]
    return None


def rotor_speed_report(ccl_text: str, declared_rpm: float, *, relative_tolerance: float = 1e-4) -> dict[str, object]:
    """Compare every ``Angular Velocity`` in the CCL with ``runtime.rpm``.

    ``mismatch`` if any resolved speed differs, ``unverified`` if one cannot be
    resolved (non-trivial CEL, unknown unit) or none is present, else ``match``.
    """
    expressions = _ccl_expressions(ccl_text)
    found = [m[2] for line in ccl_text.splitlines()
             if (m := _ASSIGNMENT.match(line)) and m[1] == 'Angular Velocity']
    speeds = [_rpm_value(value, expressions) for value in found]
    resolved = [v for v in speeds if v is not None]
    declared = abs(float(declared_rpm))
    if any(abs(v - declared) > relative_tolerance * max(declared, 1.0) for v in resolved):
        status = 'mismatch'
    elif not resolved or len(resolved) < len(speeds):
        status = 'unverified'
    else:
        status = 'match'
    return {'status': status, 'declared_rpm': declared, 'definition_rpm': resolved,
            'unresolved': [v for v, s in zip(found, speeds) if s is None]}


def _load_config(path: str | Path) -> dict[str, object]:
    from blade_shape_local_config import apply_local_paths
    return apply_local_paths(json.loads(Path(path).read_text(encoding="utf-8")), path)


def check_cfx_pre_inputs(config_path: str | Path, working_dir: str | Path,
                         definition: str | Path | None = None) -> int:
    with output_lock(working_dir):
        return _check_cfx_pre_inputs(config_path,working_dir,definition)


def _check_definition(config: dict, work: Path, definition: str | Path) -> bool:
    """Print the rotor-speed comparison; False only on a mismatch or failed extraction."""
    runtime = config["runtime"]
    try:
        ccl = extract_def_ccl(config["paths"]["cfx_bin_dir"], definition, work / "definition_check.ccl")
        report = rotor_speed_report(ccl.read_text(encoding="utf-8", errors="replace"), float(runtime["rpm"]))
    except (OSError, RuntimeError) as exc:
        print(f"Operating point: could not read {definition}: {exc}")
        return False
    print(f"Operating point ({definition}): {report['status']}; runtime.rpm={report['declared_rpm']:g}, "
          f"Angular Velocity [rpm]={', '.join(f'{v:g}' for v in report['definition_rpm']) or 'none'}")
    for value in report["unresolved"]:
        print(f"  - unresolved Angular Velocity = {value}")
    print("runtime.mass_flow and runtime.alpha0 are declared only; they are not compared or written to CFX.")
    return report["status"] != "mismatch"


def _check_cfx_pre_inputs(config_path: str | Path, working_dir: str | Path,
                          definition: str | Path | None = None) -> int:
    config = _load_config(config_path)
    paths = config["paths"]
    runtime = config["runtime"]
    work = Path(working_dir)
    generated = write_cfx_pre_inputs(
        work,
        p_out_pa=float(runtime["p_out_pa"]),
        template_cfx=paths["template_cfx"],
    )
    policy = ConvergencePolicy.from_config(config)
    (work / 'convergence.ccl').write_text(convergence_ccl(policy), encoding='utf-8')
    (work / 'restart_convergence.ccl').write_text(convergence_ccl(policy, restart=True), encoding='utf-8')
    cfx_bin = Path(paths["cfx_bin_dir"])
    required = [
        Path(paths["template_cfx"]),
        Path(paths["template_cse"]),
        cfx_bin / "cfx5pre.exe",
        cfx_bin / "cfx5solve.exe",
        cfx_bin / "cfx5post.exe",
    ]
    missing = [str(item) for item in required if not item.exists()]
    text = generated["pre_script"].read_text(encoding="utf-8", errors="ignore")
    stale_tokens = [
        "F:/optimazition",
        "F:\\optimazition",
        "compressor blade optimazition",
        "{",
        "}",
    ]
    stale = [token for token in stale_tokens if token in text]
    print(f"Update_Mesh.pre: {generated['pre_script']}")
    print(f"update_bc.ccl: {generated['ccl_file']}")
    print(f"Expected mesh: {generated['gtm_file']} ({'exists' if generated['gtm_file'].exists() else 'missing'})")
    print(f"Expected def: {generated['def_file']}")
    if missing:
        print("Missing required files/executables:")
        for item in missing:
            print(f"  - {item}")
    if stale:
        print("Stale tokens found in generated CFX-Pre file:")
        for token in stale:
            print(f"  - {token}")
    if definition is None:
        print("Operating point: not checked (pass --def with a solver definition from this template).")
        consistent = True
    else:
        consistent = _check_definition(config, work, definition)
    tip_ok = _report_tip_clearance(config)
    return 1 if missing or stale or not consistent or not tip_ok else 0


def _report_tip_clearance(config: dict) -> bool:
    """Print the tip layer count and slip-correction prerequisites; False when the run would fail."""
    settings = tipband.TipClearanceSettings.from_config(config)
    ok = True
    try:
        layers = tipband.tip_layers_from_file(config["paths"]["turbogrid_template"])
        template = f"{layers['effective_layers']} ({layers['distribution']})"
    except (OSError, ValueError) as exc:
        template, ok = f"unreadable: {exc}", settings.shroud_tip_layers is None
    used = "template" if settings.shroud_tip_layers is None else f"override {settings.shroud_tip_layers}"
    print(f"TurboGrid shroud tip layers: template {template}; used: {used}")
    if not settings.slip_correction:
        print("Tip clearance slip correction: off")
        return ok
    python, source = tipband.find_split_python(config["paths"].get("tip_split_python", ""),
                                               config["paths"].get("cfx_bin_dir", ""))
    print(f"Tip clearance slip correction: on (sigma_v={settings.sigma_v:g}, sigma_t={settings.sigma_t:g}, "
          f"casing temperature: {settings.shroud_wall_temperature})")
    print(f"  Shroud_TipBand split Python: {python or 'NOT FOUND'} ({source})")
    profile = tipband.correction_for(config).profile_csv
    if settings.shroud_wall_temperature == "profile":
        print(f"  Casing temperature profile: {profile or 'from the CFX template'}")
    problems = tipband.check_prerequisites(config)
    for problem in problems:
        print(f"  - {problem}")
    return ok and not problems


def main() -> None:
    parser = argparse.ArgumentParser(description="CFX runner utilities for blade-shape active learning.")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check-pre", help="Generate and check CFX-Pre input files without running CFX.")
    check.add_argument("--config", default="blade_shape_config.json")
    check.add_argument("--working-dir", required=True)
    check.add_argument("--def", dest="definition",
                       help="Existing .def/.res to compare its rotor speed with runtime.rpm (read-only, uses cfx5cmds).")
    args = parser.parse_args()
    if args.command == "check-pre":
        raise SystemExit(check_cfx_pre_inputs(args.config, args.working_dir, args.definition))


if __name__ == "__main__":
    main()
