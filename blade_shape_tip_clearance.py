"""Blade-tip clearance: TurboGrid tip layers, the Shroud_TipBand split and the slip CCL.

Three pieces, each also available from the command line (``--help``):

* TurboGrid ``.tst``: ``MESH DATA > Number Of Shroud Tip Elements`` is the
  number of hexahedral layers across the shroud tip gap. :func:`read_tip_layers`
  reports it; :func:`apply_tip_layers` writes an override into a copy, so the
  signed template and geometry script stay unchanged.
* ``split`` (needs h5py; ANSYS ships it with its bundled CPython, see
  :func:`find_split_python`): TurboGrid exports the casing above the passage as
  one ``SHROUD Passage`` region. Starting from every ``BLD SHROUD TIP`` quad the
  march steps through the opposite face of each hexahedron until it reaches the
  casing, however many layers the gap has, so the casing faces exactly opposite
  the blade tip become ``Shroud_TipBand`` and the rest stays ``SHROUD_Passage``.
  Only the INBlock/Passage/OUTBlock interfaces are glued; the coincident nodes
  of ``SHROUD TIP GGI SIDE 1/2`` are never merged.
* CCL binding (:func:`bind_tip_correction`): the CCL of the CFX-Pre definition
  is rebound to the split mesh. The casing outside the band stays a
  counter-rotating no-slip wall, the blade tip (``bladetip``) and the band
  (``shroudtip``) carry the Beskok-Karniadakis slip, thermal creep and
  temperature jump, and ``hTip`` is the gap measured on this case's mesh.

This file imports only the standard library and NumPy at module level (h5py
lazily), so the ANSYS CPython can run it as a script without the repository's
other dependencies.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Callable

import numpy as np

TIPBAND = 'Shroud_TipBand'
BLADE_TIP = 'BLD SHROUD TIP'
SHROUD_PASSAGE = 'SHROUD Passage'
#: The single 3D region of the split mesh.
FLUID_REGION = 'R1'
#: Interfaces between the TurboGrid blocks; glued, their quads dropped.
GLUE_PAIRS = (('INFLOW Passage', 'OUTFLOW INBlock'), ('OUTFLOW Passage', 'INFLOW OUTBlock'))
#: Part of the CFX input identity of tip-corrected cases: raise it when the
#: split or the binding starts to produce a different definition.
METHOD_VERSION = 1
SHROUD_TEMPERATURE_SOURCES = ('profile', 'tip_polynomial')
#: Inclusive range for a manual TurboGrid tip layer count.
TIP_LAYERS_RANGE = (2, 100)
#: TurboGrid ``Shroud Tip Distribution Option`` values (TGRules.ccl, 25.1);
#: each of them distributes ``Number Of Shroud Tip Elements``.
TIP_DISTRIBUTIONS = ('End Ratio', 'Element Count and Size', 'Uniform')
TURBOGRID_DEFAULTS = {'layers': 3, 'distribution': 'End Ratio'}
TIP_LAYER_KEY = 'Number Of Shroud Tip Elements'
TIP_DISTRIBUTION_KEY = 'Shroud Tip Distribution Option'
TIP_CONSTANT_KEY = 'Number Of Constant Shroud Tip Elements'


class TipCorrectionError(RuntimeError):
    """The tip-clearance definition could not be built or did not verify."""


# --------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class TipClearanceSettings:
    """``tip_clearance`` in the config; the defaults reproduce the plain template."""
    slip_correction: bool = False
    #: None keeps the TurboGrid template's count.
    shroud_tip_layers: int | None = None
    sigma_v: float = 0.8
    sigma_t: float = 0.8
    #: ``profile``: the casing profile CSV (paths.shroud_profile_csv, else the
    #: template's); ``tip_polynomial``: the blade-tip wall polynomial ``TwallRaw``.
    shroud_wall_temperature: str = 'profile'

    def __post_init__(self) -> None:
        if type(self.slip_correction) is not bool:
            raise ValueError('tip_clearance.slip_correction must be true or false')
        low, high = TIP_LAYERS_RANGE
        if self.shroud_tip_layers is not None and (type(self.shroud_tip_layers) is not int
                                                   or not low <= self.shroud_tip_layers <= high):
            raise ValueError(f'tip_clearance.shroud_tip_layers must be null (template) or an integer in [{low}, {high}]')
        for name in ('sigma_v', 'sigma_t'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
                    or not 0 < value <= 1:
                raise ValueError(f'tip_clearance.{name} must be in (0, 1]')
        if self.shroud_wall_temperature not in SHROUD_TEMPERATURE_SOURCES:
            raise ValueError('tip_clearance.shroud_wall_temperature must be one of '
                             + ', '.join(SHROUD_TEMPERATURE_SOURCES))

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> 'TipClearanceSettings':
        section = config.get('tip_clearance')
        if section is None:
            return cls()
        if not isinstance(section, dict):
            raise ValueError('tip_clearance must be a JSON object')
        unknown = sorted(set(section) - {item.name for item in fields(cls)})
        if unknown:
            raise ValueError(f'Unknown tip_clearance keys: {", ".join(unknown)}')
        return cls(**section)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256(path: str) -> str | None:
    target = Path(str(path or ''))
    if not str(path or '').strip() or not target.is_file():
        return None
    return hashlib.sha256(target.read_bytes()).hexdigest()


def _profile_path(settings: TipClearanceSettings, paths: dict[str, Any]) -> str:
    value = str(paths.get('shroud_profile_csv') or '').strip()
    return value if settings.shroud_wall_temperature == 'profile' else ''


def correction_inputs(settings: TipClearanceSettings, profile_csv: str = '') -> dict[str, Any]:
    """What the slip correction adds to a result's identity (file contents, not paths)."""
    return {'method': METHOD_VERSION, 'sigma_v': float(settings.sigma_v), 'sigma_t': float(settings.sigma_t),
            'shroud_wall_temperature': settings.shroud_wall_temperature,
            'shroud_profile': _sha256(profile_csv) if profile_csv else None}


def signature_inputs(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(settings, assets)`` for the physical signature.

    Both are empty while the correction is off and the template's layer count
    is used, so existing signatures stay exactly as they were. The profile CSV
    hash goes with the other asset hashes, where read-only views that cannot
    see the file already tolerate an unknown value.
    """
    settings = TipClearanceSettings.from_config(config)
    out: dict[str, Any] = {}
    assets: dict[str, Any] = {}
    if settings.shroud_tip_layers is not None:
        out['shroud_tip_layers'] = settings.shroud_tip_layers
    if settings.slip_correction:
        profile = _profile_path(settings, config.get('paths', {}))
        inputs = correction_inputs(settings, profile)
        out['slip_correction'] = {key: value for key, value in inputs.items() if key != 'shroud_profile'}
        if profile:
            assets['shroud_profile_csv'] = inputs['shroud_profile']
    return out, assets


@dataclass(frozen=True)
class TipCorrection:
    """Everything the CFX stage needs to build a tip-corrected definition."""
    settings: TipClearanceSettings
    profile_csv: str = ''
    #: '' finds an interpreter with h5py when the stage runs (find_split_python).
    split_python: str = ''
    declared_rpm: float | None = None

    def receipt_inputs(self) -> dict[str, Any]:
        return correction_inputs(self.settings, self.profile_csv)


def correction_for(config: dict[str, Any]) -> TipCorrection | None:
    settings = TipClearanceSettings.from_config(config)
    if not settings.slip_correction:
        return None
    paths = config.get('paths', {})
    rpm = config.get('runtime', {}).get('rpm')
    return TipCorrection(settings, _profile_path(settings, paths), str(paths.get('tip_split_python') or '').strip(),
                         float(rpm) if rpm is not None else None)


def find_split_python(configured: str = '', cfx_bin_dir: str = '') -> tuple[str, str]:
    """``(interpreter, where it came from)``; the interpreter is '' when none was found.

    An explicit ``paths.tip_split_python`` wins. Otherwise this interpreter is
    used when it has h5py, else the CPython bundled with the ANSYS release of
    ``cfx_bin_dir`` (``<root>/commonfiles/CPython/<ver>/winx64/Release/python``).
    """
    configured = str(configured or '').strip()
    if configured:
        return (configured if Path(configured).is_file() else ''), 'paths.tip_split_python'
    if importlib.util.find_spec('h5py') is not None:
        return sys.executable, 'current interpreter'
    binary = Path(str(cfx_bin_dir or ''))
    if str(cfx_bin_dir or '').strip() and binary.name.lower() == 'bin' and binary.parent.name.lower() == 'cfx':
        found = list(binary.parent.parent.glob('commonfiles/CPython/*/winx64/Release/python/python.exe'))
        found.sort(key=lambda path: [int(part) for part in re.findall(r'\d+', path.parents[3].name)])
        if found:
            return str(found[-1]), 'ANSYS CPython'
    return '', 'not found'


def check_prerequisites(config: dict[str, Any]) -> list[str]:
    """Problems that would fail every tip-corrected case; empty when the correction is off."""
    correction = correction_for(config)
    if correction is None:
        return []
    problems = []
    python, source = find_split_python(correction.split_python, config.get('paths', {}).get('cfx_bin_dir', ''))
    if not python:
        problems.append('No Python with h5py for the Shroud_TipBand split (' + (
            f'paths.tip_split_python not found: {correction.split_python}' if correction.split_python else
            'set paths.tip_split_python, e.g. the CPython bundled with ANSYS') + ')')
    if correction.profile_csv:
        try:
            read_profile_header(correction.profile_csv)
        except (OSError, ValueError) as exc:
            problems.append(f'paths.shroud_profile_csv: {exc}')
    return problems


# --------------------------------------------------------------------------
# CCL text (CFX definitions and TurboGrid state files)
# --------------------------------------------------------------------------
def _logical_lines(lines: list[str]) -> list[tuple[int, int, str]]:
    """``(first, last, text)``: a trailing backslash continues on the next line.

    CFX writes continuations at any character and indents the next line; the
    indentation is not part of the value (``tem\\`` + ``    re.def`` is ``temre.def``).
    """
    out, index = [], 0
    while index < len(lines):
        first, text = index, lines[index].rstrip('\r\n')
        while text.rstrip().endswith('\\') and index + 1 < len(lines):
            index += 1
            text = text.rstrip()[:-1] + lines[index].rstrip('\r\n').lstrip()
        out.append((first, index, text))
        index += 1
    return out


def _classify(text: str) -> tuple[str, str, str]:
    stripped = text.strip()
    if not stripped or stripped.startswith(('#', '>', '!')):
        return 'raw', '', ''
    if stripped == 'END':
        return 'end', '', ''
    if '=' in stripped:
        key, _, value = stripped.partition('=')
        return 'param', key.strip(), value.strip()
    if ':' in stripped:
        return 'block', stripped, ''
    return 'raw', '', ''


@dataclass
class _Line:
    kind: str
    physical: list[str]
    key: str = ''
    value: str = ''
    indent: str = ''
    dirty: bool = False

    def render(self) -> list[str]:
        if not self.dirty:
            return self.physical
        ending = '\r\n' if self.physical and self.physical[-1].endswith('\r\n') else '\n'
        if self.kind == 'block':
            return [f'{self.indent}{self.key}{ending}']
        return [f'{self.indent}{self.key} = {self.value}{ending}']


@dataclass
class CclBlock:
    header: _Line | None
    children: list[Any] = field(default_factory=list)
    end: _Line | None = None

    @property
    def tag(self) -> str:
        return self.header.key.partition(':')[0].strip() if self.header else ''

    @property
    def label(self) -> str:
        return self.header.key.partition(':')[2].strip() if self.header else ''

    @property
    def indent(self) -> str:
        return self.header.indent if self.header else ''

    def child_indent(self) -> str:
        for child in self.children:
            line = child.header if isinstance(child, CclBlock) else child
            if line is not None and line.kind in {'param', 'block'}:
                return line.indent
        return self.indent + '  ' if self.header else ''

    def blocks(self, tag: str | None = None) -> list['CclBlock']:
        return [c for c in self.children if isinstance(c, CclBlock) and (tag is None or c.tag == tag)]

    def block(self, tag: str, label: str | None = None) -> 'CclBlock | None':
        return next((b for b in self.blocks(tag) if label is None or b.label == label), None)

    def walk(self, tag: str) -> list['CclBlock']:
        found = []
        for child in self.blocks():
            if child.tag == tag:
                found.append(child)
            found += child.walk(tag)
        return found

    def _param(self, key: str) -> _Line | None:
        return next((c for c in self.children if isinstance(c, _Line) and c.kind == 'param' and c.key == key), None)

    def get(self, key: str, default: str | None = None) -> str | None:
        line = self._param(key)
        return line.value if line is not None else default

    def params(self) -> dict[str, str]:
        return {c.key: c.value for c in self.children if isinstance(c, _Line) and c.kind == 'param'}

    def set(self, key: str, value: str) -> None:
        line = self._param(key)
        if line is not None:
            if line.value != value:
                line.value, line.dirty = value, True
            return
        new = _Line('param', [], key=key, value=value, indent=self.child_indent(), dirty=True)
        position = next((i for i, c in enumerate(self.children) if isinstance(c, CclBlock)), len(self.children))
        self.children.insert(position, new)

    def remove(self, child: Any) -> None:
        self.children.remove(child)

    def insert_before(self, new: 'CclBlock', anchor: Any | None = None) -> None:
        position = self.children.index(anchor) if anchor is not None else len(self.children)
        self.children.insert(position, new)

    def insert_after(self, new: 'CclBlock', anchor: Any) -> None:
        self.children.insert(self.children.index(anchor) + 1, new)

    def rename(self, header: str) -> None:
        self.header.key, self.header.dirty = header, True

    def replace(self, old: Any, new: 'CclBlock') -> None:
        self.children[self.children.index(old)] = new


def parse_ccl(text: str) -> CclBlock:
    lines = text.splitlines(keepends=True)
    root = CclBlock(None)
    stack = [root]
    for first, last, logical in _logical_lines(lines):
        physical = lines[first:last + 1]
        kind, key, value = _classify(logical)
        indent = logical[:len(logical) - len(logical.lstrip())]
        if kind == 'block':
            block = CclBlock(_Line('block', physical, key=key, indent=indent))
            stack[-1].children.append(block)
            stack.append(block)
        elif kind == 'end':
            if len(stack) == 1:
                raise ValueError(f'Unbalanced END at line {first + 1}')
            stack[-1].end = _Line('end', physical, indent=indent)
            stack.pop()
        elif kind == 'param':
            stack[-1].children.append(_Line('param', physical, key=key, value=value, indent=indent))
        else:
            stack[-1].children.append(_Line('raw', physical))
    if len(stack) != 1:
        raise ValueError(f'Unterminated CCL block {stack[-1].header.key!r}')
    return root


def render_ccl(block: CclBlock) -> str:
    def lines(item: CclBlock) -> list[str]:
        out = list(item.header.render()) if item.header else []
        for child in item.children:
            out += lines(child) if isinstance(child, CclBlock) else child.render()
        if item.end is not None:
            out += item.end.render()
        return out
    return ''.join(lines(block))


def ccl_block(text: str, indent: str) -> CclBlock:
    """Parse an indented snippet (written at column 0) into one block."""
    shifted = ''.join(indent + line if line.strip() else line for line in text.splitlines(keepends=True))
    blocks = parse_ccl(shifted).blocks()
    if len(blocks) != 1:
        raise ValueError('Snippet must hold exactly one block')
    return blocks[0]


def locations(value: str | None) -> list[str]:
    return [item.strip() for item in str(value or '').split(',') if item.strip()]


def descend(block: CclBlock | None, *path: tuple[str, str | None] | str) -> CclBlock | None:
    """``descend(root, 'LIBRARY', 'CEL', ('FUNCTION', 'R1 Shroud'))``; None when any step is missing."""
    for step in path:
        if block is None:
            return None
        tag, label = (step, None) if isinstance(step, str) else step
        block = block.block(tag, label)
    return block


# --------------------------------------------------------------------------
# TurboGrid tip layers
# --------------------------------------------------------------------------
def _tip_parameters(text: str) -> tuple[dict[str, tuple[str, int, int, str]], tuple[int, str] | None]:
    """Parameters of the top-level ``MESH DATA`` block and that block's header line/indent."""
    lines = text.splitlines(keepends=True)
    stack: list[str] = []
    found: dict[str, tuple[str, int, int, str]] = {}
    header = None
    for first, last, logical in _logical_lines(lines):
        kind, key, value = _classify(logical)
        if kind == 'block':
            stack.append(key.partition(':')[0].strip())
            if stack == ['MESH DATA']:
                if header is not None:
                    raise ValueError('The TurboGrid state has more than one MESH DATA block')
                header = (first, logical[:len(logical) - len(logical.lstrip())])
        elif kind == 'end':
            if stack:
                stack.pop()
        elif kind == 'param' and stack == ['MESH DATA'] and key in {TIP_LAYER_KEY, TIP_DISTRIBUTION_KEY, TIP_CONSTANT_KEY}:
            found[key] = (value, first, last, logical[:len(logical) - len(logical.lstrip())])
    return found, header


def _integer(value: str, key: str) -> int:
    try:
        return int(value.strip())
    except ValueError as exc:
        raise ValueError(f'{key} = {value!r} is not an integer') from exc


def read_tip_layers(text: str) -> dict[str, Any]:
    """The template's shroud-tip layer setup (``layers`` None: not written, TurboGrid uses 3)."""
    found, header = _tip_parameters(text)
    if header is None:
        raise ValueError('The TurboGrid state has no MESH DATA block')
    layers = _integer(found[TIP_LAYER_KEY][0], TIP_LAYER_KEY) if TIP_LAYER_KEY in found else None
    constant = _integer(found[TIP_CONSTANT_KEY][0], TIP_CONSTANT_KEY) if TIP_CONSTANT_KEY in found else 0
    distribution = found[TIP_DISTRIBUTION_KEY][0] if TIP_DISTRIBUTION_KEY in found else None
    return {'layers': layers, 'effective_layers': layers if layers is not None else TURBOGRID_DEFAULTS['layers'],
            'distribution': distribution or TURBOGRID_DEFAULTS['distribution'],
            'distribution_written': distribution is not None, 'constant_layers': constant,
            'line': found[TIP_LAYER_KEY][1] + 1 if TIP_LAYER_KEY in found else None}


_BOM = '\xef\xbb\xbf'  # UTF-8 byte order mark, as decoded by latin-1


def _read_state(path: str | Path) -> tuple[str, str]:
    """``(bom, text)``; latin-1 keeps every byte, so a rewrite changes only the edited line."""
    text = Path(path).read_bytes().decode('latin-1')
    return (_BOM, text[len(_BOM):]) if text.startswith(_BOM) else ('', text)


def tip_layers_from_file(path: str | Path) -> dict[str, Any]:
    return read_tip_layers(_read_state(path)[1])


def validate_tip_layers(info: dict[str, Any], layers: int) -> None:
    """Refuse a count TurboGrid would not use with the template's tip distribution."""
    low, high = TIP_LAYERS_RANGE
    if type(layers) is not int or not low <= layers <= high:
        raise ValueError(f'Shroud tip layers must be an integer in [{low}, {high}]')
    if info['distribution'] not in TIP_DISTRIBUTIONS:
        raise ValueError(f'{TIP_DISTRIBUTION_KEY} = {info["distribution"]!r} does not take an element count; '
                         f'expected one of {", ".join(TIP_DISTRIBUTIONS)}')
    if info['constant_layers'] and layers <= info['constant_layers']:
        raise ValueError(f'{layers} layers do not exceed {TIP_CONSTANT_KEY} = {info["constant_layers"]}')


def apply_tip_layers(text: str, layers: int) -> str:
    """The state with ``MESH DATA > Number Of Shroud Tip Elements`` set to ``layers``."""
    validate_tip_layers(read_tip_layers(text), layers)
    found, (header_line, header_indent) = _tip_parameters(text)
    lines = text.splitlines(keepends=True)
    if TIP_LAYER_KEY in found:
        _, first, last, indent = found[TIP_LAYER_KEY]
        ending = '\r\n' if lines[last].endswith('\r\n') else '\n'
        lines[first:last + 1] = [f'{indent}{TIP_LAYER_KEY} = {layers}{ending}']
    else:
        ending = '\r\n' if lines[header_line].endswith('\r\n') else '\n'
        lines.insert(header_line + 1, f'{header_indent}  {TIP_LAYER_KEY} = {layers}{ending}')
    return ''.join(lines)


def effective_turbogrid_template(template: str | Path, layers: int | None, case_dir: Path) -> Path:
    """The template itself, or a case-local copy carrying the layer override."""
    if layers is None:
        return Path(template)
    bom, source = _read_state(template)
    target = case_dir / 'turbogrid_template_tip_layers.tst'
    target.write_bytes((bom + apply_tip_layers(source, layers)).encode('latin-1'))
    return target


# --------------------------------------------------------------------------
# Shroud_TipBand split (NumPy core; CGNS/CFX I/O needs h5py and the CFX tools)
# --------------------------------------------------------------------------
#: CGNS HEXA_8 faces (0-based local nodes) and the CFX-5 face id of each after
#: reordering CGNS nodes to the CFX-5 tensor-product order [0, 1, 3, 2, 4, 5, 7, 6].
CGNS_HEX_FACES = (
    ((0, 3, 2, 1), 5),  # F1 -> k0
    ((0, 1, 5, 4), 3),  # F2 -> j0
    ((1, 2, 6, 5), 2),  # F3 -> i1
    ((2, 3, 7, 6), 4),  # F4 -> j1
    ((3, 0, 4, 7), 1),  # F5 -> i0
    ((4, 5, 6, 7), 6),  # F6 -> k1
)
OPPOSITE_FACE = {0: 5, 5: 0, 1: 3, 3: 1, 2: 4, 4: 2}
CGNS_TO_CFX5 = (0, 1, 3, 2, 4, 5, 7, 6)


def _key(nodes: Any) -> tuple[int, ...]:
    return tuple(sorted(int(node) for node in nodes))


def _local_face(hexa: np.ndarray, key: tuple[int, ...]) -> int:
    for index, (local, _) in enumerate(CGNS_HEX_FACES):
        if _key(hexa[list(local)]) == key:
            return index
    raise ValueError(f'Quad {key} is not a face of its parent hexahedron')


def march_tip_columns(hexa: np.ndarray, coords: np.ndarray, tip: np.ndarray, tip_parent: np.ndarray,
                      casing: np.ndarray, *, margin: float = 0.005, max_layers: int = 1000) -> dict[str, np.ndarray]:
    """For each blade-tip quad, the casing quad at the end of its hexahedral column.

    ``hexa`` (n, 8) holds 1-based node ids in CGNS order, row = element id - 1;
    ``tip``/``casing`` (m, 4) are quads and ``tip_parent`` the element id of each
    tip quad. The march leaves each hexahedron through the face opposite the
    one it entered by and stops on a face no other hexahedron shares, which must
    be a casing quad. Only hexahedra near the tip (``margin`` metres around its
    bounding box) are indexed.
    """
    tip_xyz = coords[np.unique(tip) - 1]
    near = np.all((coords >= tip_xyz.min(axis=0) - margin) & (coords <= tip_xyz.max(axis=0) + margin), axis=1)
    candidates = np.nonzero(np.any(near[hexa - 1], axis=1))[0]
    face_owners: dict[tuple[int, ...], list[tuple[int, int]]] = defaultdict(list)
    for element in candidates:
        nodes = hexa[element]
        for index, (local, _) in enumerate(CGNS_HEX_FACES):
            face_owners[_key(nodes[list(local)])].append((int(element), index))
    casing_index = {_key(row): position for position, row in enumerate(casing)}

    count = len(tip)
    landed = np.empty(count, dtype=np.int64)
    layers = np.empty(count, dtype=np.int64)
    centroid_gap = np.empty(count)
    normal_gap = np.empty(count)
    for row in range(count):
        element = int(tip_parent[row]) - 1
        face = _local_face(hexa[element], _key(tip[row]))
        for step in range(1, max_layers + 1):
            local = CGNS_HEX_FACES[OPPOSITE_FACE[face]][0]
            nodes = hexa[element][list(local)]
            owners = [owner for owner in face_owners.get(_key(nodes), []) if owner[0] != element]
            if not owners:
                if _key(nodes) not in casing_index:
                    raise ValueError(f'The column above blade-tip quad {row} ends on a face that is not '
                                     f'{SHROUD_PASSAGE} (layer {step}; widen the search margin?)')
                landed[row], layers[row] = casing_index[_key(nodes)], step
                start, end = coords[tip[row] - 1], coords[nodes - 1]
                centroid_gap[row] = float(np.linalg.norm(end.mean(axis=0) - start.mean(axis=0)))
                normal = np.cross(end[2] - end[0], end[3] - end[1])
                normal /= np.linalg.norm(normal)
                normal_gap[row] = float(np.abs((start - end.mean(axis=0)) @ normal).mean())
                break
            if len(owners) != 1:
                raise ValueError(f'Non-manifold face in the column above blade-tip quad {row}')
            element, face = owners[0]
        else:
            raise ValueError(f'The column above blade-tip quad {row} exceeds {max_layers} layers')
    if len(set(landed.tolist())) != count:
        raise ValueError('Two blade-tip columns end on the same casing quad; the band would not be 1:1')
    return {'casing_index': landed, 'layers': layers, 'centroid_gap': centroid_gap, 'normal_gap': normal_gap}


def cfx5_face_pairs(hexa: np.ndarray, quads: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """``(element id, CFX-5 face id)`` for each quad of a 2D region."""
    out = np.empty((len(quads), 2), dtype=np.int64)
    for row in range(len(quads)):
        element = int(parents[row])
        out[row] = element, CGNS_HEX_FACES[_local_face(hexa[element - 1], _key(quads[row]))][1]
    return out


def _write_ids(handle: Any, values: np.ndarray) -> None:
    flat = np.asarray(values, dtype=np.int64).ravel()
    full = (len(flat) // 10) * 10
    if full:
        np.savetxt(handle, flat[:full].reshape(-1, 10), fmt=' %d')
    if full < len(flat):
        handle.write(' ' + ' '.join(str(int(v)) for v in flat[full:]) + '\n')


def write_cfx5(path: Path, coords: np.ndarray, hexa: np.ndarray, regions: list[tuple[str, np.ndarray]]) -> None:
    """ICEM ``.cfx5`` ASCII mesh: one 3D region ``R1`` and named 2D face regions."""
    with open(path, 'w', encoding='ascii', newline='\n') as handle:
        handle.write('1128683573\n')
        handle.write('Version number: 5.6D\n')
        handle.write(f'{len(coords)} 0 0 {len(hexa)} 0 1 {len(regions)}\n')
        np.savetxt(handle, coords, fmt='%.16g')
        np.savetxt(handle, hexa[:, list(CGNS_TO_CFX5)], fmt=' %d')
        handle.write(f'{len(hexa)} {FLUID_REGION}\n')
        _write_ids(handle, np.arange(1, len(hexa) + 1))
        for name, pairs in regions:
            handle.write(f'{len(pairs)} {name}\n')
            _write_ids(handle, pairs)


def region_name(section: str) -> str:
    """Name of a CGNS section in the split mesh."""
    return section.replace(' ', '_')


def _tool(cfx_bin_dir: str | Path, name: str) -> str:
    binary = Path(str(cfx_bin_dir or ''))
    for candidate in (binary / f'{name}.exe', binary / name):
        if candidate.is_file():
            return str(candidate)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f'Missing CFX tool {name} in {cfx_bin_dir}')


def _run(command: list[str], cwd: Path) -> None:
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, errors='replace')
    if result.returncode != 0:
        raise RuntimeError(f'Command failed (exit {result.returncode}): {" ".join(command)}\n'
                           f'{result.stdout[-1500:]}\n{result.stderr[-1500:]}')


def export_cgns(gtm: Path, cfx_bin_dir: str | Path, work: Path) -> Path:
    """``cfx5gtmconv`` to a definition, then ``cfx5export -cgns`` with faces as boundaries."""
    view, base = work / 'view.def', work / 'mesh'
    _run([_tool(cfx_bin_dir, 'cfx5gtmconv'), '-o', str(gtm), str(view)], work)
    _run([_tool(cfx_bin_dir, 'cfx5export'), '-cgns', '-HDF5', '-geometry', '-boundaries-as-faces',
          '-name', str(base), str(view)], work)
    return base.with_suffix('.cgns')


def _zone(handle: Any) -> Any:
    zones = [handle[name][zone] for name in handle if getattr(handle[name], 'attrs', {}).get('label') == b'CGNSBase_t'
             for zone in handle[name] if getattr(handle[name][zone], 'attrs', {}).get('label') == b'Zone_t']
    if len(zones) != 1:
        raise ValueError(f'Expected one CGNS zone, found {len(zones)}')
    return zones[0]


def read_sections(zone: Any) -> dict[str, dict[str, Any]]:
    out = {}
    for name in zone:
        item = zone[name]
        if getattr(item, 'attrs', {}).get('label') != b'Elements_t':
            continue
        kind = int(item[' data'][0])
        width = {7: 4, 17: 8}.get(kind)
        if width is None:
            raise ValueError(f'Section {name!r} has CGNS element type {kind}; only HEXA_8 and QUAD_4 are supported')
        start, end = (int(v) for v in item['ElementRange/ data'][...])
        out[name] = {'kind': 'hexa' if width == 8 else 'quad', 'range': (start, end),
                     'connectivity': item['ElementConnectivity/ data'][...].reshape(-1, width).astype(np.int64),
                     'parents': (item['ParentElements/ data'][...] if 'ParentElements' in item else None)}
    return out


def section_counts(cgns: Path) -> dict[str, tuple[str, int]]:
    """``{section: (kind, element count)}`` of a CGNS export."""
    import h5py
    with h5py.File(cgns, 'r') as handle:
        return {name: (info['kind'], len(info['connectivity'])) for name, info in read_sections(_zone(handle)).items()}


def split_shroud_tipband(gtm: str | Path, out_gtm: str | Path, cfx_bin_dir: str | Path, *,
                         keep_temp: bool = False, verify: bool = True, margin: float = 0.005) -> dict[str, Any]:
    """Write ``out_gtm`` with ``Shroud_TipBand`` split from ``SHROUD Passage``; return the evidence."""
    import h5py

    started = time.time()
    gtm, out_gtm = Path(gtm).resolve(), Path(out_gtm).resolve()
    out_gtm.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='tipband_', dir=out_gtm.parent))
    try:
        cgns = export_cgns(gtm, cfx_bin_dir, work)
        with h5py.File(cgns, 'r') as handle:
            zone = _zone(handle)
            coords = np.column_stack([zone[f'GridCoordinates/Coordinate{axis}/ data'][...] for axis in 'XYZ'])
            sections = read_sections(zone)
        volumes = sorted((name for name, info in sections.items() if info['kind'] == 'hexa'),
                         key=lambda name: sections[name]['range'][0])
        expected = 1
        for name in volumes:
            start, end = sections[name]['range']
            if start != expected or end - start + 1 != len(sections[name]['connectivity']):
                raise ValueError('Volume sections are not numbered contiguously from 1')
            expected = end + 1
        faces = [name for name, info in sections.items() if info['kind'] == 'quad']
        for required in (BLADE_TIP, SHROUD_PASSAGE):
            if required not in faces:
                raise ValueError(f'The mesh has no {required!r} region; is this a TurboGrid passage mesh with a tip gap?')

        # Glue only the block interfaces; GGI side nodes stay separate.
        node_map = np.arange(len(coords) + 1, dtype=np.int64)
        dropped = []
        for keep, drop in GLUE_PAIRS:
            if keep not in sections or drop not in sections:
                continue
            kept = np.unique(sections[keep]['connectivity'])
            gone = np.unique(sections[drop]['connectivity'])
            if len(kept) != len(gone):
                raise ValueError(f'Node counts differ when gluing {keep} ({len(kept)}) to {drop} ({len(gone)})')
            kept_order = np.lexsort(np.round(coords[kept - 1] * 1e7).astype(np.int64).T[::-1])
            gone_order = np.lexsort(np.round(coords[gone - 1] * 1e7).astype(np.int64).T[::-1])
            error = float(np.linalg.norm(coords[kept[kept_order] - 1] - coords[gone[gone_order] - 1], axis=1).max())
            if error > 1e-6:
                raise ValueError(f'Coordinates differ by {error:.3g} m when gluing {keep} to {drop}')
            node_map[gone[gone_order]] = kept[kept_order]
            dropped += [keep, drop]
        alive = node_map[1:] == np.arange(1, len(coords) + 1)
        renumber = np.zeros(len(coords) + 1, dtype=np.int64)
        renumber[np.nonzero(alive)[0] + 1] = np.arange(1, int(alive.sum()) + 1)
        relabel = renumber[node_map]
        new_coords = coords[alive]
        hexa = np.vstack([relabel[sections[name]['connectivity']] for name in volumes])

        def quads(name: str) -> tuple[np.ndarray, np.ndarray]:
            parents = sections[name]['parents']
            if parents is None:
                raise ValueError(f'Region {name!r} has no parent elements')
            return relabel[sections[name]['connectivity']], np.asarray(parents)[0].astype(np.int64)

        tip, tip_parent = quads(BLADE_TIP)
        casing, casing_parent = quads(SHROUD_PASSAGE)
        march = march_tip_columns(hexa, new_coords, tip, tip_parent, casing, margin=margin)
        band = np.zeros(len(casing), dtype=bool)
        band[march['casing_index']] = True

        regions, names = [], {}
        for name in faces:
            if name in dropped:
                continue
            if name == SHROUD_PASSAGE:
                names[name] = region_name(name)
                regions.append((names[name], cfx5_face_pairs(hexa, casing[~band], casing_parent[~band])))
                regions.append((TIPBAND, cfx5_face_pairs(hexa, casing[band], casing_parent[band])))
                continue
            conn, parents = quads(name)
            names[name] = region_name(name)
            regions.append((names[name], cfx5_face_pairs(hexa, conn, parents)))
        cfx5 = work / 'split.cfx5'
        write_cfx5(cfx5, new_coords, hexa, regions)
        if out_gtm.exists():
            out_gtm.unlink()
        _run([_tool(cfx_bin_dir, 'cfx5gtmconv'), '-o', '-ig', '-n -D', '-icem', str(cfx5), str(out_gtm)], work)

        layers, normal, centroid = march['layers'], march['normal_gap'] * 1e3, march['centroid_gap'] * 1e3
        report = {
            'version': METHOD_VERSION, 'gtm': str(gtm), 'split_gtm': str(out_gtm),
            'nodes': int(len(new_coords)), 'hexahedra': int(len(hexa)), 'volume_sections': volumes,
            'face_sections': faces, 'glued_sections': dropped, 'regions': names,
            'faces': {name: int(len(pairs)) for name, pairs in regions},
            'blade_tip_faces': int(len(tip)), 'tipband_faces': int(band.sum()),
            'casing_faces': int((~band).sum()),
            'layers': {'min': int(layers.min()), 'max': int(layers.max()), 'mean': float(layers.mean())},
            # hTip: normal distance of the blade-tip nodes from the casing quad they face
            'h_tip_mm': {'mean': float(normal.mean()), 'min': float(normal.min()), 'max': float(normal.max())},
            'h_tip_centroid_mm': {'mean': float(centroid.mean()), 'min': float(centroid.min()),
                                  'max': float(centroid.max())},
        }
        if verify:
            report['verified'] = verify_split_mesh(out_gtm, cfx_bin_dir, work / 'verify', report)
        report['elapsed_s'] = time.time() - started
        return report
    finally:
        if not keep_temp:
            shutil.rmtree(work, ignore_errors=True)


def _collapse_split_primitives(counts: dict[str, tuple[str, int]],
                               expected: dict[str, int]) -> tuple[dict[str, int], dict[str, list[str]]]:
    """Fold ``GetMesh -D`` disconnected 2D sub-primitives (``<NAME> A``, ``<NAME> B``) into their composite."""
    faces: dict[str, int] = {}
    composites: dict[str, list[str]] = {}
    for name, (kind, count) in counts.items():
        if kind != 'quad':
            continue
        owner = name.replace(' ', '_')
        if owner not in expected:
            match = re.fullmatch(r'(.+) ([A-Z]+)', name)
            if match and match.group(1).replace(' ', '_') in expected:
                owner = match.group(1).replace(' ', '_')
                composites.setdefault(owner, []).append(name)
        faces[owner] = faces.get(owner, 0) + count
    return faces, composites


def verify_split_mesh(gtm: Path, cfx_bin_dir: str | Path, work: Path, report: dict[str, Any]) -> dict[str, Any]:
    """Re-export the written mesh: every named region and the 1:1 band must survive the conversion."""
    work.mkdir(parents=True, exist_ok=True)
    counts = section_counts(export_cgns(gtm, cfx_bin_dir, work))
    faces, composites = _collapse_split_primitives(counts, report['faces'])
    volume = sum(count for kind, count in counts.values() if kind == 'hexa')
    problems = [f'{name}: {faces.get(name)} faces after conversion, {written} written'
                for name, written in report['faces'].items() if faces.get(name) != written]
    problems += [f'unexpected region {name}' for name in sorted(set(faces) - set(report['faces']))]
    if faces.get(TIPBAND) != report['blade_tip_faces']:
        problems.append(f'{TIPBAND} has {faces.get(TIPBAND)} faces, {BLADE_TIP} {report["blade_tip_faces"]}')
    if volume != report['hexahedra']:
        problems.append(f'{volume} hexahedra after conversion, {report["hexahedra"]} written')
    if problems:
        raise ValueError('Split mesh did not survive cfx5gtmconv: ' + '; '.join(problems))
    return {'regions': len(faces), 'hexahedra': volume, 'tipband_faces': faces[TIPBAND],
            'region_faces': faces, 'split_composites': composites}


# --------------------------------------------------------------------------
# CCL binding
# --------------------------------------------------------------------------
#: The verified slip / creep / temperature-jump set, injected when the template
#: lacks a name. hTip, sigmaV, sigmaT and omega are always set from the case.
EXPRESSIONS = {
    'ATJump': '((2 - sigmaT) / sigmaT) * (2 * gammaHe3 / (gammaHe3 + 1)) * (1 / PrHe3) * '
              '(lambdaMfp / (1 + lambdaMfp / hTip))',
    'BKDenom': 'max(1 - bBK * KnTip, 1.0E-6)',
    'BKSlipDrag': 'muLocal / max(BKSlipLength, 1.0E-12 [m])',
    'BKSlipLength': 'CSlip * lambdaMfp / BKDenom',
    'CSlip': '(2 - sigmaV) / sigmaV',
    'CpHe3': 'gammaHe3 / (gammaHe3 - 1) * RspecHe3',
    'CreepCoeff': '0.75 * muLocal / (rhoLocal * TLocal)',
    'GradTX': 'Temperature.Gradient X',
    'GradTY': 'Temperature.Gradient Y',
    'GradTZ': 'Temperature.Gradient Z',
    'KnTip': 'lambdaMfp / hTip',
    'MHe3': '3.0160293E-3 [kg mol^-1]',
    'PrHe3': '0.67',
    'Ramp': 'min(1, max(0, (aitern - 100) / 100))',
    'RspecHe3': 'Ru / MHe3',
    'Ru': '8.314462618 [J mol^-1 K^-1]',
    'ShroudMaxShear': '3 [Pa]',
    'ShroudRawShearMag': 'Ramp * BKSlipDrag * ShroudSlipMag',
    'ShroudSafeShearMag': 'min(ShroudRawShearMag, ShroudMaxShear)',
    'ShroudScaleFactor': 'ShroudSafeShearMag / ShroudSlipMag',
    'ShroudShearX': '-1 * ShroudScaleFactor * SlipUShroud',
    'ShroudShearY': '-1 * ShroudScaleFactor * SlipVShroud',
    'ShroudShearZ': '-1 * ShroudScaleFactor * SlipWShroud',
    'ShroudSlipMag': 'sqrt(SlipUShroud^2 + SlipVShroud^2 + SlipWShroud^2) + 1.0E-6 [m s^-1]',
    'SlipUShroud': 'Velocity u - (omega * y) - UCreep',
    'SlipUTip': 'Velocity u - UCreep',
    'SlipVShroud': 'Velocity v - (-omega * x) - VCreep',
    'SlipVTip': 'Velocity v - VCreep',
    'SlipWShroud': 'Velocity w - WCreep',
    'SlipWTip': 'Velocity w - WCreep',
    'TLocal': 'max(Temperature, 1.0 [K])',
    'TipMaxShear': '8 [Pa]',
    'TipRawShearMag': 'Ramp * BKSlipDrag * TipVelMag',
    'TipSafeShearMag': 'min(TipRawShearMag, TipMaxShear)',
    'TipScaleFactor': 'TipSafeShearMag / TipVelMag',
    'TipShearX': '-1 * TipScaleFactor * SlipUTip',
    'TipShearY': '-1 * TipScaleFactor * SlipVTip',
    'TipShearZ': '-1 * TipScaleFactor * SlipWTip',
    'TipVelMag': 'sqrt(SlipUTip^2 + SlipVTip^2 + SlipWTip^2) + 1.0E-6 [m s^-1]',
    'TwallJump': 'min(max(TwallRaw, TwallMin), TwallMax)',
    'TwallJumpShroud': 'min(max(TwallRawShroud, TwallMin), TwallMax)',
    'TwallMax': '30.0 [K]',
    'TwallMin': '4.0 [K]',
    'TwallRaw': 'c0 + c1*rLocal + c2*zLocal + c3*rLocal^2 + c4*rLocal*zLocal + c5*zLocal^2',
    'TwallRawShroud': 'R1 Shroud.Temperature(x,y,z)',
    'UCreep': 'CreepCoeff * GradTX',
    'VCreep': 'CreepCoeff * GradTY',
    'WCreep': 'CreepCoeff * GradTZ',
    'bBK': '-1',
    'c0': '-699.716545921922 [K]',
    'c1': '3706.44056655496 [K m^-1]',
    'c2': '3297.52700508947 [K m^-1]',
    'c3': '182.08239050946 [K m^-2]',
    'c4': '-17019.3636969885 [K m^-2]',
    'c5': '-1815.1174331011 [K m^-2]',
    'gammaHe3': '1.6666667',
    'hJump': 'min(max(hJumpRaw, 1.0E-6 [W m^-2 K^-1]), 1.0E8 [W m^-2 K^-1])',
    'hJumpRaw': 'kJump / max(ATJump, 1.0E-12 [m])',
    'kJump': 'muLocal * CpHe3 / PrHe3',
    'lambdaMfp': 'muLocal / pAbs * sqrt((3.141592653 * Ru * TLocal) / (2 * MHe3))',
    'muLocal': 'Dynamic Viscosity',
    'pAbs': 'max(Pressure, pFloor)',
    'pFloor': '1 [Pa]',
    'rLocal': 'max(sqrt(x^2 + y^2), 1.0E-6 [m])',
    'rhoLocal': 'max(pAbs / (RspecHe3 * TLocal), 1.0E-12 [kg m^-3])',
    'zLocal': 'z',
}
SET_EXPRESSIONS = ('hTip', 'sigmaV', 'sigmaT', 'omega')

SLIP_WALL = '''BOUNDARY CONDITIONS:
  HEAT TRANSFER:
    Heat Transfer Coefficient = hJump
    Option = Heat Transfer Coefficient
    Outside Temperature = {temperature}
  END
  MASS AND MOMENTUM:
    Option = Specified Shear
    SHEAR STRESS:
      Option = Cartesian Components
      xValue = {shear}X
      yValue = {shear}Y
      zValue = {shear}Z
    END
  END
  WALL ROUGHNESS:
    Option = Smooth Wall
  END
END
'''
NO_SLIP_COUNTER_ROTATING = '''MASS AND MOMENTUM:
  Option = No Slip Wall
  WALL VELOCITY:
    Option = Counter Rotating Wall
  END
END
'''
WALL_BOUNDARY = '''BOUNDARY: {name}
  Boundary Type = WALL
  Coord Frame = Coord 0
  Frame Type = Rotating
  Location = {location}
  Use Profile Data = False
END
'''
PROFILE_FUNCTION = '''FUNCTION: {name}
  Argument Units = [m], [m], [m]
  Option = Profile Data
  Spatial Fields = x, y, z
  DATA FIELD: Temperature
    Field Name = Temperature
    Parameter List = {parameters}
    Result Units = [K]
  END
  DATA SOURCE:
    File Name = {path}
    Option = From File
  END
END
'''
PROFILE_PARAMETERS = ('Fixed Temperature,Opening Temperature,Outside Temperature,Static Temperature,'
                      'Stationary Frame Total Temperature,Total Temperature')
#: Which wall condition each tip boundary must end up with.
ROLES = {'shroudtip': ('TwallJumpShroud', 'ShroudShear'), 'bladetip': ('TwallJump', 'TipShear')}


def _words(name: str) -> list[str]:
    return name.casefold().split()


def map_region(item: str, sections: list[str]) -> list[str]:
    """CGNS sections meant by a CFX-Pre location name.

    CFX-Pre names a TurboGrid face either way round (``INBlock HUB`` and
    ``HUB INBlock``), composites by prefix (``BLD HIGH`` is ``BLD HIGH GEO
    HIGH`` + ``BLD HIGH GEO LOW``) and drops the block of the GGI sides
    (``SHROUD TIP GGI SIDE 1`` is ``... SIDE 1 Passage``).
    """
    words = _words(item)
    exact = [s for s in sections if sorted(_words(s)) == sorted(words)]
    if len(exact) == 1:
        return exact
    if len(exact) > 1:
        raise TipCorrectionError(f'Location {item!r} matches several mesh regions: {", ".join(exact)}')
    prefixed = [s for s in sections if len(_words(s)) > len(words) and _words(s)[:len(words)] == words]
    if prefixed:
        return prefixed
    raise TipCorrectionError(f'Location {item!r} matches no region of the mesh ({", ".join(sections)})')


def read_profile_header(path: str | Path) -> dict[str, Any]:
    """Name and fields of a CFX profile CSV ([Name], [Spatial Fields], [Data])."""
    target = Path(path)
    if not target.is_file():
        raise ValueError(f'profile file not found: {target}')
    sections: dict[str, list[str]] = {}
    current = None
    with open(target, encoding='utf-8-sig', errors='replace') as handle:
        for line in handle:
            stripped = line.strip()
            if re.fullmatch(r'\[[^\]]+\]', stripped):
                current = stripped[1:-1].strip().casefold()
                sections[current] = []
                if current == 'data':
                    sections[current].append(next(handle, '').strip())
                    break
            elif current and stripped:
                sections[current].append(stripped)
    name = (sections.get('name') or [''])[0]
    spatial = [part.strip().casefold() for part in ','.join(sections.get('spatial fields', [])).split(',') if part.strip()]
    columns = [part.strip() for part in (sections.get('data') or [''])[0].split(',') if part.strip()]
    if not name or spatial != ['x', 'y', 'z']:
        raise ValueError(f'{target} is not a CFX profile with [Name] and [Spatial Fields] x, y, z')
    if not any(column.split('[')[0].strip() == 'Temperature' for column in columns):
        raise ValueError(f'{target} has no Temperature column')
    units = [re.sub(r'\s', '', column[column.find('['):]) for column in columns[:3]]
    if units != ['[m]'] * 3:
        raise ValueError(f'{target}: x, y, z must be in [m] (found {", ".join(columns[:3])})')
    return {'name': name, 'columns': columns}


def _boundaries(domain: CclBlock) -> list[CclBlock]:
    return domain.blocks('BOUNDARY')


def _set_conditions(boundary: CclBlock, text: str) -> None:
    conditions = boundary.block('BOUNDARY CONDITIONS')
    new = ccl_block(text, boundary.child_indent())
    if conditions is None:
        boundary.insert_before(new)
    else:
        boundary.replace(conditions, new)


def _function_name(value: str | None) -> str | None:
    match = re.match(r'^\s*(.+?)\s*\.\s*Temperature\s*\(', value or '')
    return match[1] if match else None


def _quantity_mm(value: str) -> float | None:
    match = re.fullmatch(r'\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*\[\s*(mm|m|micron|cm)\s*\]\s*', value or '')
    if not match:
        return None
    return float(match[1]) * {'mm': 1.0, 'm': 1e3, 'cm': 10.0, 'micron': 1e-3}[match[2]]


def bind_tip_correction(ccl: str, mesh: dict[str, Any], settings: TipClearanceSettings, *, definition: str | Path,
                        profile_csv: str = '', h_tip_mm: float | None = None) -> tuple[str, dict[str, Any]]:
    """The CFX-Pre CCL rebound to the split mesh with the tip slip correction.

    ``mesh`` is the split report. Every boundary location is mapped to the split
    regions; the casing wall gets ``SHROUD_Passage`` and stays a counter-rotating
    no-slip wall (its heat transfer and roughness are kept); ``shroudtip`` is
    bound to ``Shroud_TipBand`` and ``bladetip`` to the blade tip, both with the
    slip and temperature-jump conditions. Every face region must end up in
    exactly one boundary, so nothing falls back to CFX's default wall.
    """
    root = parse_ccl(ccl)
    flow = root.blocks('FLOW')
    if len(flow) != 1:
        raise TipCorrectionError(f'Expected one FLOW block, found {len(flow)}')
    domains = flow[0].blocks('DOMAIN')
    if len(domains) != 1:
        raise TipCorrectionError(f'The tip correction supports one domain, found {len(domains)}')
    domain = domains[0]
    volumes = list(mesh['volume_sections'])
    items = locations(domain.get('Location'))
    mapped_volumes = sorted({s for item in items for s in map_region(item, volumes)})
    if mapped_volumes != sorted(volumes):
        raise TipCorrectionError(f'Domain location {domain.get("Location")!r} does not cover the mesh volumes '
                                 f'{", ".join(volumes)}')
    domain.set('Location', FLUID_REGION)

    kept = [s for s in mesh['face_sections'] if s not in mesh['glued_sections']]
    names = mesh['regions']
    blade_tip, casing = names[BLADE_TIP], names[SHROUD_PASSAGE]
    shroud = {names[s] for s in kept if _words(s)[0] == 'shroud' and 'tip' not in _words(s)}
    bound: dict[str, list[str]] = {}
    for boundary in _boundaries(domain):
        regions = [names[s] for item in locations(boundary.get('Location')) for s in map_region(item, kept)]
        bound[boundary.label] = list(dict.fromkeys(regions))

    walls = [b for b in _boundaries(domain) if b.get('Boundary Type') == 'WALL']
    tip_boundary = next((b for b in walls if b.label == 'shroudtip'), None)
    casing_walls = [b for b in walls if b is not tip_boundary and set(bound[b.label]) & (shroud - {casing})]
    if tip_boundary is None and len(casing_walls) == 1:
        # A template that already slips the whole passage casing under another name.
        alone = [b for b in walls if b not in casing_walls and bound[b.label] == [casing]]
        tip_boundary = alone[0] if len(alone) == 1 else None
    if not casing_walls:
        casing_walls = [b for b in walls if b is not tip_boundary and casing in bound[b.label]]
    if len(casing_walls) != 1:
        raise TipCorrectionError('Expected exactly one casing wall boundary (SHROUD INBlock/OUTBlock/Passage), found '
                                 + (', '.join(b.label for b in casing_walls) or 'none'))
    casing_wall = casing_walls[0]
    for boundary in _boundaries(domain):
        if boundary not in (casing_wall, tip_boundary) and casing in bound[boundary.label]:
            raise TipCorrectionError(f'Boundary {boundary.label!r} also holds {SHROUD_PASSAGE}; '
                                     'only the casing wall and shroudtip may')
    wall_regions = [r for r in bound[casing_wall.label] if r != TIPBAND]
    if casing not in wall_regions:
        wall_regions.append(casing)
    bound[casing_wall.label] = wall_regions
    casing_wall.set('Location', ','.join(wall_regions))
    momentum = casing_wall.block('BOUNDARY CONDITIONS')
    if momentum is None:
        raise TipCorrectionError(f'Casing wall {casing_wall.label!r} has no BOUNDARY CONDITIONS')
    old = momentum.block('MASS AND MOMENTUM')
    new = ccl_block(NO_SLIP_COUNTER_ROTATING, momentum.child_indent())
    if old is None:
        momentum.insert_before(new)
    else:
        momentum.replace(old, new)

    # The blade tip gets its own boundary; any other boundary drops it.
    holders = [b for b in _boundaries(domain) if blade_tip in bound[b.label]]
    blade_boundary = next((b for b in holders if bound[b.label] == [blade_tip]), None)
    for boundary in holders:
        if boundary is not blade_boundary:
            bound[boundary.label] = [r for r in bound[boundary.label] if r != blade_tip]
            if not bound[boundary.label]:
                raise TipCorrectionError(f'Boundary {boundary.label!r} would be left without a location')
            boundary.set('Location', ','.join(bound[boundary.label]))
    anchor = domain.block('DOMAIN MODELS')
    if blade_boundary is None:
        blade_boundary = ccl_block(WALL_BOUNDARY.format(name='bladetip', location=blade_tip), domain.child_indent())
        domain.insert_before(blade_boundary, anchor)
    bound[blade_boundary.label] = [blade_tip]
    blade_boundary.set('Location', blade_tip)
    _set_conditions(blade_boundary, SLIP_WALL.format(temperature='TwallJump', shear='TipShear'))

    if tip_boundary is None:
        tip_boundary = ccl_block(WALL_BOUNDARY.format(name='shroudtip', location=TIPBAND), domain.child_indent())
        domain.insert_before(tip_boundary, anchor)
    bound[tip_boundary.label] = [TIPBAND]
    tip_boundary.set('Location', TIPBAND)
    _set_conditions(tip_boundary, SLIP_WALL.format(temperature='TwallJumpShroud', shear='ShroudShear'))

    for boundary in _boundaries(domain):
        boundary.set('Location', ','.join(bound[boundary.label]))
    expected = set(names.values()) | {TIPBAND}
    held = [r for b in _boundaries(domain) for r in bound[b.label]]
    duplicated = sorted({r for r in held if held.count(r) > 1})
    missing = sorted(expected - set(held))
    extra = sorted(set(held) - expected)
    if duplicated or missing or extra:
        raise TipCorrectionError('Boundary locations do not cover the split mesh exactly once: '
                                 + '; '.join(f'{label} {", ".join(v)}' for label, v in
                                             (('in several boundaries:', duplicated), ('in none:', missing),
                                              ('not in the mesh:', extra)) if v))

    # Rotation: omega in the slip velocity must be the domain's own speed about z.
    models = domain.block('DOMAIN MODELS')
    motion = models.block('DOMAIN MOTION') if models else None
    speed = motion.get('Angular Velocity') if motion else None
    axis = motion.block('AXIS DEFINITION').get('Rotation Axis') if motion and motion.block('AXIS DEFINITION') else None
    if motion is None or motion.get('Option') != 'Rotating' or not speed:
        raise TipCorrectionError('The domain is not a rotating domain with an Angular Velocity')
    if axis != 'Coord 0.3':
        raise TipCorrectionError(f'The slip velocity assumes rotation about z (Coord 0.3), not {axis!r}')

    library = root.block('LIBRARY')
    cel = library.block('CEL') if library else None
    expressions = cel.block('EXPRESSIONS') if cel else None
    if expressions is None:
        raise TipCorrectionError('The definition has no LIBRARY > CEL > EXPRESSIONS block')
    present = expressions.params()
    injected = [name for name in EXPRESSIONS if name not in present]
    for name in injected:
        expressions.set(name, EXPRESSIONS[name])
    if h_tip_mm is None:
        h_tip_mm = float(mesh['h_tip_mm']['mean'])
    if not math.isfinite(h_tip_mm) or h_tip_mm <= 0:
        raise TipCorrectionError(f'Measured tip gap {h_tip_mm!r} mm is not positive')
    h_text = f'{h_tip_mm:.6g} [mm]'
    expressions.set('hTip', h_text)
    expressions.set('sigmaV', f'{settings.sigma_v:g}')
    expressions.set('sigmaT', f'{settings.sigma_t:g}')
    if speed.strip() != 'omega':
        expressions.set('omega', speed.strip())

    profile = _bind_shroud_temperature(cel, expressions, settings, profile_csv)

    simulation = root.block('SIMULATION CONTROL')
    run = None
    if simulation is not None:
        execution = simulation.block('EXECUTION CONTROL')
        run = execution.block('RUN DEFINITION') if execution else None
    if run is not None:
        run.set('Solver Input File', str(definition).replace('\\', '/'))

    details = {'boundaries': {'casing_wall': casing_wall.label, 'shroudtip': tip_boundary.label,
                              'bladetip': blade_boundary.label},
               'locations': {label: list(v) for label, v in bound.items()},
               'h_tip': h_text, 'h_tip_mm': h_tip_mm, 'sigma_v': settings.sigma_v, 'sigma_t': settings.sigma_t,
               'omega': expressions.get('omega'), 'angular_velocity': speed.strip(),
               'injected_expressions': injected, 'shroud_wall_temperature': settings.shroud_wall_temperature,
               'profile': profile}
    return render_ccl(root), details


def _bind_shroud_temperature(cel: CclBlock, expressions: CclBlock, settings: TipClearanceSettings,
                             profile_csv: str) -> dict[str, Any]:
    referenced = _function_name(expressions.get('TwallRawShroud'))
    function = cel.block('FUNCTION', referenced) if referenced else None
    if settings.shroud_wall_temperature == 'tip_polynomial':
        expressions.set('TwallRawShroud', 'TwallRaw')
        if function is not None and not any(f'{referenced}.' in value for key, value in expressions.params().items()):
            cel.remove(function)
        return {'source': 'tip_polynomial', 'file': None}
    if profile_csv:
        header = read_profile_header(profile_csv)
        name, path = header['name'], str(profile_csv).replace('\\', '/')
        target = cel.block('FUNCTION', name)
        if target is None and function is not None:
            # CFX matches the profile by its [Name]; follow the file's name.
            target = function
            target.rename(f'FUNCTION: {name}')
        if target is None:
            target = ccl_block(PROFILE_FUNCTION.format(name=name, path=path, parameters=PROFILE_PARAMETERS),
                               cel.child_indent())
            cel.insert_after(target, expressions)
        source = target.block('DATA SOURCE')
        if source is None:
            raise TipCorrectionError(f'FUNCTION {name!r} has no DATA SOURCE block')
        source.set('File Name', path)
        source.set('Option', 'From File')
        expressions.set('TwallRawShroud', f'{name}.Temperature(x,y,z)')
        return {'source': 'profile', 'function': name, 'file': path, 'configured': True}
    if function is None:
        raise TipCorrectionError('TwallRawShroud uses no profile FUNCTION in the template; set '
                                 'paths.shroud_profile_csv or tip_clearance.shroud_wall_temperature = tip_polynomial')
    source = function.block('DATA SOURCE')
    path = source.get('File Name') if source else None
    if not path:
        raise TipCorrectionError(f'Profile FUNCTION {referenced!r} names no File Name')
    return {'source': 'profile', 'function': referenced, 'file': path, 'configured': False}


def check_tip_definition(ccl: str, details: dict[str, Any]) -> list[str]:
    """Problems in the CCL read back from the written definition (empty: as bound)."""
    problems: list[str] = []
    try:
        root = parse_ccl(ccl)
    except ValueError as exc:
        return [f'unreadable definition CCL: {exc}']
    domain = descend(root, 'FLOW', 'DOMAIN')
    cel = descend(root, 'LIBRARY', 'CEL')
    if domain is None or descend(cel, 'EXPRESSIONS') is None:
        return ['definition CCL has no domain or no expressions']
    if domain.get('Location') != FLUID_REGION:
        problems.append(f'domain location {domain.get("Location")!r}')
    labels = details['boundaries']
    for label, regions in details['locations'].items():
        boundary = domain.block('BOUNDARY', label)
        if boundary is None:
            problems.append(f'boundary {label!r} missing')
        elif sorted(locations(boundary.get('Location'))) != sorted(regions):
            problems.append(f'{label} location {boundary.get("Location")!r}, expected {",".join(regions)}')
    for role, (temperature, shear) in ROLES.items():
        conditions = descend(domain, ('BOUNDARY', labels[role]), 'BOUNDARY CONDITIONS')
        heat = descend(conditions, 'HEAT TRANSFER')
        momentum = descend(conditions, 'MASS AND MOMENTUM')
        stress = descend(momentum, 'SHEAR STRESS')
        roughness = descend(conditions, 'WALL ROUGHNESS')
        wanted = {'heat': heat is not None and heat.get('Outside Temperature') == temperature
                  and heat.get('Heat Transfer Coefficient') == 'hJump',
                  'shear': momentum is not None and momentum.get('Option') == 'Specified Shear' and stress is not None
                  and [stress.get(f'{axis}Value') for axis in 'xyz'] == [f'{shear}{a}' for a in 'XYZ'],
                  'smooth wall': roughness is not None and roughness.get('Option') == 'Smooth Wall'}
        problems += [f'{labels[role]}: {name} condition not applied' for name, ok in wanted.items() if not ok]
    momentum = descend(domain, ('BOUNDARY', labels['casing_wall']), 'BOUNDARY CONDITIONS', 'MASS AND MOMENTUM')
    velocity = descend(momentum, 'WALL VELOCITY')
    if not (momentum is not None and momentum.get('Option') == 'No Slip Wall' and velocity is not None
            and velocity.get('Option') == 'Counter Rotating Wall'):
        problems.append(f'{labels["casing_wall"]} is not a counter-rotating no-slip wall')
    expressions = descend(cel, 'EXPRESSIONS').params()
    profile = details.get('profile') or {}
    if profile.get('source') == 'tip_polynomial' and expressions.get('TwallRawShroud') != 'TwallRaw':
        problems.append('TwallRawShroud does not use the blade-tip polynomial TwallRaw')
    if profile.get('source') == 'profile':
        source = descend(cel, ('FUNCTION', profile.get('function')), 'DATA SOURCE')
        if _function_name(expressions.get('TwallRawShroud')) != profile.get('function'):
            problems.append(f'TwallRawShroud does not read profile {profile.get("function")!r}')
        if source is None or source.get('File Name') != profile.get('file'):
            problems.append(f'profile FUNCTION {profile.get("function")!r} does not read {profile.get("file")}')
    measured = _quantity_mm(expressions.get('hTip', ''))
    if measured is None or not math.isclose(measured, details['h_tip_mm'], rel_tol=1e-5):
        problems.append(f'hTip = {expressions.get("hTip")!r}, expected {details["h_tip"]}')
    for name, value in (('sigmaV', details['sigma_v']), ('sigmaT', details['sigma_t'])):
        try:
            if not math.isclose(float(expressions.get(name, 'nan')), float(value), rel_tol=1e-9):
                problems.append(f'{name} = {expressions.get(name)!r}, expected {value:g}')
        except ValueError:
            problems.append(f'{name} = {expressions.get(name)!r} is not a number')
    if expressions.get('omega') != details['omega']:
        problems.append(f'omega = {expressions.get("omega")!r}, expected {details["omega"]!r}')
    missing = [name for name in EXPRESSIONS if name not in expressions]
    if missing:
        problems.append('missing expressions: ' + ', '.join(missing))
    return problems


# --------------------------------------------------------------------------
# CFX stage: base definition -> tip-corrected definition
# --------------------------------------------------------------------------
Runner = Callable[[list[str], Path, Path], int]


def _cfx_exe(cfx_bin_dir: str | Path, name: str) -> Path:
    return Path(cfx_bin_dir) / f'{name}.exe'


def prepare_tip_definition(work: Path, *, base_def: Path, mesh: Path, final_def: Path, cfx_bin_dir: str | Path,
                           correction: TipCorrection, run: Runner) -> dict[str, Any]:
    """Split ``mesh``, bind the CCL of ``base_def`` and write ``final_def``; return the evidence.

    Every external step runs through ``run(command, cwd, log)`` so stop requests
    and logs behave like the other CFX stages.
    """
    work = Path(work)
    python, source = find_split_python(correction.split_python, str(cfx_bin_dir))
    if not python:
        raise TipCorrectionError('No Python with h5py for the Shroud_TipBand split; set paths.tip_split_python')
    for name in ('cfx5cmds', 'cfx5gtmconv', 'cfx5export'):
        if not _cfx_exe(cfx_bin_dir, name).is_file():
            raise TipCorrectionError(f'Missing CFX executable: {_cfx_exe(cfx_bin_dir, name)}')
    base_ccl = work / 'tip_base.ccl'
    split_gtm = work / 'Impeller_Mesh_ShroudTipBand.gtm'
    report_path = work / 'tipband_report.json'
    bound_ccl = work / 'tip_correction.ccl'
    check_ccl = work / 'tip_definition_check.ccl'
    for stale in (base_ccl, split_gtm, report_path, bound_ccl, check_ccl, final_def):
        if stale.exists():
            stale.unlink()

    def step(command: list[str], log: str, produces: Path, what: str) -> None:
        code = run([str(part) for part in command], work, work / log)
        if code != 0 or not produces.is_file():
            raise TipCorrectionError(f'{what} failed (exit {code}); see {work / log}')

    step([_cfx_exe(cfx_bin_dir, 'cfx5cmds'), '-read', '-def', base_def, '-text', base_ccl],
         'tip_read_base.log', base_ccl, 'Reading the CFX-Pre definition')
    step([python, Path(__file__).resolve(), 'split', '--gtm', mesh, '--out-gtm', split_gtm,
          '--cfx-bin', cfx_bin_dir, '--report', report_path], 'tip_split.log', report_path, 'Shroud_TipBand split')
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if report.get('tipband_faces') != report.get('blade_tip_faces') or not split_gtm.is_file():
        raise TipCorrectionError(f'Split is not 1:1: {report.get("tipband_faces")} band faces, '
                                 f'{report.get("blade_tip_faces")} blade-tip faces')
    try:
        text, details = bind_tip_correction(base_ccl.read_text(encoding='utf-8', errors='replace'), report,
                                            correction.settings, definition=final_def,
                                            profile_csv=correction.profile_csv)
    except ValueError as exc:  # profile CSV problems
        raise TipCorrectionError(str(exc)) from exc
    if details['profile'].get('file') and not Path(details['profile']['file']).is_file():
        raise TipCorrectionError(f'Casing temperature profile not found: {details["profile"]["file"]}; set '
                                 'paths.shroud_profile_csv or use shroud_wall_temperature = tip_polynomial')
    bound_ccl.write_text(text, encoding='utf-8')
    step([_cfx_exe(cfx_bin_dir, 'cfx5gtmconv'), '-o', split_gtm, final_def, bound_ccl],
         'tip_definition.log', final_def, 'Writing the tip-corrected definition')
    step([_cfx_exe(cfx_bin_dir, 'cfx5cmds'), '-read', '-def', final_def, '-text', check_ccl],
         'tip_check.log', check_ccl, 'Reading back the tip-corrected definition')
    problems = check_tip_definition(check_ccl.read_text(encoding='utf-8', errors='replace'), details)
    if problems:
        raise TipCorrectionError('The written definition does not hold the tip correction: ' + '; '.join(problems))
    rpm = _rpm(details['angular_velocity'], root_expressions(text))
    return {'method': METHOD_VERSION, 'split_python': python, 'split_python_source': source,
            'split_mesh': split_gtm.name, 'report': report_path.name, 'layers': report['layers'],
            'h_tip_mm': report['h_tip_mm'], 'h_tip_centroid_mm': report.get('h_tip_centroid_mm'),
            'faces': {'blade_tip': report['blade_tip_faces'], 'tipband': report['tipband_faces'],
                      'casing': report['casing_faces']},
            'verified': report.get('verified'), 'binding': details, 'definition_rpm': rpm,
            'declared_rpm': correction.declared_rpm}


def root_expressions(ccl: str) -> dict[str, str]:
    try:
        return parse_ccl(ccl).block('LIBRARY').block('CEL').block('EXPRESSIONS').params()
    except (AttributeError, ValueError):
        return {}


def _rpm(value: str, expressions: dict[str, str]) -> float | None:
    units = {'rev min^-1': 1.0, 'rev s^-1': 60.0, 'radian s^-1': 30.0 / math.pi, 'rad s^-1': 30.0 / math.pi,
             's^-1': 30.0 / math.pi}
    for _ in range(8):
        match = re.fullmatch(r'\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*\[\s*([^\]]+?)\s*\]\s*', value or '')
        if match:
            factor = units.get(' '.join(match[2].split()))
            return None if factor is None else float(match[1]) * factor
        if (value or '').strip() not in expressions:
            return None
        value = expressions[value.strip()]
    return None


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    split = sub.add_parser('split', help='Split Shroud_TipBand from a TurboGrid .gtm (needs h5py).')
    split.add_argument('--gtm', required=True)
    split.add_argument('--out-gtm', required=True)
    split.add_argument('--cfx-bin', required=True, help='CFX bin directory (cfx5gtmconv, cfx5export)')
    split.add_argument('--report', help='Write the evidence as JSON here')
    split.add_argument('--keep-temp', action='store_true')
    split.add_argument('--margin', type=float, default=0.005, help='Search margin around the blade tip [m]')
    layers = sub.add_parser('tst-layers', help='Show or set the shroud tip layer count of a TurboGrid state.')
    layers.add_argument('--tst', required=True)
    layers.add_argument('--set', type=int, dest='value')
    layers.add_argument('--out', help='Where to write the state with --set (never the input)')
    build = sub.add_parser('build-def', help='Build a tip-corrected definition from a CFX-Pre definition.')
    build.add_argument('--config', required=True, help='Config JSON (tip_clearance and paths are read)')
    build.add_argument('--base-def', required=True)
    build.add_argument('--gtm', required=True)
    build.add_argument('--out-def', required=True)
    args = parser.parse_args(argv)

    if args.command == 'split':
        report = split_shroud_tipband(args.gtm, args.out_gtm, args.cfx_bin, keep_temp=args.keep_temp,
                                      margin=args.margin)
        text = json.dumps(report, indent=2)
        if args.report:
            Path(args.report).write_text(text, encoding='utf-8')
        print(text)
        return 0
    if args.command == 'tst-layers':
        source = Path(args.tst).read_bytes().decode('utf-8-sig')
        print(json.dumps(read_tip_layers(source), indent=2))
        if args.value is not None:
            if not args.out or Path(args.out).resolve() == Path(args.tst).resolve():
                parser.error('--set needs --out naming a new file')
            Path(args.out).write_text(apply_tip_layers(source, args.value), encoding='utf-8', newline='')
            print(f'Wrote {args.out} with {TIP_LAYER_KEY} = {args.value}')
        return 0
    from blade_shape_local_config import apply_local_paths  # repository checkout, not the ANSYS CPython
    config = apply_local_paths(json.loads(Path(args.config).read_text(encoding='utf-8')), args.config)
    correction = correction_for(config) or TipCorrection(
        TipClearanceSettings(**{**TipClearanceSettings.from_config(config).to_dict(), 'slip_correction': True}),
        str(config['paths'].get('shroud_profile_csv') or ''), str(config['paths'].get('tip_split_python') or ''))
    out = Path(args.out_def).resolve()

    def run(command: list[str], cwd: Path, log: Path) -> int:
        with open(log, 'w', encoding='utf-8', errors='replace') as handle:
            handle.write('COMMAND: ' + ' '.join(command) + '\n\n')
            handle.flush()
            return subprocess.run(command, cwd=cwd, stdout=handle, stderr=subprocess.STDOUT).returncode
    evidence = prepare_tip_definition(out.parent, base_def=Path(args.base_def).resolve(), mesh=Path(args.gtm).resolve(),
                                      final_def=out, cfx_bin_dir=config['paths']['cfx_bin_dir'],
                                      correction=correction, run=run)
    print(json.dumps(evidence, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
