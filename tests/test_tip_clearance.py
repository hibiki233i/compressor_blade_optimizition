"""Tip clearance: TurboGrid tip layers, the Shroud_TipBand march and the slip CCL binding.

Offline only. ``fixtures/tip_production_definition.ccl`` is the cfx5cmds read-back
of a CFX 25.1 production definition, trimmed to the blocks the binding touches
(materials, interfaces and solver controls removed, machine paths neutralised).
"""
from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import blade_shape_active_learning as b
import blade_shape_cfx_runner as cfx
import blade_shape_tip_clearance as tip
from blade_shape_signature import geometry_signature, physical_inputs, physical_signature
from tests.cfx_output_samples import output as cfx_output

ROOT = Path(__file__).resolve().parent.parent
PRODUCTION = (ROOT / 'tests' / 'fixtures' / 'tip_production_definition.ccl').read_text(encoding='utf-8')
#: CGNS sections of a TurboGrid passage mesh, as cfx5export writes them
FACES = ['BLD HIGH GEO HIGH', 'BLD HIGH GEO LOW', 'BLD LOW GEO HIGH', 'BLD LOW GEO LOW', 'BLD SHROUD TIP',
         'HUB INBlock', 'HUB OUTBlock', 'HUB Passage', 'INFLOW INBlock', 'INFLOW OUTBlock', 'INFLOW Passage',
         'OUTFLOW INBlock', 'OUTFLOW OUTBlock', 'OUTFLOW Passage', 'PER1 INBlock', 'PER1 OUTBlock', 'PER1 Passage',
         'PER2 INBlock', 'PER2 OUTBlock', 'PER2 Passage', 'SHROUD INBlock', 'SHROUD OUTBlock', 'SHROUD Passage',
         'SHROUD TIP GGI SIDE 1 Passage', 'SHROUD TIP GGI SIDE 2 Passage']
GLUED = ['INFLOW Passage', 'OUTFLOW INBlock', 'OUTFLOW Passage', 'INFLOW OUTBlock']


def mesh_report(h_tip: float = 0.6995) -> dict:
    return {'volume_sections': ['Inlet', 'Outlet', 'Passage Main'], 'face_sections': list(FACES),
            'glued_sections': list(GLUED), 'regions': {s: tip.region_name(s) for s in FACES if s not in GLUED},
            'h_tip_mm': {'mean': h_tip, 'min': h_tip - .03, 'max': h_tip + .001},
            'layers': {'min': 10, 'max': 10, 'mean': 10.0}, 'blade_tip_faces': 3752, 'tipband_faces': 3752,
            'casing_faces': 11047, 'faces': {}}


ON = tip.TipClearanceSettings(slip_correction=True)

TST = """# State file created:  2026/10/10 18:36:56\r
BOUNDARY:SHROUD TIP\r
  Boundary Type = WALL\r
END\r
GEOMETRY:\r
  Tip Names For Blade Distance = ../BLADE SET/HUB TIP,../BLADE SET/SHROUD \\\r
TIP:x\r
END\r
MESH DATA:\r
  Number Of Constant Shroud Tip Elements = 0\r
  Number Of Hub Tip Elements = 4\r
  Number Of Shroud Tip Elements = 10\r
  Shroud Tip Distribution Option = Element Count and Size\r
  BLADE MESH DATA:Main blade\r
    Number Of Elements Across Shroud Tip = 22\r
    Override Shroud Tip Element Count Calculation = Off\r
  END\r
END\r
"""


class SettingsTests(unittest.TestCase):
    def test_defaults_and_validation(self):
        self.assertEqual(tip.TipClearanceSettings.from_config({}), tip.TipClearanceSettings())
        self.assertEqual(tip.TipClearanceSettings.from_config({'tip_clearance': None}), tip.TipClearanceSettings())
        for bad in ({'slip_correction': 1}, {'shroud_tip_layers': 1}, {'shroud_tip_layers': 101},
                    {'shroud_tip_layers': 10.0}, {'sigma_v': 0}, {'sigma_t': 1.2}, {'sigma_v': True},
                    {'shroud_wall_temperature': 'constant'}, {'unknown': 1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tip.TipClearanceSettings.from_config({'tip_clearance': bad})
        with self.assertRaisesRegex(ValueError, 'JSON object'):
            tip.TipClearanceSettings.from_config({'tip_clearance': []})

    def test_tracked_config_is_off_and_valid(self):
        config = json.loads((ROOT / 'blade_shape_config.json').read_text(encoding='utf-8'))
        self.assertEqual(tip.TipClearanceSettings.from_config(config), tip.TipClearanceSettings())
        self.assertIsNone(tip.correction_for(config))


class SignatureTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / 'blade_shape_config.json').read_text(encoding='utf-8'))

    def test_default_section_leaves_every_signature_unchanged(self):
        bare = copy.deepcopy(self.config)
        del bare['tip_clearance']
        for key in ('shroud_profile_csv', 'tip_split_python'):
            del bare['paths'][key]
        self.assertEqual(physical_signature(bare), physical_signature(self.config))
        self.assertEqual(geometry_signature(bare), geometry_signature(self.config))
        self.assertNotIn('tip_clearance', physical_inputs(self.config))
        # helper paths alone change nothing while the correction is off
        self.config['paths'].update(shroud_profile_csv='x.csv', tip_split_python='py.exe')
        self.assertEqual(physical_signature(bare), physical_signature(self.config))

    def test_layers_shape_the_mesh_and_the_correction_the_solution(self):
        base_physical, base_geometry = physical_signature(self.config), geometry_signature(self.config)
        layers = copy.deepcopy(self.config)
        layers['tip_clearance']['shroud_tip_layers'] = 12
        self.assertNotEqual(geometry_signature(layers), base_geometry)
        self.assertNotEqual(physical_signature(layers), base_physical)
        slip = copy.deepcopy(self.config)
        slip['tip_clearance']['slip_correction'] = True
        self.assertEqual(geometry_signature(slip), base_geometry)  # the mesh TurboGrid writes is the same
        self.assertNotEqual(physical_signature(slip), base_physical)
        sigma = copy.deepcopy(slip)
        sigma['tip_clearance']['sigma_v'] = 0.9
        self.assertNotEqual(physical_signature(sigma), physical_signature(slip))
        # the split Python is an environment choice, never part of the answer
        python = copy.deepcopy(slip)
        python['paths']['tip_split_python'] = 'C:/other/python.exe'
        self.assertEqual(physical_signature(python), physical_signature(slip))

    def test_profile_content_is_signed_as_an_asset(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / 'shroud.csv'
            csv.write_text('[Name]\nR1 Shroud\n')
            slip = copy.deepcopy(self.config)
            slip['tip_clearance']['slip_correction'] = True
            slip['paths']['shroud_profile_csv'] = str(csv)
            first = physical_inputs(slip)
            self.assertIn('shroud_profile_csv', first['assets'])
            csv.write_text('[Name]\nR1 Shroud\n# changed\n')
            self.assertNotEqual(physical_inputs(slip)['assets']['shroud_profile_csv'],
                                first['assets']['shroud_profile_csv'])
            slip['tip_clearance']['shroud_wall_temperature'] = 'tip_polynomial'
            self.assertNotIn('shroud_profile_csv', physical_inputs(slip)['assets'])


class TurboGridLayerTests(unittest.TestCase):
    def test_reads_the_mesh_data_count_not_the_blade_tip_settings(self):
        info = tip.read_tip_layers(TST)
        self.assertEqual((info['layers'], info['distribution'], info['constant_layers']),
                         (10, 'Element Count and Size', 0))
        missing = TST.replace('  Number Of Shroud Tip Elements = 10\r\n', '').replace(
            '  Shroud Tip Distribution Option = Element Count and Size\r\n', '')
        info = tip.read_tip_layers(missing)
        self.assertEqual((info['layers'], info['effective_layers'], info['distribution']), (None, 3, 'End Ratio'))
        with self.assertRaisesRegex(ValueError, 'MESH DATA'):
            tip.read_tip_layers('GEOMETRY:\nEND\n')

    def test_override_changes_exactly_one_line_and_keeps_crlf(self):
        out = tip.apply_tip_layers(TST, 14)
        self.assertEqual(tip.read_tip_layers(out)['layers'], 14)
        changed = [(a, b_) for a, b_ in zip(TST.splitlines(True), out.splitlines(True)) if a != b_]
        self.assertEqual(changed, [('  Number Of Shroud Tip Elements = 10\r\n', '  Number Of Shroud Tip Elements = 14\r\n')])
        inserted = tip.apply_tip_layers(TST.replace('  Number Of Shroud Tip Elements = 10\r\n', ''), 6)
        self.assertEqual(tip.read_tip_layers(inserted)['layers'], 6)
        self.assertIn('MESH DATA:\r\n  Number Of Shroud Tip Elements = 6\r\n', inserted)

    def test_override_is_refused_where_turbogrid_would_ignore_it(self):
        for layers in (1, 101, 10.0):
            with self.subTest(layers=layers), self.assertRaises(ValueError):
                tip.apply_tip_layers(TST, layers)
        with self.assertRaisesRegex(ValueError, 'does not take an element count'):
            tip.apply_tip_layers(TST.replace('Element Count and Size', 'Match Expansion'), 8)
        with self.assertRaisesRegex(ValueError, 'Constant'):
            tip.apply_tip_layers(TST.replace('Constant Shroud Tip Elements = 0', 'Constant Shroud Tip Elements = 8'), 8)

    def test_case_copy_keeps_bytes_and_the_template_stays(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            template = root / 'BaseMeshing.tst'
            template.write_bytes(b'\xef\xbb\xbf' + TST.replace('# State', '# \xe7\x8a\xb6\xe6\x80\x81 State').encode('latin-1'))
            before = template.read_bytes()
            self.assertEqual(tip.effective_turbogrid_template(template, None, root), template)
            copy_path = tip.effective_turbogrid_template(template, 12, root)
            self.assertNotEqual(copy_path, template)
            self.assertEqual(template.read_bytes(), before)
            self.assertEqual(copy_path.read_bytes(), before.replace(b'Tip Elements = 10', b'Tip Elements = 12'))
            self.assertEqual(tip.tip_layers_from_file(copy_path)['layers'], 12)


class CclTests(unittest.TestCase):
    def test_round_trip_is_byte_identical(self):
        for text in (PRODUCTION, PRODUCTION.replace('\n', '\r\n'), TST):
            self.assertEqual(tip.render_ccl(tip.parse_ccl(text)), text)

    def test_continuations_join_like_cfx(self):
        root = tip.parse_ccl('A:\n  Key = some/pa\\\n    th.def\n  Expr = (1 \\\n    / 2)\nEND\n')
        self.assertEqual(root.block('A').params(), {'Key': 'some/path.def', 'Expr': '(1 / 2)'})
        with self.assertRaises(ValueError):
            tip.parse_ccl('A:\n  B:\nEND\n')

    def test_location_names_map_to_cgns_sections(self):
        kept = [s for s in FACES if s not in GLUED]
        cases = {'INBlock HUB': ['HUB INBlock'], 'OUTFLOW OUTBlock': ['OUTFLOW OUTBlock'],
                 'OUTBlock OUTFLOW': ['OUTFLOW OUTBlock'], 'BLD HIGH': ['BLD HIGH GEO HIGH', 'BLD HIGH GEO LOW'],
                 'SHROUD TIP GGI SIDE 1': ['SHROUD TIP GGI SIDE 1 Passage'], 'BLD SHROUD TIP': ['BLD SHROUD TIP'],
                 'Passage SHROUD': ['SHROUD Passage']}
        for item, expected in cases.items():
            self.assertEqual(tip.map_region(item, kept), expected, item)
        with self.assertRaisesRegex(tip.TipCorrectionError, 'matches no region'):
            tip.map_region('ShroudTwall', kept)


class BindingTests(unittest.TestCase):
    def bind(self, text=PRODUCTION, settings=ON, **kwargs):
        return tip.bind_tip_correction(text, mesh_report(), settings, definition='C:\\case\\Impeller.def', **kwargs)

    def test_production_template_binds_the_band_and_keeps_the_casing_no_slip(self):
        out, details = self.bind()
        self.assertEqual(tip.check_tip_definition(out, details), [])
        self.assertTrue(tip.check_tip_definition(PRODUCTION, details))  # the unbound template fails the check
        root = tip.parse_ccl(out)
        domain = tip.descend(root, 'FLOW', 'DOMAIN')
        location = lambda label: domain.block('BOUNDARY', label).get('Location')
        self.assertEqual(domain.get('Location'), 'R1')
        self.assertEqual(location('R1 Shroud'), 'SHROUD_INBlock,SHROUD_OUTBlock,SHROUD_Passage')
        self.assertEqual(location('shroudtip'), 'Shroud_TipBand')
        self.assertEqual(location('bladetip'), 'BLD_SHROUD_TIP')
        self.assertEqual(location('R1 Blade'), 'BLD_HIGH_GEO_HIGH,BLD_HIGH_GEO_LOW,BLD_LOW_GEO_HIGH,BLD_LOW_GEO_LOW')
        self.assertEqual(location('R1 to R1 internal Side 2'), 'SHROUD_TIP_GGI_SIDE_2_Passage')
        momentum = tip.descend(domain, ('BOUNDARY', 'R1 Shroud'), 'BOUNDARY CONDITIONS', 'MASS AND MOMENTUM')
        self.assertEqual((momentum.get('Option'), momentum.block('WALL VELOCITY').get('Option')),
                         ('No Slip Wall', 'Counter Rotating Wall'))
        expressions = tip.descend(root, 'LIBRARY', 'CEL', 'EXPRESSIONS').params()
        self.assertEqual((expressions['hTip'], expressions['omega']), ('0.6995 [mm]', '10500 [rev min^-1]'))
        self.assertEqual(details['injected_expressions'], [])
        self.assertEqual(tip.descend(root, 'SIMULATION CONTROL', 'EXECUTION CONTROL', 'RUN DEFINITION')
                         .get('Solver Input File'), 'C:/case/Impeller.def')
        # only what the correction needs changed; the rest of the definition is byte-identical
        changed = [line for line in out.splitlines() if line not in PRODUCTION.splitlines()]
        self.assertTrue(all('Location' in line or 'hTip' in line or 'Solver Input File' in line for line in changed),
                        changed)

    def test_reference_template_gets_a_shroudtip_and_loses_the_casing_shear(self):
        casing_shear = PRODUCTION.replace(
            'Location = SHROUD INBlock,SHROUD OUTBlock\n', 'Location = INBlock SHROUD,OUTBlock SHROUD,Passage SHROUD\n')
        root = tip.parse_ccl(casing_shear)
        domain = tip.descend(root, 'FLOW', 'DOMAIN')
        domain.remove(domain.block('BOUNDARY', 'shroudtip'))
        momentum = tip.descend(domain, ('BOUNDARY', 'R1 Shroud'), 'BOUNDARY CONDITIONS')
        momentum.replace(momentum.block('MASS AND MOMENTUM'), tip.ccl_block(
            'MASS AND MOMENTUM:\n  Option = Specified Shear\n  SHEAR STRESS:\n    Option = Cartesian Components\n'
            '    xValue = ShroudShearX\n    yValue = ShroudShearY\n    zValue = ShroudShearZ\n  END\nEND\n',
            momentum.child_indent()))
        out, details = self.bind(tip.render_ccl(root))
        self.assertEqual(tip.check_tip_definition(out, details), [])
        self.assertEqual(details['locations']['shroudtip'], ['Shroud_TipBand'])
        self.assertIn('Coord Frame = Coord 0', out.split('BOUNDARY: shroudtip')[1].split('END')[0])

    def test_missing_slip_expressions_are_injected(self):
        root = tip.parse_ccl(PRODUCTION)
        expressions = tip.descend(root, 'LIBRARY', 'CEL', 'EXPRESSIONS')
        for line in [c for c in expressions.children if getattr(c, 'key', '') in ('TipShearX', 'ShroudSlipMag', 'c3')]:
            expressions.remove(line)
        out, details = self.bind(tip.render_ccl(root))
        self.assertEqual(sorted(details['injected_expressions']), ['ShroudSlipMag', 'TipShearX', 'c3'])
        self.assertEqual(tip.check_tip_definition(out, details), [])

    def test_casing_temperature_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / 'casing.csv'
            csv.write_text('[Name]\nCasing T\n\n[Spatial Fields]\nx, y, z\n\n[Data]\n'
                           'x [ m ], y [ m ], z [ m ], Temperature [ K ]\n0.1, 0, 0, 5\n')
            out, details = self.bind(profile_csv=str(csv))
            self.assertEqual(tip.check_tip_definition(out, details), [])
            root = tip.parse_ccl(out)
            self.assertIsNotNone(tip.descend(root, 'LIBRARY', 'CEL', ('FUNCTION', 'Casing T')))
            self.assertIsNone(tip.descend(root, 'LIBRARY', 'CEL', ('FUNCTION', 'R1 Shroud')))
            self.assertEqual(tip.descend(root, 'LIBRARY', 'CEL', 'EXPRESSIONS').get('TwallRawShroud'),
                             'Casing T.Temperature(x,y,z)')
            csv.write_text('[Name]\nX\n\n[Spatial Fields]\nx, y, z\n\n[Data]\nx [ mm ], y [ mm ], z [ mm ], Temperature [ K ]\n')
            with self.assertRaisesRegex(ValueError, r'\[m\]'):
                self.bind(profile_csv=str(csv))
        polynomial = tip.TipClearanceSettings(slip_correction=True, shroud_wall_temperature='tip_polynomial')
        out, details = self.bind(settings=polynomial)
        self.assertEqual(tip.check_tip_definition(out, details), [])
        self.assertNotIn('FUNCTION: R1 Shroud', out)  # no profile file left for the solver to look for
        no_function = PRODUCTION.replace('TwallRawShroud = R1 Shroud.Temperature(x,y,z)', 'TwallRawShroud = 6 [K]')
        with self.assertRaisesRegex(tip.TipCorrectionError, 'tip_polynomial'):
            self.bind(no_function)

    def test_every_face_must_be_bound_exactly_once(self):
        unbound = PRODUCTION.replace('Location = Passage PER2\n', 'Location = Passage PER1\n')
        with self.assertRaisesRegex(tip.TipCorrectionError, 'PER1_Passage.*PER2_Passage'):
            self.bind(unbound)
        with self.assertRaisesRegex(tip.TipCorrectionError, 'rotation about z'):
            self.bind(PRODUCTION.replace('Rotation Axis = Coord 0.3', 'Rotation Axis = Coord 0.1'))

    def test_settings_reach_the_expressions(self):
        settings = tip.TipClearanceSettings(slip_correction=True, sigma_v=0.6, sigma_t=0.9)
        out, details = tip.bind_tip_correction(PRODUCTION, mesh_report(0.7123), settings, definition='x.def')
        expressions = tip.descend(tip.parse_ccl(out), 'LIBRARY', 'CEL', 'EXPRESSIONS').params()
        self.assertEqual((expressions['sigmaV'], expressions['sigmaT'], expressions['hTip']),
                         ('0.6', '0.9', '0.7123 [mm]'))
        wrong = out.replace('hTip = 0.7123 [mm]', 'hTip = 1 [mm]')
        self.assertIn('hTip', ' '.join(tip.check_tip_definition(wrong, details)))


def column_mesh(nx=4, ny=3, nz=9, blade=((1, 3), (1, 2)), blade_top=4):
    """A structured hex block whose cells below ``blade_top`` inside ``blade`` are solid (the blade)."""
    zs = np.concatenate([[0.0], np.cumsum(np.geomspace(1e-4, 4e-4, nz))])
    node = lambda i, j, k: 1 + i + (nx + 1) * (j + (ny + 1) * k)
    coords = np.array([[i * 1e-3, j * 1e-3, zs[k]] for k in range(nz + 1) for j in range(ny + 1) for i in range(nx + 1)])
    (i0, i1), (j0, j1) = blade
    cells, ids = [], {}
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                if i0 <= i < i1 and j0 <= j < j1 and k < blade_top:
                    continue
                ids[i, j, k] = len(cells) + 1
                cells.append([node(i, j, k), node(i + 1, j, k), node(i + 1, j + 1, k), node(i, j + 1, k),
                              node(i, j, k + 1), node(i + 1, j, k + 1), node(i + 1, j + 1, k + 1), node(i, j + 1, k + 1)])
    hexa = np.array(cells, dtype=np.int64)
    tip_cells = [ids[i, j, blade_top] for j in range(j0, j1) for i in range(i0, i1)]
    tip_faces = np.array([hexa[c - 1][[0, 3, 2, 1]] for c in tip_cells])
    top = [ids[i, j, nz - 1] for j in range(ny) for i in range(nx)]
    casing = np.array([hexa[c - 1][[4, 5, 6, 7]] for c in top])
    return hexa, coords, tip_faces, np.array(tip_cells), casing, np.array(top), zs


class MarchTests(unittest.TestCase):
    def test_any_number_of_layers_lands_one_to_one_on_the_casing(self):
        for nz, top in ((9, 4), (12, 2)):
            with self.subTest(layers=nz - top):
                hexa, coords, tips, parents, casing, _, zs = column_mesh(nz=nz, blade_top=top)
                march = tip.march_tip_columns(hexa, coords, tips, parents, casing)
                self.assertTrue((march['layers'] == nz - top).all())
                self.assertEqual(len(set(march['casing_index'].tolist())), len(tips))
                np.testing.assert_allclose(march['normal_gap'], zs[nz] - zs[top], rtol=1e-12)
                np.testing.assert_allclose(march['centroid_gap'], zs[nz] - zs[top], rtol=1e-12)
                above = [casing[i] for i in march['casing_index']]
                np.testing.assert_allclose([coords[q - 1][:, :2].mean(axis=0) for q in above],
                                           [coords[q - 1][:, :2].mean(axis=0) for q in tips])

    def test_a_column_must_end_on_the_casing(self):
        hexa, coords, tips, parents, casing, _, _ = column_mesh()
        with self.assertRaisesRegex(ValueError, 'not SHROUD Passage'):
            tip.march_tip_columns(hexa, coords, tips, parents, casing[:-6])

    def test_cfx5_face_ids_and_file_layout(self):
        hexa, coords, tips, parents, casing, top, _ = column_mesh(nx=1, ny=1, nz=2, blade=((0, 0), (0, 0)))
        pairs = tip.cfx5_face_pairs(hexa, casing, top)
        self.assertEqual(pairs.tolist(), [[2, 6]])  # top face of the upper hexahedron is CFX-5 face k1
        bottom = np.array([hexa[0][[0, 3, 2, 1]]])
        self.assertEqual(tip.cfx5_face_pairs(hexa, bottom, np.array([1])).tolist(), [[1, 5]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'm.cfx5'
            tip.write_cfx5(path, coords, hexa, [('SHROUD_Passage', pairs), ('Shroud_TipBand', pairs[:0])])
            lines = path.read_text().splitlines()
        self.assertEqual(lines[:3], ['1128683573', 'Version number: 5.6D', f'{len(coords)} 0 0 2 0 1 2'])
        first = [int(v) for v in lines[3 + len(coords)].split()]
        self.assertEqual(first, hexa[0][list(tip.CGNS_TO_CFX5)].tolist())
        self.assertEqual(lines[5 + len(coords):], ['2 R1', ' 1 2', '1 SHROUD_Passage', ' 2 6', '0 Shroud_TipBand'])

    def test_verify_split_mesh_folds_disconnected_getmesh_primitives(self):
        report = {'hexahedra': 100, 'blade_tip_faces': 10,
                  'faces': {'BLD_HIGH_GEO_LOW': 1154, 'BLD_SHROUD_TIP': 10, 'Shroud_TipBand': 10}}
        counts = {'R1': ('hexa', 100), 'BLD_HIGH_GEO_LOW A': ('quad', 1077), 'BLD_HIGH_GEO_LOW B': ('quad', 77),
                  'BLD_SHROUD_TIP': ('quad', 10), 'Shroud_TipBand': ('quad', 10)}
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(tip, 'export_cgns', return_value=Path(tmp) / 'm.cgns'), \
                    patch.object(tip, 'section_counts', return_value=counts):
                verified = tip.verify_split_mesh(Path(tmp) / 'out.gtm', tmp, Path(tmp) / 'v', report)
            self.assertEqual(verified['region_faces']['BLD_HIGH_GEO_LOW'], 1154)
            self.assertEqual(verified['split_composites'], {'BLD_HIGH_GEO_LOW': ['BLD_HIGH_GEO_LOW A', 'BLD_HIGH_GEO_LOW B']})
            bad_counts = dict(counts, **{'Primitive 2D': ('quad', 5)})
            with patch.object(tip, 'export_cgns', return_value=Path(tmp) / 'm.cgns'), \
                    patch.object(tip, 'section_counts', return_value=bad_counts):
                with self.assertRaisesRegex(ValueError, 'unexpected region Primitive_2D'):
                    tip.verify_split_mesh(Path(tmp) / 'out.gtm', tmp, Path(tmp) / 'v', report)


class FakeTools:
    """Stand-ins for CFX-Pre, cfx5cmds, the split Python, cfx5gtmconv, Solve and Post."""

    def __init__(self, work: Path, base_ccl: str = PRODUCTION, readback: str | None = None):
        self.work, self.base_ccl, self.readback, self.calls = work, base_ccl, readback, []

    def __call__(self, cmd, cwd, log):
        name = Path(cmd[0]).name
        self.calls.append(name if name != 'python.exe' else f'python {cmd[2]}')
        if name == 'python.exe':
            self.script = cmd[1]
        if name == 'cfx5pre.exe':
            (cwd / 'Impeller_base.def').write_text('base definition')
        elif name == 'cfx5cmds.exe':
            source, target = Path(cmd[cmd.index('-def') + 1]), Path(cmd[cmd.index('-text') + 1])
            if source.name == 'Impeller_base.def':
                target.write_text(self.base_ccl)
            else:
                target.write_text(self.readback or (cwd / 'tip_correction.ccl').read_text())
        elif name == 'python.exe':
            Path(cmd[cmd.index('--out-gtm') + 1]).write_text('split mesh')
            Path(cmd[cmd.index('--report') + 1]).write_text(json.dumps(mesh_report()))
        elif name == 'cfx5gtmconv.exe':
            Path(cmd[3]).write_text('tip definition from ' + Path(cmd[2]).name)
        elif name == 'cfx5solve.exe':
            (cwd / 'Impeller_001.res').write_text('res')
            (cwd / 'Impeller_001.out').write_text(cfx_output())
        else:
            (cwd / 'CFX_Results.txt').write_text('0.76,2,1,.42,2.1')
        return 0


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.work = self.root / 'case'
        self.bin = self.root / 'bin'
        for folder in (self.work, self.bin):
            folder.mkdir()
        (self.work / 'Impeller_Mesh.gtm').write_text('mesh')
        for name in ('template.cfx', 'extract.cse', 'python.exe'):
            (self.root / name).write_text('synthetic')
        for name in ('cfx5pre', 'cfx5solve', 'cfx5post', 'cfx5cmds', 'cfx5gtmconv', 'cfx5export'):
            (self.bin / f'{name}.exe').write_text('never executed')
        profile = self.root / 'shroud.csv'
        profile.write_text('[Name]\nR1 Shroud\n\n[Spatial Fields]\nx, y, z\n\n[Data]\n'
                           'x [ m ], y [ m ], z [ m ], Temperature [ K ]\n0.1, 0, 0, 5\n')
        self.correction = tip.TipCorrection(ON, profile_csv=str(profile), split_python=str(self.root / 'python.exe'))
        self.kw = dict(p_out_pa=10, cfx_bin_dir=self.bin, template_cfx=self.root / 'template.cfx',
                       template_cse=self.root / 'extract.cse')

    def run_case(self, tools, correction='default'):
        correction = self.correction if correction == 'default' else correction
        with patch.object(cfx, '_run_logged', side_effect=tools):
            return cfx.run_cfx_pipeline(self.work, 'case_0', tip_clearance=correction, **self.kw)

    def test_tip_definition_is_built_verified_and_recorded(self):
        tools = FakeTools(self.work)
        result = self.run_case(tools)
        self.assertTrue(result.success, result.message)
        self.assertEqual(tools.calls, ['cfx5pre.exe', 'cfx5cmds.exe', 'python split', 'cfx5gtmconv.exe',
                                       'cfx5cmds.exe', 'cfx5solve.exe', 'cfx5post.exe'])
        self.assertEqual(tools.script, str(Path(tip.__file__).resolve()))
        self.assertIn('Impeller_base.def', (self.work / 'Update_Mesh.pre').read_text())
        self.assertEqual((self.work / 'Impeller.def').read_text(), 'tip definition from Impeller_Mesh_ShroudTipBand.gtm')
        state = json.loads((self.work / 'cfx_state.json').read_text())
        self.assertEqual(state['inputs']['tip_clearance'], self.correction.receipt_inputs())
        evidence = state['stages']['pre']['tip_clearance']
        self.assertEqual((evidence['faces']['tipband'], evidence['binding']['h_tip']), (3752, '0.6995 [mm]'))
        self.assertEqual(evidence['definition_rpm'], 10500.0)
        # recovery checks the same inputs without starting a tool; without the correction it refuses
        with patch.object(cfx, '_run_logged', side_effect=AssertionError('no tools on recovery')):
            self.assertTrue(cfx.recover_cfx_result(self.work, 'case_0', tip_clearance=self.correction,
                                                   cores=8, n_blades=10, convergence=cfx.ConvergencePolicy(),
                                                   review=cfx.ReviewPolicy(), **self.kw).success)
            refused = cfx.recover_cfx_result(self.work, 'case_0', tip_clearance=None, cores=8, n_blades=10,
                                             convergence=cfx.ConvergencePolicy(), review=cfx.ReviewPolicy(), **self.kw)
        self.assertIn('identity changed', refused.message)

    def test_a_definition_that_does_not_hold_the_correction_stops_before_solve(self):
        tools = FakeTools(self.work, readback=PRODUCTION)
        result = self.run_case(tools)
        self.assertEqual((result.success, result.failure_stage), (False, 'pre'))
        self.assertIn('does not hold the tip correction', result.message)
        self.assertNotIn('cfx5solve.exe', tools.calls)
        state = json.loads((self.work / 'cfx_state.json').read_text())
        self.assertEqual(state['stages']['pre']['status'], 'failed')

    def test_missing_split_python_fails_pre_without_solving(self):
        tools = FakeTools(self.work)
        missing = tip.TipCorrection(ON, split_python=str(self.root / 'absent.exe'))
        result = self.run_case(tools, missing)
        self.assertEqual(result.failure_stage, 'pre')
        self.assertIn('h5py', result.message)
        self.assertEqual(tools.calls, ['cfx5pre.exe'])

    def test_without_the_correction_pre_writes_the_solver_definition_directly(self):
        tools = FakeTools(self.work)

        def plain(cmd, cwd, log):
            if Path(cmd[0]).name == 'cfx5pre.exe':
                (cwd / 'Impeller.def').write_text('def')
                tools.calls.append('cfx5pre.exe')
                return 0
            return tools(cmd, cwd, log)
        result = self.run_case(plain, None)
        self.assertTrue(result.success)
        self.assertEqual(tools.calls, ['cfx5pre.exe', 'cfx5solve.exe', 'cfx5post.exe'])
        self.assertNotIn('tip_clearance', json.loads((self.work / 'cfx_state.json').read_text())['inputs'])

    def test_options_come_from_the_config(self):
        config = json.loads((ROOT / 'blade_shape_config.json').read_text(encoding='utf-8'))
        self.assertIsNone(cfx.pipeline_options(config)['tip_clearance'])
        config['tip_clearance']['slip_correction'] = True
        config['paths']['tip_split_python'] = 'C:/py.exe'
        options = cfx.pipeline_options(config)
        self.assertEqual((options['tip_clearance'].split_python, options['tip_clearance'].declared_rpm),
                         ('C:/py.exe', 10000.0))


class GeometryAndPrerequisiteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = json.loads((ROOT / 'blade_shape_config.json').read_text(encoding='utf-8'))
        template = self.root / 'BaseMeshing.tst'
        template.write_text(TST, newline='')
        self.config['paths'].update(turbogrid_template=str(template), powershell_exe='pwsh',
                                    geometry_script_path=str(self.root / 'absent.ps1'))
        self.candidate = self.root / 'case' / 'candidate.json'
        self.candidate.parent.mkdir()
        self.candidate.write_text('{}')

    def tst_argument(self):
        calls = []
        with patch.object(b.interruption, 'run_logged', side_effect=lambda cmd, cwd, log: calls.append(cmd) or 0):
            b.run_geometry(self.config, self.candidate, dry_run=True)
        return Path(calls[0][calls[0].index('-TurboGridTemplate') + 1])

    def test_layer_override_reaches_turbogrid_through_a_case_copy(self):
        self.assertEqual(self.tst_argument(), Path(self.config['paths']['turbogrid_template']))
        self.config['tip_clearance']['shroud_tip_layers'] = 13
        effective = self.tst_argument()
        self.assertEqual(effective.parent, self.candidate.parent)
        self.assertEqual(tip.tip_layers_from_file(effective)['layers'], 13)
        self.assertEqual(tip.tip_layers_from_file(self.config['paths']['turbogrid_template'])['layers'], 10)

    def test_slip_correction_without_a_split_python_stops_before_any_case(self):
        self.config['tip_clearance']['slip_correction'] = True
        with patch.object(tip, 'find_split_python', return_value=('', 'not found')), \
                self.assertRaisesRegex(b.TipClearanceUnavailable, 'h5py'):
            b.check_geometry_script(self.config)
        self.config['paths']['shroud_profile_csv'] = str(self.root / 'missing.csv')
        with patch.object(tip, 'find_split_python', return_value=('py', 'current interpreter')), \
                self.assertRaisesRegex(b.TipClearanceUnavailable, 'profile file not found'):
            b.check_geometry_script(self.config)
        self.config['tip_clearance']['slip_correction'] = False
        b.check_geometry_script(self.config)  # off: nothing to check

    def test_split_python_discovery(self):
        ansys = self.root / 'ANSYS Inc' / 'v251'
        for version in ('3_7', '3_10'):
            python = ansys / 'commonfiles' / 'CPython' / version / 'winx64' / 'Release' / 'python' / 'python.exe'
            python.parent.mkdir(parents=True)
            python.write_text('')
        (ansys / 'CFX' / 'bin').mkdir(parents=True)
        with patch.object(tip.importlib.util, 'find_spec', return_value=None):
            found, source = tip.find_split_python('', str(ansys / 'CFX' / 'bin'))
            self.assertEqual((Path(found).parents[3].name, source), ('3_10', 'ANSYS CPython'))
            self.assertEqual(tip.find_split_python('', str(self.root)), ('', 'not found'))
        self.assertEqual(tip.find_split_python(str(self.root / 'nope.exe'), '')[0], '')
        with patch.object(tip.importlib.util, 'find_spec', return_value=object()):
            self.assertEqual(tip.find_split_python('', '')[1], 'current interpreter')


class LocalPathTests(unittest.TestCase):
    def test_optional_paths_go_to_the_ini_even_for_older_configs(self):
        from blade_gui.project import read_config_file, save_config
        from blade_shape_local_config import LOCAL_INI_ENV, read_local_paths
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ):
            os.environ.pop(LOCAL_INI_ENV, None)
            root = Path(tmp)
            path = root / 'config.json'
            path.write_text(json.dumps({'paths': {'output_dir': ''}, 'runtime': {}}))
            (root / 'blade_shape_local.ini').write_text('[paths]\noutput_dir = D:\\runs\n')
            config = read_config_file(path)
            save_config(path, config, keep_backup=False)  # untouched: nothing new anywhere
            self.assertEqual(json.loads(path.read_text())['paths'], {'output_dir': ''})
            config['paths']['shroud_profile_csv'] = 'D:\\t.csv'
            config['paths']['tip_split_python'] = ''
            save_config(path, config, keep_backup=False)
            self.assertEqual(json.loads(path.read_text())['paths'], {'output_dir': ''})
            self.assertEqual(read_local_paths(root / 'blade_shape_local.ini'),
                             {'output_dir': 'D:\\runs', 'shroud_profile_csv': 'D:\\t.csv'})
            self.assertEqual(read_config_file(path)['paths']['shroud_profile_csv'], 'D:\\t.csv')


if __name__ == '__main__':
    unittest.main()
