"""config/fused_avoid.yaml and launch/fused_avoid.launch.py checks without ROS.

The YAML is read with a tiny parser for its flat key: value layout (PyYAML is
not required). The launch file is imported against stub `launch` modules so
its command lines can be checked; `ros2 launch` itself runs only on the Jetson.
"""
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import fused_avoid  # noqa: E402

CONFIG = ROOT / 'config' / 'fused_avoid.yaml'
LAUNCH = ROOT / 'launch' / 'fused_avoid.launch.py'


def parse_flat_ros_yaml(text):
    """Parse `fused_avoid: / ros__parameters: / key: value  # comment` files."""
    values, tokens, path = {}, {}, []
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.split('#', 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(' '))
        key, sep, value = line.strip().partition(':')
        if not sep:
            raise ValueError(f'line {number}: expected key: value')
        value = value.strip()
        if not value:
            path = path[:indent // 2] + [key]
            continue
        if path != ['fused_avoid', 'ros__parameters'] or indent != 4:
            raise ValueError(f'line {number}: parameter outside fused_avoid.ros__parameters')
        if key in values:
            raise ValueError(f'line {number}: duplicate {key}')
        tokens[key] = value
        if value in ('true', 'false'):
            values[key] = value == 'true'
        elif value.startswith('[') and value.endswith(']'):
            values[key] = [int(v) for v in value[1:-1].split(',') if v.strip()]
        elif any(c in value for c in '.eE'):
            values[key] = float(value)
        else:
            values[key] = int(value)
    return values, tokens


class ConfigFileTests(unittest.TestCase):
    def setUp(self):
        self.values, self.tokens = parse_flat_ros_yaml(CONFIG.read_text())

    def test_every_parameter_present_and_equal_to_the_default(self):
        defaults = fused_avoid.FusedParams().to_dict()
        self.assertEqual(sorted(self.values), sorted(defaults))
        for name, default in defaults.items():
            with self.subTest(name=name):
                self.assertEqual(self.values[name], default)
                self.assertIs(type(self.values[name]), type(default))

    def test_floats_are_written_as_floats(self):
        for name, default in fused_avoid.FusedParams().to_dict().items():
            if isinstance(default, float):
                self.assertIn('.', self.tokens[name], f'{name} must be written as a float')

    def test_file_validates_and_every_line_has_a_source_comment(self):
        fused_avoid.FusedParams.from_mapping(self.values)
        for raw in CONFIG.read_text().splitlines():
            stripped = raw.strip()
            if raw.startswith('    ') and stripped and not stripped.startswith('#'):
                self.assertIn('#', raw, f'missing source comment: {stripped}')

    def test_safety_defaults(self):
        v = self.values
        self.assertTrue(v['latch_on_stale'] and v['require_sonar_selftest'])
        self.assertFalse(v['use_odom'] or v['use_tof'] or v['use_encoder_heading']
                         or v['use_ground_distance'])
        self.assertLessEqual(v['max_v'], fused_avoid.BRIDGE_MAX_LINEAR)
        self.assertLessEqual(v['max_w'], fused_avoid.BRIDGE_MAX_ANGULAR)
        self.assertGreater(v['stop_cm'], 40 + 3 + 50 * fused_avoid.BRIDGE_MAX_LINEAR)
        self.assertGreater(v['side_min_cm'], 18)
        self.assertGreater(v['rotate_side_min_cm'], 25)
        self.assertEqual(v['turn_sign'], -1)


class _Stub:
    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs


class _LaunchConfiguration:
    def __init__(self, name):
        self.name = name

    def perform(self, context):
        return context[self.name]


def load_launch_module():
    launch = types.ModuleType('launch')
    actions = types.ModuleType('launch.actions')
    substitutions = types.ModuleType('launch.substitutions')
    launch.LaunchDescription = _Stub
    for name in ('DeclareLaunchArgument', 'ExecuteProcess', 'LogInfo', 'OpaqueFunction'):
        setattr(actions, name, type(name, (_Stub,), {}))
    substitutions.LaunchConfiguration = _LaunchConfiguration
    modules = {'launch': launch, 'launch.actions': actions, 'launch.substitutions': substitutions}
    with patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location('fused_avoid_launch', LAUNCH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class LaunchFileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_launch_module()
        cls.defaults = {name: default for name, default, _ in cls.m.ARGUMENTS}

    def commands(self, **changes):
        return self.m.build_commands(dict(self.defaults, **changes))

    def test_default_is_log_only_without_bridge(self):
        self.assertEqual(self.defaults['drive'], 'false')
        cmds = self.commands()
        self.assertEqual(set(cmds), {'camera_toolkit', 'fused_avoid'})
        self.assertNotIn('--publish-preview', cmds['fused_avoid'])
        self.assertIn('--log-dir', cmds['fused_avoid'])
        self.assertIn('--params-file', cmds['fused_avoid'])
        self.assertIn('obstacle_classes:=[0,56,60]', cmds['fused_avoid'])
        camera = cmds['camera_toolkit']
        self.assertIn('--ros', camera)
        self.assertEqual(camera[camera.index('--classes') + 1:camera.index('--classes') + 4],
                         ['0', '56', '60'])
        self.assertNotIn('--track', camera)

    def test_drive_starts_bridge_on_the_preview_topic(self):
        cmds = self.commands(drive='true', track='true', flip='2', classes='0 56 60 13')
        self.assertIn('--publish-preview', cmds['fused_avoid'])
        bridge = cmds['motor_bridge']
        self.assertIn('cmd_vel_topic:=/camera_fused_avoid/preview_cmd', bridge)
        self.assertIn('debug_serial:=true', bridge)
        self.assertIn('max_linear_speed:=0.08', bridge)
        self.assertIn('max_angular_speed:=0.4', bridge)
        self.assertFalse(any('/cmd_vel' == item.split(':=')[-1] for item in bridge))
        self.assertIn('--track', cmds['camera_toolkit'])
        self.assertIn('obstacle_classes:=[0,56,60,13]', cmds['fused_avoid'])
        flip = cmds['camera_toolkit']
        self.assertEqual(flip[flip.index('--flip') + 1], '2')

    def test_sensors_only_bridge_never_receives_motion(self):
        cmds = self.commands(bridge_sensors_only='true')
        self.assertNotIn('--publish-preview', cmds['fused_avoid'])
        self.assertIn('cmd_vel_topic:=/camera_fused_avoid/no_motion_cmd', cmds['motor_bridge'])

    def test_bad_arguments_are_rejected(self):
        for changes in ({'drive': 'maybe'}, {'classes': 'person'}, {'flip': '9'},
                        {'max_linear_speed': '-1'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.commands(**changes)
        self.assertIn('max_linear_speed:=1.0',
                      self.commands(drive='true', max_linear_speed='1')['motor_bridge'])

    def test_launch_description_and_setup(self):
        description = self.m.generate_launch_description()
        entities = description.args[0]
        names = [e.args[0] for e in entities[:-1]]
        self.assertEqual(names, [name for name, _, _ in self.m.ARGUMENTS])
        setup = entities[-1].kwargs['function']
        actions = setup(dict(self.defaults, drive='true'))
        processes = [a.kwargs['name'] for a in actions if 'cmd' in a.kwargs]
        self.assertEqual(sorted(processes), ['camera_toolkit', 'fused_avoid', 'motor_bridge'])
        self.assertIn('DRIVE', actions[0].kwargs['msg'])


if __name__ == '__main__':
    unittest.main()
