"""Tests for tools/replay_fused_log.py, tools/summarize_run.py and
tools/export_tensorrt.sh (standard library only; no ROS, no robot)."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

import fused_avoid  # noqa: E402
import summarize_run  # noqa: E402

REPLAY = ROOT / 'tools' / 'replay_fused_log.py'
SUMMARIZE = ROOT / 'tools' / 'summarize_run.py'
EXPORT = ROOT / 'tools' / 'export_tensorrt.sh'


def run(*args):
    return subprocess.run([sys.executable, '-B', *map(str, args)], capture_output=True,
                          text=True, timeout=120, cwd=str(ROOT))


class ToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(fused_avoid.synthetic_run(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_replay_cli_reports_zero_mismatches(self):
        result = run(REPLAY, self.path)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(' 0 mismatches', result.stdout)
        result = run(REPLAY, self.tmp.name, '--json')  # directory: newest log
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['mismatches'], 0)

    def test_replay_cli_flags_a_changed_decision(self):
        records = [json.loads(line) for line in self.path.read_text().splitlines()]
        moving = next(i for i, r in enumerate(records) if r['k'] == 'step' and r['v'] > 0)
        records[moving]['v'] = 0.0
        with tempfile.TemporaryDirectory() as tmp:
            tampered = Path(tmp) / 'fused_avoid_tampered.jsonl'
            tampered.write_text(''.join(json.dumps(r) + '\n' for r in records))
            result = run(REPLAY, tampered)
        self.assertEqual(result.returncode, 1)
        self.assertIn(' 1 mismatches', result.stdout)

    def test_replay_cli_what_if_and_bad_input(self):
        result = run(REPLAY, self.path, '--set', 'cruise_speed=0.03')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('what-if', result.stdout)
        self.assertEqual(run(REPLAY, self.path, '--set', 'stop_cm=999').returncode, 2)
        self.assertEqual(run(REPLAY, self.path, '--set', 'nonsense').returncode, 2)
        self.assertEqual(run(REPLAY, ROOT / 'README.md').returncode, 2)

    def test_summary_metrics(self):
        s = summarize_run.summarize(fused_avoid.read_log(self.path))
        self.assertTrue(s['commands_motors'])
        self.assertGreater(s['moving_pct'], 50.0)
        self.assertLess(s['moving_pct'], 100.0)
        self.assertGreaterEqual(s['maneuvers_completed'], 2)
        self.assertIn('ARC/CAMERA', s['maneuvers_completed_by_type'])
        self.assertEqual(s['stalls'], 1)
        self.assertEqual(s['halts'], [])
        self.assertEqual(s['min_valid_front_cm'], 45.0)
        self.assertIn('STALL_STOP_REPLAN', s['stops_by_reason'])
        self.assertIn('FRONT_STOP', s['stops_by_reason'])
        self.assertEqual(s['tier2']['verdict'], 'INCOMPLETE')  # a 37 s run is not Tier 2

    def test_summary_cli(self):
        result = run(SUMMARIZE, self.path, '--contacts', '0', '--interventions', '0', '--json')
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data['contacts'], 0)
        self.assertEqual(data['tier2']['verdict'], 'INCOMPLETE')
        text = run(SUMMARIZE, self.path)
        self.assertEqual(text.returncode, 0, text.stderr)
        self.assertIn('moving', text.stdout)
        self.assertIn('Tier 2: INCOMPLETE', text.stdout)

    def test_tier2_verdicts(self):
        verdict = summarize_run.tier2_verdict
        self.assertEqual(verdict(700, 80, [], 0, 1, [])['verdict'], 'PASS')
        self.assertEqual(verdict(700, 65, [], 0, 0, [])['verdict'], 'FAIL')
        self.assertEqual(verdict(700, 80, [], 1, 0, [])['verdict'], 'FAIL')
        self.assertEqual(verdict(700, 80, [], 0, 2, [])['verdict'], 'FAIL')
        long_wait = [{'state': 'WAIT_BLOCKED', 'duration_s': 20}]
        long_other = [{'state': 'CRUISE', 'duration_s': 20}]
        self.assertEqual(verdict(700, 80, long_wait, 0, 0, [])['verdict'], 'REVIEW')
        self.assertEqual(verdict(700, 80, long_other, 0, 0, [])['verdict'], 'FAIL')
        self.assertEqual(verdict(300, 80, [], 0, 0, [])['verdict'], 'INCOMPLETE')
        self.assertEqual(verdict(700, 80, [], None, None, [])['verdict'], 'INCOMPLETE')

    def test_summary_moving_fraction_on_a_handmade_log(self):
        records = [{'k': 'hdr', 'commands_motors': True}]
        t = 0.0
        for state, v, n in (('STARTUP', 0.0, 10), ('CRUISE', 0.04, 30), ('WAIT_BLOCKED', 0.0, 10),
                            ('CRUISE', 0.04, 1)):
            for _ in range(n):
                records.append({'k': 'step', 't': t, 'v': v, 'w': 0.0, 's': state, 'r': state})
                t += 1.0
        s = summarize_run.summarize(records)
        self.assertEqual(s['active_s'], 40.0)
        self.assertEqual(s['moving_pct'], 75.0)
        self.assertEqual(s['longest_stop']['duration_s'], 10.0)
        self.assertEqual(s['stops'], 1)


@unittest.skipUnless(shutil.which('bash'), 'bash not available')
class ExportScriptTests(unittest.TestCase):
    def run_script(self, *args):
        env = dict(os.environ, PATH='/usr/bin:/bin')  # no `yolo` on PATH: nothing is exported
        return subprocess.run(['bash', str(EXPORT), *args], capture_output=True, text=True,
                              timeout=30, env=env)

    def test_syntax(self):
        self.assertEqual(subprocess.run(['bash', '-n', str(EXPORT)]).returncode, 0)

    def test_argument_checks_never_reach_export(self):
        self.assertEqual(self.run_script().returncode, 2)
        self.assertEqual(self.run_script('/nonexistent/model.pt').returncode, 2)
        with tempfile.NamedTemporaryFile(suffix='.pt') as model:
            self.assertIn('multiple of 32', self.run_script(model.name, '650').stderr)
            result = self.run_script(model.name, '640')
            self.assertEqual(result.returncode, 2)
            self.assertIn("'yolo'", result.stderr)

    def test_script_contents(self):
        text = EXPORT.read_text()
        self.assertIn('format=engine half=True imgsz="$IMGSZ"', text)
        self.assertIn('export YOLO_AUTOINSTALL=False', text)


if __name__ == '__main__':
    unittest.main()
