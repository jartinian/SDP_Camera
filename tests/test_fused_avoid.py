"""Fused avoidance controller tests: standard library only, no ROS.

Runs every --self-test case (the numbered Phase 2 list plus extras), the
randomized property test with more sequences, and the log replay test.

    python3 -m unittest discover -s tests -v
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import fused_avoid  # noqa: E402

PROPERTY_SEQUENCES = int(os.environ.get('FUSED_PROPERTY_SEQUENCES', '2000'))

for _case in fused_avoid.build_test_cases(property_sequences=PROPERTY_SEQUENCES):
    globals()['Fused' + _case.__name__] = _case
del _case


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = fused_avoid.synthetic_run(self.tmp.name)
        self.records = fused_avoid.read_log(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_synthetic_log_contains_inputs_steps_and_events(self):
        kinds = {r['k'] for r in self.records}
        self.assertTrue({'hdr', 'cam', 'us', 'mot', 'step', 'ev'} <= kinds)
        header = self.records[0]
        self.assertEqual(header['schema'], fused_avoid.LOG_SCHEMA)
        self.assertTrue(header['commands_motors'])
        self.assertEqual(header['params'], fused_avoid.FusedParams().to_dict())
        events = [r['event'] for r in self.records if r['k'] == 'ev']
        for name in ('MANEUVER_END', 'STALL', 'FRONT_BLOCK_LATCHED',
                     'NO_HEADING_CONTINUE_NEW_HEADING'):
            self.assertIn(name, events)
        states = {r['s'] for r in self.records if r['k'] == 'step'}
        self.assertTrue({'CRUISE', 'CAUTION', 'AVOID_ARC', 'PASS', 'WAIT_BLOCKED'} <= states)

    def test_replay_gives_the_same_decisions(self):
        result = fused_avoid.replay_records(self.records)
        self.assertEqual(result['mismatches'], [])
        self.assertEqual(result['steps'], sum(r['k'] == 'step' for r in self.records))
        self.assertGreater(result['steps'], 300)

    def test_replay_detects_a_changed_decision(self):
        records = [dict(r) for r in self.records]
        moving = next(i for i, r in enumerate(records) if r['k'] == 'step' and r['v'] > 0)
        records[moving]['v'] = 0.0
        result = fused_avoid.replay_records(records)
        self.assertEqual(len(result['mismatches']), 1)
        self.assertEqual(result['mismatches'][0]['index'], moving)

    def test_replay_with_overrides_reports_differences(self):
        result = fused_avoid.replay_records(self.records, {'cruise_speed': 0.03})
        self.assertTrue(result['mismatches'])

    def test_truncated_last_line_is_ignored(self):
        with open(self.path, 'a', encoding='utf-8') as handle:
            handle.write('{"k":"step","t":12')
        self.assertEqual(len(fused_avoid.read_log(self.path)), len(self.records))

    def test_log_records_are_json_lines(self):
        with open(self.path, encoding='utf-8') as handle:
            for line in handle:
                json.loads(line)


if __name__ == '__main__':
    unittest.main()
