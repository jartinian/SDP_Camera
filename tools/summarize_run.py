#!/usr/bin/env python3
"""Run metrics from a fused_avoid --log-dir log (standard library only).

    python3 tools/summarize_run.py runs/fused_avoid/fused_avoid_<stamp>.jsonl \\
        --contacts 0 --interventions 0
    python3 tools/summarize_run.py runs/fused_avoid --json      # newest log in a directory

Reports:
  * percentage of time moving (after start-up and the sonar self-test);
  * completed avoidance maneuvers by type and trigger, and other outcomes;
  * stops by reason, and the longest stop;
  * the minimum valid FRONT reading;
  * stalls, halts and other warnings;
  * contacts and operator interventions (recorded by hand, passed in);
  * the Tier 2 endurance verdict from docs/FUSED_AVOIDANCE.md section 4:
    10 min, 0 contacts, at most 1 intervention, moving >= 70 % of the time,
    no stop longer than 15 s unless the robot is genuinely boxed in
    (WAIT_BLOCKED stops over 15 s are listed for the operator to judge).

"Moving" means a nonzero command was decided. Commands are nominal units, so
this measures commanded motion, not verified wheel motion.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fused_avoid  # noqa: E402

STARTUP_STATES = ('STARTUP', 'SONAR_SELFTEST')
TIER2_MIN_S = 600.0
TIER2_MOVING_PCT = 70.0
TIER2_MAX_STOP_S = 15.0
TIER2_MAX_INTERVENTIONS = 1


def _reason(text):
    return text.split('_RESTART_TO_RETRY')[0]


def resolve_log(path):
    path = Path(path)
    if path.is_dir():
        logs = sorted(path.glob('fused_avoid_*.jsonl'), key=lambda p: p.stat().st_mtime)
        if not logs:
            raise ValueError(f'No fused_avoid_*.jsonl log in {path}')
        return logs[-1]
    return path


def tier2_verdict(active_s, moving_pct, long_stops, contacts, interventions, halts):
    failures, notes = [], []
    if contacts is None or interventions is None:
        notes.append('contacts/interventions not recorded: pass --contacts N --interventions N')
    if contacts:
        failures.append(f'{contacts} contact(s)')
    if interventions is not None and interventions > TIER2_MAX_INTERVENTIONS:
        failures.append(f'{interventions} interventions (max {TIER2_MAX_INTERVENTIONS})')
    if active_s > 0 and moving_pct < TIER2_MOVING_PCT:
        failures.append(f'moving {moving_pct:.1f}% < {TIER2_MOVING_PCT:.0f}%')
    other = [s for s in long_stops if s['state'] != 'WAIT_BLOCKED']
    blocked = [s for s in long_stops if s['state'] == 'WAIT_BLOCKED']
    if other:
        failures.append(f'{len(other)} stop(s) longer than {TIER2_MAX_STOP_S:.0f} s '
                        'outside WAIT_BLOCKED')
    if blocked:
        notes.append(f'{len(blocked)} WAIT_BLOCKED stop(s) longer than {TIER2_MAX_STOP_S:.0f} s: '
                     'acceptable only if the robot was genuinely boxed in')
    if halts:
        notes.append('halted (' + ', '.join(halts) + '): each restart is an operator intervention')
    if active_s < TIER2_MIN_S:
        notes.append(f'run lasted {active_s:.0f} s; Tier 2 needs {TIER2_MIN_S:.0f} s')
    if failures:
        verdict = 'FAIL'
    elif active_s < TIER2_MIN_S or contacts is None or interventions is None:
        verdict = 'INCOMPLETE'
    elif blocked:
        verdict = 'REVIEW'
    else:
        verdict = 'PASS'
    return {'verdict': verdict, 'failures': failures, 'notes': notes}


def summarize(records, contacts=None, interventions=None):
    steps = [r for r in records if r.get('k') == 'step']
    if len(steps) < 2:
        raise ValueError('The log has fewer than two decisions')
    events = [r for r in records if r.get('k') == 'ev']
    active_index = next((i for i, s in enumerate(steps) if s['s'] not in STARTUP_STATES), None)
    moving_s = active_s = 0.0
    stops, current = [], None
    for i, (a, b) in enumerate(zip(steps, steps[1:])):
        dt = max(0.0, b['t'] - a['t'])
        active = active_index is not None and i >= active_index
        if active:
            active_s += dt
        if a['v'] > 0 or a['w'] != 0:
            if active:
                moving_s += dt
            current = None
            continue
        if current is None:
            current = {'start': a['t'], 'end': b['t'], 'state': a['s'],
                       'reason': _reason(a['r']), 'active': active}
            stops.append(current)
        else:
            current['end'] = b['t']
    for stop in stops:
        stop['duration_s'] = round(stop['end'] - stop['start'], 3)
    active_stops = [s for s in stops if s['active']]
    by_reason = {}
    for stop in active_stops:
        entry = by_reason.setdefault(stop['reason'], {'count': 0, 'total_s': 0.0, 'longest_s': 0.0})
        entry['count'] += 1
        entry['total_s'] = round(entry['total_s'] + stop['duration_s'], 3)
        entry['longest_s'] = max(entry['longest_s'], stop['duration_s'])
    longest = max(active_stops, key=lambda s: s['duration_s']) if active_stops else None
    long_stops = [s for s in active_stops if s['duration_s'] > TIER2_MAX_STOP_S]
    ends = [e for e in events if e['event'] == 'MANEUVER_END']
    completed = Counter(f"{e['type']}/{e['source']}" for e in ends if e['outcome'] == 'PASSED')
    outcomes = Counter(e['outcome'] for e in ends)
    fronts = []
    for record in records:
        if record.get('k') == 'us':
            try:
                valid, cm = fused_avoid.parse_ultrasonic(record['d'])['FRONT']
            except ValueError:
                continue
            if valid:
                fronts.append(cm)
    halts = [e['reason'] for e in events if e['event'] == 'HALT']
    warnings = Counter(e['event'] for e in events if e['event'] in (
        'STALE_STOP', 'FIRMWARE_VETO', 'NO_MOTOR_STATUS', 'MOTOR_STATUS_MALFORMED',
        'ARC_TIMEOUT_REPLAN', 'ROTATE_BUDGET_EXHAUSTED', 'HEADING_RESET', 'SIDE_SWITCH',
        'CAMERA_STALE_FRAME_IGNORED'))
    moving_pct = 100.0 * moving_s / active_s if active_s > 0 else 0.0
    header = records[0] if records and records[0].get('k') == 'hdr' else {}
    return {
        'commands_motors': header.get('commands_motors'),
        'duration_s': round(steps[-1]['t'] - steps[0]['t'], 3),
        'active_s': round(active_s, 3),
        'moving_s': round(moving_s, 3),
        'moving_pct': round(moving_pct, 1),
        'maneuvers_completed': sum(completed.values()),
        'maneuvers_completed_by_type': dict(completed),
        'maneuver_outcomes': dict(outcomes),
        'stops': len(active_stops),
        'stops_by_reason': by_reason,
        'longest_stop': None if longest is None else {
            k: longest[k] for k in ('duration_s', 'state', 'reason')},
        'stops_over_15s': [{k: s[k] for k in ('duration_s', 'state', 'reason')}
                           for s in long_stops],
        'min_valid_front_cm': min(fronts) if fronts else None,
        'stalls': sum(e['event'] == 'STALL' for e in events),
        'halts': halts,
        'final_state': steps[-1]['s'],
        'warnings': dict(warnings),
        'contacts': contacts,
        'interventions': interventions,
        'tier2': tier2_verdict(active_s, moving_pct, long_stops, contacts, interventions, halts),
    }


def format_text(path, s):
    lines = [f'Run: {path}',
             f'  mode: {"driving (--publish-preview)" if s["commands_motors"] else "log-only"}',
             f'  duration {s["duration_s"]:.1f} s, after start-up {s["active_s"]:.1f} s',
             f'  moving {s["moving_pct"]:.1f} % ({s["moving_s"]:.1f} s)',
             f'  maneuvers completed: {s["maneuvers_completed"]} '
             f'{s["maneuvers_completed_by_type"]}; outcomes {s["maneuver_outcomes"]}',
             f'  stops: {s["stops"]}; longest {s["longest_stop"]}']
    for reason, entry in sorted(s['stops_by_reason'].items(), key=lambda kv: -kv[1]['total_s']):
        lines.append(f'    {reason}: {entry["count"]} stops, {entry["total_s"]:.1f} s total, '
                     f'longest {entry["longest_s"]:.1f} s')
    lines += [f'  minimum valid FRONT: {s["min_valid_front_cm"]} cm',
              f'  stalls: {s["stalls"]}; halts: {s["halts"] or "none"}; '
              f'final state {s["final_state"]}',
              f'  warnings: {s["warnings"] or "none"}',
              f'  contacts: {s["contacts"]}; interventions: {s["interventions"]} (hand-recorded)',
              f'  Tier 2: {s["tier2"]["verdict"]}']
    lines += [f'    FAIL: {text}' for text in s['tier2']['failures']]
    lines += [f'    note: {text}' for text in s['tier2']['notes']]
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('log', help='Log file, or a --log-dir directory (newest log is used)')
    parser.add_argument('--contacts', type=int, help='Contacts recorded by hand')
    parser.add_argument('--interventions', type=int, help='Operator interventions recorded by hand')
    parser.add_argument('--json', action='store_true', help='Print JSON instead of text')
    args = parser.parse_args(argv)
    try:
        path = resolve_log(args.log)
        summary = summarize(fused_avoid.read_log(path), args.contacts, args.interventions)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(dict(summary, log=str(path)), indent=2))
    else:
        print(format_text(path, summary))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
