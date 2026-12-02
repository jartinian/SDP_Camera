#!/usr/bin/env python3
"""Re-run FusedController on a recorded fused_avoid --log-dir log, offline.

Standard library only; no ROS, camera or robot. Every recorded input is fed
back with its original receive time, and each recorded decision is compared
with the replayed one.

    python3 tools/replay_fused_log.py runs/fused_avoid/fused_avoid_<stamp>.jsonl
    python3 tools/replay_fused_log.py runs/fused_avoid            # newest log in a directory
    python3 tools/replay_fused_log.py LOG --set stop_cm=60 --set avoid_speed=0.03

Exit status: 0 when every decision matches; 1 on a mismatch (the controller
code changed behaviour for this log); 2 on unreadable input. With --set it is a
"what if" replay: differences are expected, reported, and exit status is 0.

Turning a field problem into a regression test: keep the log (for example
under tests/data/), confirm it replays with 0 mismatches, change the code or
parameters, and replay again to see exactly which decisions changed.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fused_avoid  # noqa: E402


def resolve_log(path):
    path = Path(path)
    if path.is_dir():
        logs = sorted(path.glob('fused_avoid_*.jsonl'), key=lambda p: p.stat().st_mtime)
        if not logs:
            raise ValueError(f'No fused_avoid_*.jsonl log in {path}')
        return logs[-1]
    return path


def parse_overrides(items):
    overrides = {}
    for item in items:
        name, sep, text = item.partition('=')
        if not sep or not name:
            raise ValueError(f'--set expects NAME=VALUE, got {item!r}')
        try:
            overrides[name] = json.loads(text)
        except json.JSONDecodeError:
            raise ValueError(f'--set {name}: value must be JSON (number, true/false, [list])') from None
    return overrides


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('log', help='Log file, or a --log-dir directory (newest log is used)')
    parser.add_argument('--set', action='append', default=[], metavar='NAME=VALUE',
                        help='Override a parameter for a what-if replay (repeatable)')
    parser.add_argument('--max-report', type=int, default=20,
                        help='Maximum number of differing decisions to print')
    parser.add_argument('--json', action='store_true', help='Print the result as JSON')
    args = parser.parse_args(argv)
    try:
        path = resolve_log(args.log)
        records = fused_avoid.read_log(path)
        overrides = parse_overrides(args.set)
        result = fused_avoid.replay_records(records, overrides)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 2
    mismatches = result['mismatches']
    if args.json:
        print(json.dumps({'log': str(path), 'overrides': overrides, 'steps': result['steps'],
                          'mismatches': len(mismatches),
                          'first_mismatches': mismatches[:args.max_report]}, indent=2))
    else:
        mode = 'what-if replay with ' + json.dumps(overrides) if overrides else 'replay'
        print(f'{path}: {mode}: {result["steps"]} decisions, {len(mismatches)} mismatches')
        for m in mismatches[:args.max_report]:
            print(f'  line {m["index"] + 1} t={m["t"]:.3f} logged={m["logged"]} '
                  f'replayed={m["replayed"]}')
        if len(mismatches) > args.max_report:
            print(f'  ... {len(mismatches) - args.max_report} more')
        if overrides and mismatches:
            print('Differences are expected in a what-if replay.')
    if overrides:
        return 0
    return 1 if mismatches else 0


if __name__ == '__main__':
    raise SystemExit(main())
