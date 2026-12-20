"""Explicit status / enable / disable commands; never sends motion or reset targets."""
import argparse
import json
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['status', 'enable', 'disable'])
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'inference'))
    from feedback_snapshot import snapshot
    from piper_sdk import C_PiperInterface
    arms = {s: C_PiperInterface(can_name='can_'+s) for s in ('left', 'right')}

    def read():
        states = {s: snapshot(a) for s, a in arms.items()}
        now = time.time()
        if any(not 0 <= now-t < 1 for v in states.values() for t in v['stamps']):
            raise RuntimeError('No fresh robot feedback; check power and CAN')
        return states

    try:
        for arm in arms.values():
            arm.ConnectPort(piper_init=False)
        time.sleep(.6)
        before = read()
        after = before
        if args.action != 'status':
            if args.action == 'enable' and any(v['status']['arm_status'] or v['status']['err_code'] for v in before.values()):
                raise RuntimeError('Controller fault; enable not sent')
            for arm in arms.values():
                if args.action == 'enable':
                    arm.EnableArm(7)
                else:
                    arm.DisableArm(7)
            deadline = time.monotonic()+5
            while time.monotonic() < deadline:
                after = read()
                bits = [bit for v in after.values() for bit in v['enabled']]
                if (all(bits) if args.action == 'enable' else not any(bits)):
                    break
                time.sleep(.05)
            else:
                raise RuntimeError(args.action+' not confirmed; no automatic reversal')
        result = dict(action=args.action, unix_time=time.time(), before=before, after=after)
        if args.action != 'status':
            out = Path(__file__).resolve().parents[1]/'logs/arm_power'
            out.mkdir(parents=True, exist_ok=True)
            (out/(str(time.time_ns())+'_'+args.action+'.json')).write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
    finally:
        for arm in arms.values():
            arm.DisconnectPort()


if __name__ == '__main__':
    main()
