"""Mac simulation, JSON-line controller transport, and optional local gamepad."""
import argparse
import json
import os
from pathlib import Path
import select
import sys
import time
from .config import load_config
from .controller import Command, JoystickMapper, PygameController
from .runtime import Robot
from .sensors import SensorLog, SensorService
from .vision import VisionProcess


class LineInput:
    """Nonblocking reads with bounded line/buffer size; EOF means disconnection."""
    def __init__(self):
        self.buffer = b''
        self.eof = False

    def poll(self):
        if self.eof:
            return []
        if select.select([sys.stdin], [], [], 0)[0]:
            data = os.read(sys.stdin.fileno(), 4096)
            if not data:
                self.eof = True
                return [{'action':'disconnect'}]
            self.buffer += data
        if len(self.buffer) > 65536:
            raise ValueError('Controller buffer exceeds 64 KiB')
        lines = []
        while b'\n' in self.buffer and len(lines) < 16:
            line, self.buffer = self.buffer.split(b'\n', 1)
            if line.strip():
                lines.append(json.loads(line))
        return lines


def dispatch(packet, robot, mapper, now):
    if not isinstance(packet, dict):
        raise ValueError('Controller packet must be an object')
    kind = packet.get('type', 'command')
    if kind == 'joystick':
        robot.accept(mapper.map(packet['axes'], packet['buttons'], packet.get('connected', True)), now)
    elif kind == 'pose':
        # A pose packet is also a fresh manual-mode heartbeat.
        robot.accept(Command(mode='manual'), now)
        robot.position(packet['angles'])
    elif kind == 'command':
        robot.accept(Command(**{k:v for k,v in packet.items() if k != 'type'}), now)
    else:
        raise ValueError('Unknown controller packet type')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).resolve().parents[1]/'robot_config.json'))
    parser.add_argument('--simulate', action='store_true', help='Required acknowledgment: outputs and sensors are simulated')
    parser.add_argument('--demo', action='store_true', help='Generate fresh demo commands for a bounded run')
    parser.add_argument('--duration', type=float, help='Exit after this many seconds; default 6 with --demo')
    parser.add_argument('--leg', help='Activate only this leg')
    parser.add_argument('--gamepad', type=int, help='Optional pygame controller index')
    parser.add_argument('--vision', action='store_true', help='Also run real camera/Marine Detect in a child process')
    parser.add_argument('--vision-config', default='config.yaml')
    parser.add_argument('--source', help='Vision camera index or video file')
    parser.add_argument('--camera-only', action='store_true')
    args = parser.parse_args()
    if not args.simulate:
        parser.error('Only simulation is implemented; pass --simulate')
    if args.demo and args.gamepad is not None:
        parser.error('Choose either --demo or --gamepad')
    if args.duration is not None and (not 0 < args.duration < float('inf')):
        parser.error('--duration must be positive and finite')
    robot = sensors = vision = gamepad = None
    result = 0
    try:
        cfg = load_config(args.config)
        robot = Robot(cfg, selected_leg=args.leg)
        sensors = SensorService(cfg['sensors'], SensorLog(cfg['log_dir']))
        sensors.start()
        if args.vision:
            vision = VisionProcess(args.vision_config, args.source, args.camera_only)
            vision.start()
        if args.gamepad is not None:
            gamepad = PygameController(cfg['controller'], args.gamepad)
        mapper, input_stream = JoystickMapper(cfg['controller']), LineInput()
        started, next_print = time.monotonic(), 0
        duration = args.duration if args.duration is not None else (6 if args.demo else None)
        demo_started = False
        while duration is None or time.monotonic()-started < duration:
            now = time.monotonic()
            fault = sensors.fault(now, cfg['sensor_stale_seconds'])
            # Gate safety before processing an arm request and again before output.
            robot.tick(now, fault)
            try:
                if args.demo:
                    if not fault and not demo_started:
                        robot.accept(Command(action='reset'), now)
                        robot.accept(Command(action='start'), now)
                        demo_started = True
                    elapsed = now-started
                    robot.accept(Command(forward=0.6 if elapsed < duration*.7 else 0,
                                         turn=0.2 if duration*.35 < elapsed < duration*.7 else 0), now)
                elif gamepad:
                    robot.accept(gamepad.poll(), now)
                else:
                    for packet in input_stream.poll():
                        dispatch(packet, robot, mapper, now)
            except Exception as exc:
                robot.stop(f'Controller input error: {exc}', True)
            # tick above uses the preceding command; a stop from input acts immediately.
            if vision and vision.status().startswith('failed'):
                robot.stop(f'Vision {vision.status()}', True)
                result = 1
            if now >= next_print:
                snapshot = robot.snapshot()
                snapshot.update(vision=vision.status() if vision else 'disabled',
                                sensors={k:v[1] for k,v in sensors.snapshot()[0].items()})
                print(json.dumps(snapshot, allow_nan=False), flush=True)
                next_print = now + 0.5
            time.sleep(max(0, 1/cfg['tick_hz'] - (time.monotonic()-now)))
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f'Robot application error: {exc}', file=sys.stderr)
        result = 1
    finally:
        if robot:
            if robot.state.value == 'ERROR':
                result = 1
            robot.close()
        if sensors:
            sensors.close()
        if vision:
            vision.close()
            if vision.forced_shutdown:
                print('Vision required forced shutdown; inspect the last recording for truncation.', file=sys.stderr)
        if gamepad:
            gamepad.close()
    return result


if __name__ == '__main__':
    raise SystemExit(main())
