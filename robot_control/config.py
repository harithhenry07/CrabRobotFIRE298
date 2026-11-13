"""Strict validation before any driver is armed. JSON keeps simulation stdlib-only."""
import json
from pathlib import Path
from .servos import Joint, finite


def bounded(value, low, high, label, exclusive=False):
    value = finite(value)
    if not (low < value < high if exclusive else low <= value <= high):
        raise ValueError(f"Invalid {label}: {value}")


def validate(cfg):
    if cfg['driver'] != 'mock':
        raise ValueError("Only mock drivers are implemented; hardware requires a reviewed adapter")
    for key in ('tick_hz', 'command_timeout', 'max_tick_gap', 'sensor_stale_seconds'):
        bounded(cfg[key], 0, 10000, key, True)
    if cfg['max_tick_gap'] <= 1 / cfg['tick_hz']:
        raise ValueError('max_tick_gap must exceed the nominal control period')
    joints = {name: Joint(**spec) for name, spec in cfg['joints'].items()}
    if not joints or len({j.channel for j in joints.values()}) != len(joints):
        raise ValueError('Missing joints or duplicate channels')
    used = []
    gait = cfg['gait']
    pattern = gait.get('pattern', 'sweep_lift')
    if pattern not in ('sweep_lift', 'steering_step'):
        raise ValueError('Unknown gait pattern')
    if pattern == 'steering_step':
        for key in ('steering_angle', 'stroke_center', 'stroke_amplitude'):
            bounded(gait[key], 0, 180, key)
        if gait['stroke_amplitude'] > gait['stroke_center']:
            raise ValueError('Stroke amplitude must not exceed stroke center')
    for key in ('frequency_hz', 'acceleration'):
        bounded(gait[key], 0, 100, key, True)
    bounded(gait['stance_fraction'], 0, 1, 'stance fraction', True)
    for key in ('shoulder_amplitude', 'knee_lift'):
        bounded(gait[key], 0, 180, key)
    if not cfg['legs']:
        raise ValueError('At least one leg is required')
    for name, leg in cfg['legs'].items():
        if leg['side'] not in (-1, 1):
            raise ValueError(f'{name}: side must be -1 or 1')
        bounded(leg['phase'], 0, 1, 'phase')
        for value in leg['dimensions_mm'].values():
            if value is not None:
                bounded(value, 0, 10000, 'dimension', True)
        shoulder, knee = joints[leg['shoulder']], joints[leg['knee']]
        if pattern == 'steering_step':
            center = finite(leg.get('steering_center', 0))
            shoulder.check(center - gait['steering_angle'])
            shoulder.check(center + gait['steering_angle'])
            knee.check(gait['stroke_center'] - gait['stroke_amplitude'])
            knee.check(gait['stroke_center'] + gait['stroke_amplitude'])
        else:
            shoulder.check(-gait['shoulder_amplitude'])
            shoulder.check(gait['shoulder_amplitude'])
            knee.check(gait['knee_lift'])
        used.extend([leg['shoulder'], leg['knee']])
    paddle = cfg['paddles']
    if type(paddle['enabled']) is not bool:
        raise ValueError('paddles.enabled must be boolean')
    for key in ('frequency_hz', 'acceleration'):
        bounded(paddle[key], 0, 100, key, True)
    bounded(paddle['stroke_degrees'], 0, 180, 'stroke')
    for side in ('left', 'right'):
        joint = joints[paddle[side]]
        joint.check(-paddle['stroke_degrees'])
        joint.check(paddle['stroke_degrees'])
        used.append(paddle[side])
    if len(set(used)) != len(used):
        raise ValueError('Legs and paddles must have distinct joints')
    mapper = cfg['controller']
    bounded(mapper['deadzone'], 0, .99, 'deadzone')
    bounded(mapper['default_speed'], 0, 1, 'default speed')
    for spec in [*mapper['axes'].values(), *([mapper['speed_axis']] if mapper.get('speed_axis') else [])]:
        if type(spec['index']) is not int or spec['index'] < 0 or spec['sign'] not in (-1, 1):
            raise ValueError('Invalid axis mapping')
    for action in ('start', 'stop', 'estop', 'reset', 'mode'):
        index = mapper['buttons'][action]
        if type(index) is not int or index < 0:
            raise ValueError('Invalid button mapping')
    if len(set(mapper['buttons'].values())) != len(mapper['buttons']):
        raise ValueError('Buttons must have distinct mappings')
    for name, spec in cfg['sensors'].items():
        if spec['driver'] != 'simulated':
            raise ValueError('Only simulated sensors are implemented')
        for key in ('period_seconds',):
            bounded(spec[key], 0, cfg['sensor_stale_seconds'], key, True)
        for key in ('scale', 'offset', 'minimum', 'maximum', 'value'):
            finite(spec[key])
        if spec['minimum'] >= spec['maximum'] or spec['scale'] == 0:
            raise ValueError(f'{name}: invalid sensor calibration/range')
        if type(spec['required']) is not bool:
            raise ValueError('required must be boolean')
        for key in ('trip_below', 'trip_above'):
            if spec.get(key) is not None:
                finite(spec[key])
    return cfg


def load_config(path):
    path = Path(path).resolve()
    cfg = validate(json.loads(path.read_text()))
    cfg['log_dir'] = str((path.parent / cfg['log_dir']).resolve())
    return cfg
