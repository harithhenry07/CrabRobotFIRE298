"""Geometry-free joint-space trajectories; not validated locomotion or IK."""
import math


def approach(current, target, delta):
    return current + max(-delta, min(delta, target - current))


class Gait:
    def __init__(self, legs, config):
        self.legs, self.config = legs, config
        self.phase = 0.0
        self.forward = self.turn = 0.0

    def reset(self):
        self.forward = self.turn = 0.0
        self.phase = 0.0

    def pose(self, forward, turn, speed, step, dt, selected=None):
        acceleration = self.config['acceleration'] * dt
        self.forward = approach(self.forward, forward * speed, acceleration)
        self.turn = approach(self.turn, turn * speed, acceleration)
        magnitude = max(abs(self.forward), abs(self.turn))
        self.phase = (self.phase + dt * self.config['frequency_hz'] * magnitude) % 1
        result = {}
        for name, leg in self.legs.items():
            if selected is not None and name != selected:
                continue
            drive = max(-1, min(1, self.forward + leg['side'] * self.turn))
            phase = (self.phase + leg['phase']) % 1
            stance = self.config['stance_fraction']
            if phase < stance:
                # Cosine easing gives zero velocity at stance/swing boundaries.
                sweep = math.cos(math.pi * phase / stance)
                lift = 0.0
            else:
                progress = (phase - stance) / (1 - stance)
                sweep = -math.cos(math.pi * progress)
                lift = math.sin(math.pi * progress) ** 2
            result[leg['shoulder']] = self.config['shoulder_amplitude'] * step * drive * sweep
            result[leg['knee']] = self.config['knee_lift'] * abs(drive) * lift
        return result


class Paddles:
    def __init__(self, config):
        self.config = config
        self.phase = 0.0
        self.forward = self.turn = 0.0

    def reset(self):
        self.phase = self.forward = self.turn = 0.0

    def pose(self, forward, turn, speed, dt):
        if not self.config['enabled']:
            raise ValueError("Paddles are disabled")
        delta = self.config['acceleration'] * dt
        self.forward = approach(self.forward, forward * speed, delta)
        self.turn = approach(self.turn, turn * speed, delta)
        self.phase = (self.phase + self.config['frequency_hz'] * dt) % 1
        wave = math.sin(2 * math.pi * self.phase)
        return {self.config[side]: self.config['stroke_degrees'] * wave *
                max(-1, min(1, self.forward + sign * self.turn))
                for side, sign in [('left', -1), ('right', 1)]}
