"""Joint coordinates are degrees relative to a calibrated neutral position."""
from dataclasses import dataclass
import math
from typing import Protocol


def finite(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Expected a finite number, got {value!r}")
    return float(value)


class ServoDriver(Protocol):
    """Implement bounded writes and a hardware-reviewed stop policy before deployment.

    safe_stop must work even after a partially failed write. A real driver needs
    an independent watchdog and output inhibit; Python is not a safety circuit.
    """
    def write(self, channel: str, degrees: float) -> None: ...
    def safe_stop(self) -> None: ...
    def arm(self) -> None: ...
    def close(self) -> None: ...


class MockServoDriver:
    def __init__(self):
        self.angles: dict[str, float] = {}
        self.enabled = False
        self.stop_count = 0

    def write(self, channel, degrees):
        if not self.enabled:
            raise RuntimeError("Servo outputs are inhibited")
        self.angles[channel] = finite(degrees)

    def safe_stop(self):
        self.enabled = False
        self.stop_count += 1

    def arm(self):
        self.enabled = True

    def close(self):
        self.safe_stop()


@dataclass(frozen=True)
class Joint:
    channel: str
    minimum: float
    maximum: float
    neutral: float
    direction: int
    offset: float
    output_minimum: float
    output_maximum: float
    rate: float

    def __post_init__(self):
        for key in ('minimum', 'maximum', 'neutral', 'offset', 'output_minimum', 'output_maximum', 'rate'):
            finite(getattr(self, key))
        if (not isinstance(self.channel, str) or not self.channel or
                self.direction not in (-1, 1) or isinstance(self.direction, bool) or
                not self.minimum <= 0 <= self.maximum or self.minimum >= self.maximum or
                self.rate <= 0 or self.output_minimum >= self.output_maximum):
            raise ValueError("Invalid joint limits, channel, direction or rate")
        for angle in (self.minimum, self.maximum):
            output = self.neutral + self.offset + self.direction * angle
            if not self.output_minimum <= output <= self.output_maximum:
                raise ValueError("Joint range exceeds calibrated servo output limits")

    def check(self, angle):
        angle = finite(angle)
        if not self.minimum <= angle <= self.maximum:
            raise ValueError(f"{self.channel}: {angle} outside [{self.minimum}, {self.maximum}]")
        return angle

    def output(self, angle):
        return self.neutral + self.offset + self.direction * self.check(angle)


class ServoBank:
    """Validate a whole pose before changing targets; rate-limit each output."""
    def __init__(self, joints: dict[str, Joint], driver: ServoDriver):
        if len({j.channel for j in joints.values()}) != len(joints):
            raise ValueError("Servo channels must be unique")
        self.joints, self.driver = joints, driver
        self.positions = dict.fromkeys(joints, 0.0)
        self.targets = dict(self.positions)
        self.active: set[str] = set()
        self.armed = False

    def arm(self, active):
        active = set(active)
        if not active <= self.joints.keys():
            raise ValueError("Unknown joint")
        self.driver.arm()
        self.active, self.armed = active, True
        self.targets = dict(self.positions)

    def pose(self, angles):
        if not self.armed:
            raise RuntimeError("Movement inhibited")
        checked = {}
        for name, angle in angles.items():
            if name not in self.active:
                raise ValueError(f"Inactive joint: {name}")
            checked[name] = self.joints[name].check(angle)
        self.targets.update(checked)

    def tick(self, dt):
        dt = finite(dt)
        if dt < 0:
            raise ValueError("Negative timestep")
        if not self.armed:
            return
        try:
            for name in sorted(self.active):
                joint = self.joints[name]
                delta = self.targets[name] - self.positions[name]
                angle = self.positions[name] + max(-joint.rate * dt, min(joint.rate * dt, delta))
                self.driver.write(joint.channel, joint.output(angle))
                self.positions[name] = angle
        except Exception:
            self.stop()
            raise

    def stop(self):
        self.armed = False
        self.targets = dict(self.positions)
        self.active.clear()
        self.driver.safe_stop()
