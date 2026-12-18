"""Independent per-sensor workers isolate blocking I/O from the control loop."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
from typing import Protocol
import uuid
from .servos import finite


class Sensor(Protocol):
    def initialize(self) -> None: ...
    def read(self) -> float: ...
    def close(self) -> None: ...


class SimulatedSensor:
    def __init__(self, value):
        self.value = value
        self.connected = True

    def initialize(self):
        if not self.connected:
            raise ConnectionError('Sensor disconnected')

    def read(self):
        if not self.connected:
            raise ConnectionError('Sensor disconnected')
        return self.value

    def close(self):
        pass


def sample(name, sensor, spec):
    record = dict(timestamp=datetime.now(timezone.utc).isoformat(), sensor=name,
                  unit=spec['unit'], raw=None, value=None, valid=False, error=None)
    try:
        raw = finite(sensor.read())
        record['raw'] = raw
        value = finite(raw * spec['scale'] + spec['offset'])
        if not spec['minimum'] <= value <= spec['maximum']:
            raise ValueError('Calibrated reading outside configured range')
        if spec['unit'] == 'boolean' and value not in (0, 1):
            raise ValueError('Leak reading must be 0 or 1')
        record.update(value=value, valid=True)
    except Exception as exc:
        record['error'] = f'{type(exc).__name__}: {exc}'
    return record


class SensorLog:
    """Append-only JSON Lines and matching CSV, one unique pair per run."""
    def __init__(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        stem = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_') + uuid.uuid4().hex[:8]
        self.json_path, self.csv_path = directory / (stem+'.jsonl'), directory / (stem+'.csv')
        self.lock = threading.Lock()

    def write(self, record):
        with self.lock:
            with self.json_path.open('a') as stream:
                stream.write(json.dumps(record, allow_nan=False)+'\n')
            exists = self.csv_path.exists()
            with self.csv_path.open('a', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(record))
                if not exists:
                    writer.writeheader()
                writer.writerow(record)


class SensorService:
    def __init__(self, specs, logger, sensors=None):
        self.specs, self.logger = specs, logger
        self.sensors = sensors if sensors is not None else {k: SimulatedSensor(v['value']) for k,v in specs.items()}
        self.latest = {}
        self.errors = {}
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.threads = []

    def _worker(self, name):
        sensor, spec = self.sensors[name], self.specs[name]
        initialized = False
        try:
            while not self.stop_event.is_set():
                if not initialized:
                    try:
                        sensor.initialize()
                        initialized = True
                    except Exception as exc:
                        record = dict(timestamp=datetime.now(timezone.utc).isoformat(), sensor=name,
                                      unit=spec['unit'], raw=None, value=None, valid=False,
                                      error=f'Initialization: {exc}')
                if initialized:
                    record = sample(name, sensor, spec)
                    if not record['valid']:
                        initialized = False
                with self.lock:
                    self.latest[name] = (time.monotonic(), record)
                try:
                    self.logger.write(record)
                    with self.lock:
                        self.errors.pop(name, None)
                except Exception as exc:
                    with self.lock:
                        self.errors[name] = f'Logging: {exc}'
                self.stop_event.wait(spec['period_seconds'])
        finally:
            try:
                sensor.close()
            except Exception as exc:
                with self.lock:
                    self.errors[name] = f'Close: {exc}'

    def start(self):
        for name in self.specs:
            thread = threading.Thread(target=self._worker, args=(name,), daemon=True, name=f'sensor-{name}')
            self.threads.append(thread)
            thread.start()

    def snapshot(self):
        with self.lock:
            return dict(self.latest), dict(self.errors)

    def fault(self, now, stale):
        latest, errors = self.snapshot()
        if errors:
            return next(iter(errors.values()))
        for name, spec in self.specs.items():
            entry = latest.get(name)
            if entry is None or now-entry[0] > stale or not entry[1]['valid']:
                if spec['required']:
                    return f'{name}: missing, stale or invalid reading'
                continue
            value = entry[1]['value']
            if ((spec.get('trip_below') is not None and value < spec['trip_below']) or
                    (spec.get('trip_above') is not None and value > spec['trip_above'])):
                return f'{name}: safety threshold exceeded'
        return None

    def close(self):
        self.stop_event.set()
        deadline = time.monotonic() + 1
        for thread in self.threads:
            thread.join(max(0, deadline-time.monotonic()))
        # Hung drivers are daemon threads; stale readings already inhibit motion.
        # Hardware adapters must provide bounded I/O and cancellation themselves.
