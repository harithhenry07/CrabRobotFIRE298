"""Run the unchanged vision CLI in a separate process, with independent recording."""
from pathlib import Path
import signal
import subprocess
import sys


class VisionProcess:
    def __init__(self, config='config.yaml', source=None, camera_only=False, factory=subprocess.Popen):
        root = Path(__file__).resolve().parents[1]
        self.command = [sys.executable, str(root/'main.py'), '--config', str(Path(config).resolve()), '--headless']
        if source is not None:
            self.command += ['--source', str(source)]
        if camera_only:
            self.command.append('--camera-only')
        self.factory = factory
        self.process = None
        self.forced_shutdown = False

    def start(self):
        self.process = self.factory(self.command)

    def status(self):
        if self.process is None:
            return 'disabled'
        code = self.process.poll()
        return 'running' if code is None else ('finished' if code == 0 else f'failed ({code})')

    def close(self):
        if self.process is None or self.process.poll() is not None:
            return
        self.process.send_signal(signal.SIGINT)  # existing CLI finalizes active recording
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.forced_shutdown = True
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)
