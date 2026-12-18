"""Single-owner motion state machine; input and watchdog use local monotonic time."""
from enum import Enum
from .config import validate
from .controller import Command
from .motion import Gait, Paddles
from .servos import Joint, MockServoDriver, ServoBank, finite


class State(str, Enum):
    IDLE = 'IDLE'
    WALKING = 'WALKING'
    PADDLING = 'PADDLING'
    MANUAL = 'MANUAL'
    STOPPED = 'STOPPED'
    ERROR = 'ERROR'


class Robot:
    def __init__(self, cfg, driver=None, selected_leg=None):
        validate(cfg)
        if selected_leg is not None and selected_leg not in cfg['legs']:
            raise ValueError('Unknown test leg')
        self.cfg, self.selected_leg = cfg, selected_leg
        self.bank = ServoBank({k: Joint(**v) for k,v in cfg['joints'].items()},
                              driver if driver is not None else MockServoDriver())
        self.gait, self.paddles = Gait(cfg['legs'], cfg['gait']), Paddles(cfg['paddles'])
        self.state, self.reason = State.IDLE, None
        self.command = Command()
        self.last_command = self.last_tick = None
        self.mode = 'walk'
        self.safety_fault = None
        self.bank.stop()

    def stop(self, reason, error=False):
        self.state = State.ERROR if error else State.STOPPED
        self.reason = reason
        self.command = Command()
        self.gait.reset()
        self.paddles.reset()
        try:
            self.bank.stop()
        except Exception as exc:
            self.state = State.ERROR
            self.reason = f'{reason}; safe-stop driver failure: {exc}'

    def accept(self, command: Command, now):
        now = finite(now)
        if self.last_command is not None and now < self.last_command:
            self.stop('Non-monotonic input clock', True)
            return
        # Enforce expiry before accepting a late packet, including start/reset.
        if self.bank.armed and now-self.last_command > self.cfg['command_timeout']:
            self.stop('Controller command timeout')
        self.last_command = now
        if command.action in ('estop', 'stop', 'disconnect'):
            self.stop(command.action)
            return
        if command.action == 'reset':
            if command.neutral and not self.safety_fault and self.state in (State.STOPPED, State.ERROR):
                self.state, self.reason = State.IDLE, None
            return
        if self.state in (State.STOPPED, State.ERROR):
            return
        if command.action == 'mode':
            self.stop('Mode change: reset and start in the requested mode')
            return
        if command.action == 'start':
            if self.state != State.IDLE or not command.neutral or self.safety_fault:
                return
            if command.mode == 'paddle' and (not self.cfg['paddles']['enabled'] or self.selected_leg):
                self.stop('Paddles disabled or single-leg test active', True)
                return
            self.mode = command.mode
            if self.mode == 'paddle':
                active = [self.cfg['paddles'][side] for side in ('left','right')]
            else:
                active = [leg[j] for name,leg in self.cfg['legs'].items()
                          if self.selected_leg is None or name == self.selected_leg
                          for j in ('shoulder','knee')]
            try:
                self.bank.arm(active)
            except Exception as exc:
                self.stop(f'Arm failed: {exc}', True)
                return
            self.state = {'walk':State.WALKING,'paddle':State.PADDLING,'manual':State.MANUAL}[self.mode]
        if self.bank.armed:
            if command.mode != self.mode:
                self.stop('Mode mismatch')
                return
            self.command = command

    def position(self, angles):
        """Individual joints or leg pose, only in explicitly armed manual mode."""
        if self.state != State.MANUAL:
            raise ValueError('Start manual mode before setting joint angles')
        try:
            self.bank.pose(angles)
        except Exception as exc:
            self.stop(f'Invalid manual pose: {exc}', True)
            raise

    def tick(self, now, sensor_fault=None):
        now = finite(now)
        dt = 0 if self.last_tick is None else now-self.last_tick
        self.last_tick = now
        self.safety_fault = sensor_fault
        if sensor_fault:
            if self.state != State.ERROR or self.reason != sensor_fault:
                self.stop(sensor_fault, True)
            return
        if dt < 0 or dt > self.cfg['max_tick_gap']:
            if self.bank.armed:
                self.stop('Control loop deadline missed', True)
            return
        if not self.bank.armed:
            return
        if self.last_command is None or now-self.last_command > self.cfg['command_timeout']:
            self.stop('Controller command timeout')
            return
        try:
            cmd = self.command
            if self.state == State.WALKING:
                self.bank.pose(self.gait.pose(cmd.forward, cmd.turn, cmd.speed, cmd.step, dt, self.selected_leg))
            elif self.state == State.PADDLING:
                self.bank.pose(self.paddles.pose(cmd.forward, cmd.turn, cmd.speed, dt))
            self.bank.tick(dt)
        except Exception as exc:
            self.stop(f'Motion failure: {exc}', True)

    def snapshot(self):
        return dict(state=self.state.value, reason=self.reason, mode=self.mode,
                    armed=self.bank.armed, joint_degrees=dict(self.bank.positions),
                    targets=dict(self.bank.targets))

    def close(self):
        self.stop('Shutdown')
        self.bank.driver.close()
