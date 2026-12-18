"""Input mapping is independent of transport and robot motion."""
from dataclasses import dataclass
from .servos import finite


@dataclass(frozen=True)
class Command:
    forward: float = 0.0
    turn: float = 0.0
    speed: float = 0.5
    step: float = 1.0
    action: str = 'move'
    mode: str = 'walk'

    def __post_init__(self):
        for name in ('forward', 'turn', 'speed', 'step'):
            finite(getattr(self, name))
        if not (-1 <= self.forward <= 1 and -1 <= self.turn <= 1 and
                0 <= self.speed <= 1 and 0 <= self.step <= 1):
            raise ValueError("Command outside normalized range")
        if self.action not in {'move', 'start', 'stop', 'estop', 'reset', 'disconnect', 'mode'}:
            raise ValueError("Unknown action")
        if self.mode not in {'walk', 'paddle', 'manual'}:
            raise ValueError("Unknown mode")

    @property
    def neutral(self):
        return self.forward == 0 and self.turn == 0


class JoystickMapper:
    def __init__(self, config):
        self.config = config
        self.previous = set()
        self.mode = 'walk'

    def map(self, axes, buttons, connected=True):
        if not connected:
            self.previous.clear()
            return Command(action='disconnect')
        def axis(name):
            spec = self.config['axes'][name]
            raw = finite(axes[spec['index']])
            if not -1 <= raw <= 1:
                raise ValueError("Joystick axis outside [-1, 1]")
            raw *= spec['sign']
            dead = self.config['deadzone']
            return 0.0 if abs(raw) <= dead else (1 if raw > 0 else -1) * (abs(raw)-dead)/(1-dead)
        pressed = {name for name, index in self.config['buttons'].items() if buttons[index]}
        edges = pressed - self.previous
        self.previous = pressed
        # Safety buttons are level-triggered; rearming/mode buttons are edge-triggered.
        action = next((x for x in ('estop', 'stop') if x in pressed), None)
        if action is None:
            action = next((x for x in ('reset', 'mode', 'start') if x in edges), 'move')
        if action == 'mode':
            self.mode = 'paddle' if self.mode == 'walk' else 'walk'
        speed_spec = self.config.get('speed_axis')
        speed = self.config['default_speed'] if speed_spec is None else (
            finite(axes[speed_spec['index']]) * speed_spec['sign'] + 1) / 2
        return Command(axis('forward'), axis('turn'), speed, action=action, mode=self.mode)


class PygameController:
    """Optional local USB/Bluetooth host input, not an underwater link.

    Requires pygame installed separately. Never retransmit cached commands from
    a remote bridge: heartbeats must reflect fresh controller/link health.
    """
    def __init__(self, mapping, index=0):
        import pygame
        self.pg = pygame
        pygame.init()
        pygame.joystick.init()
        if index >= pygame.joystick.get_count():
            pygame.quit()
            raise RuntimeError("No controller at selected index")
        self.device = pygame.joystick.Joystick(index)
        self.device.init()
        self.mapper = JoystickMapper(mapping)
        self.connected = True

    def poll(self):
        for event in self.pg.event.get():
            if event.type == self.pg.JOYDEVICEREMOVED and event.instance_id == self.device.get_instance_id():
                self.connected = False
        if not self.connected:
            return self.mapper.map([], [], False)
        return self.mapper.map([self.device.get_axis(i) for i in range(self.device.get_numaxes())],
                               [self.device.get_button(i) for i in range(self.device.get_numbuttons())])

    def close(self):
        self.pg.quit()
