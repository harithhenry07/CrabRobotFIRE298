"""Deterministic safety/motion checks; all servo and sensor hardware is mocked."""
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import threading
import time
from unittest.mock import Mock
import pytest
from robot_control.config import load_config, validate
from robot_control.controller import Command, JoystickMapper
from robot_control.motion import Gait, Paddles
from robot_control.runtime import Robot, State
from robot_control.servos import Joint, MockServoDriver
from robot_control.sensors import SimulatedSensor, SensorLog, SensorService, sample
from robot_control.vision import VisionProcess
from robot_control.__main__ import dispatch

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg():
    return load_config(ROOT/'robot_config.json')


def start(robot, mode='walk'):
    robot.tick(0)
    robot.accept(Command(action='start', mode=mode), 0)


def run_ticks(robot, command, n=30, origin=0):
    for i in range(1,n+1):
        now = origin+i*.02
        robot.accept(command, now)
        robot.tick(now)


@pytest.mark.parametrize('angle', [-51, 51, float('nan'), float('inf'), True])
def test_reject_unsafe_joint_angles(cfg, angle):
    joint = Joint(**cfg['joints']['left_front_shoulder'])
    with pytest.raises(ValueError):
        joint.output(angle)


def test_calibration_direction_and_output_bounds(cfg):
    spec = cfg['joints']['left_front_shoulder']
    spec.update(direction=-1, offset=5)
    joint = Joint(**spec)
    assert joint.output(50) == 45
    assert joint.output(-50) == 145
    spec['output_maximum'] = 140
    with pytest.raises(ValueError):
        Joint(**spec)


def test_atomic_pose_and_slew(cfg):
    robot = Robot(cfg)
    start(robot, 'manual')
    before = dict(robot.bank.targets)
    with pytest.raises(ValueError):
        robot.bank.pose({'left_front_shoulder':30,'right_front_shoulder':500})
    assert robot.bank.targets == before
    robot.position({'left_front_shoulder':30})
    robot.tick(.02)
    assert robot.bank.positions['left_front_shoulder'] == pytest.approx(1.2)


def test_walk_alternation_reverse_turn_and_acceleration(cfg):
    cfg['gait']['pattern'] = 'sweep_lift'
    gait = Gait(cfg['legs'], cfg['gait'])
    first = gait.pose(1,0,1,1,.02)
    assert gait.forward == pytest.approx(.03)
    assert first['left_front_shoulder'] > 0
    assert first['right_front_shoulder'] < 0
    for _ in range(100):
        pose = gait.pose(-1,0,1,1,.02)
    assert gait.forward == -1
    assert all(math.isfinite(v) for v in pose.values())
    gait.reset()
    gait.pose(0,1,1,1,.02)
    assert gait.turn > 0 and gait.forward == 0
    gait.pose(0,0,1,1,.01)
    assert gait.turn == pytest.approx(.015)
    gait.pose(0,0,1,1,.01)
    assert gait.turn == 0


def test_arbitrary_leg_count_and_phase(cfg):
    cfg['legs'] = {k:v for k,v in cfg['legs'].items() if k == 'left_front'}
    robot = Robot(cfg)
    start(robot)
    run_ticks(robot, Command(forward=1))
    assert set(robot.bank.driver.angles) == {'left_front_shoulder','left_front_knee'}


def test_single_leg_never_writes_others(cfg):
    robot = Robot(cfg, selected_leg='right_rear')
    start(robot)
    run_ticks(robot, Command(forward=1))
    assert set(robot.bank.driver.angles) == {'right_rear_shoulder','right_rear_knee'}
    assert any(v != 90 for v in robot.bank.driver.angles.values())


@pytest.mark.parametrize('action', ['estop','stop','disconnect'])
def test_stop_latched_and_explicit_neutral_reset(cfg, action):
    robot = Robot(cfg)
    start(robot)
    run_ticks(robot, Command(forward=1), 5)
    robot.accept(Command(action=action), .11)
    angles = dict(robot.bank.driver.angles)
    assert robot.state == State.STOPPED and not robot.bank.driver.enabled
    run_ticks(robot, Command(forward=1), origin=.12)
    assert robot.bank.driver.angles == angles
    robot.accept(Command(action='start'), .8)
    assert not robot.bank.armed
    robot.accept(Command(action='reset',forward=1), .81)
    assert robot.state == State.STOPPED
    robot.accept(Command(action='reset'), .82)
    assert robot.state == State.IDLE and not robot.bank.armed
    robot.accept(Command(action='start'), .83)
    assert robot.bank.armed


def test_timeout_even_when_late_packet_arrives_before_tick(cfg):
    robot = Robot(cfg)
    start(robot)
    robot.accept(Command(forward=1), 1)
    assert robot.state == State.STOPPED
    assert 'timeout' in robot.reason


def test_timeout_without_input(cfg):
    robot = Robot(cfg)
    start(robot)
    for i in range(1,41):
        robot.tick(i*.02)
    assert robot.state == State.STOPPED and not robot.bank.armed


def test_loop_stall(cfg):
    robot = Robot(cfg)
    start(robot)
    robot.tick(.3)
    assert robot.state == State.ERROR and not robot.bank.armed


def test_no_auto_start_or_non_neutral_start(cfg):
    robot = Robot(cfg)
    robot.accept(Command(forward=1), 0)
    robot.accept(Command(action='start',forward=1), .01)
    robot.tick(.02)
    assert robot.state == State.IDLE and robot.bank.driver.angles == {}


def test_driver_failure_inhibits(cfg):
    driver = MockServoDriver()
    driver.write = Mock(side_effect=OSError('bus failed'))
    robot = Robot(cfg, driver)
    start(robot)
    robot.tick(.02)
    assert robot.state == State.ERROR and not driver.enabled


def test_joystick_mapping_deadzone_buttons_and_disconnect(cfg):
    mapper = JoystickMapper(cfg['controller'])
    cmd = mapper.map([.05,-1],[1,0,0,0,0])
    assert cmd.forward == 1 and cmd.turn == 0 and cmd.action == 'start'
    assert mapper.map([0,0],[1,0,0,0,0]).action == 'move'
    assert mapper.map([0,0],[1,1,1,0,0]).action == 'estop'
    assert mapper.map([],[],False).action == 'disconnect'
    assert mapper.map([0,0],[0,0,0,0,1]).mode == 'paddle'


def test_remapped_controller_speed(cfg):
    cfg['controller']['axes']['forward'] = dict(index=2,sign=1)
    cfg['controller']['speed_axis'] = dict(index=3,sign=-1)
    cmd = JoystickMapper(cfg['controller']).map([0,0,1,-.5], [0]*5)
    assert cmd.forward == 1 and cmd.speed == .75


@pytest.mark.parametrize('value', [float('nan'),float('inf'),2])
def test_bad_controller_values(cfg, value):
    with pytest.raises(ValueError):
        JoystickMapper(cfg['controller']).map([value,0],[0]*5)


def test_paddles_disabled_and_differential_limits(cfg):
    robot = Robot(cfg)
    start(robot, 'paddle')
    assert robot.state == State.ERROR and not robot.bank.armed
    cfg['paddles']['enabled'] = True
    robot = Robot(cfg)
    start(robot, 'paddle')
    run_ticks(robot, Command(forward=.5,turn=.5,speed=1,mode='paddle'))
    assert set(robot.bank.driver.angles) == {'paddle_left','paddle_right'}
    assert robot.bank.positions['paddle_left'] == 0
    assert robot.bank.positions['paddle_right'] != 0
    assert all(abs(v) <= 25 for v in robot.bank.positions.values())
    paddles = Paddles(cfg['paddles'])
    pose = paddles.pose(1,0,1,.1)
    assert pose['paddle_left'] == pose['paddle_right']


def test_sensor_calibration_logging_and_timestamp(cfg,tmp_path):
    spec = cfg['sensors']['temperature']
    spec.update(scale=2,offset=1)
    record = sample('temperature',SimulatedSensor(10),spec)
    assert record['value'] == 21 and record['valid']
    assert record['timestamp'].endswith('+00:00')
    log = SensorLog(tmp_path)
    log.write(record)
    assert json.loads(log.json_path.read_text()) == record
    with log.csv_path.open() as stream:
        assert list(csv.DictReader(stream))[0]['value'] == '21.0'


@pytest.mark.parametrize('raw', [float('nan'),float('inf'),10000,None])
def test_invalid_readings(cfg,raw):
    record = sample('temperature',SimulatedSensor(raw),cfg['sensors']['temperature'])
    assert not record['valid'] and record['value'] is None and record['error']
    json.dumps(record,allow_nan=False)


def test_disconnected_sensor(cfg):
    sensor = SimulatedSensor(10)
    sensor.connected = False
    assert not sample('temperature',sensor,cfg['sensors']['temperature'])['valid']


def test_leak_battery_invalid_and_stale_safety(cfg,tmp_path):
    service = SensorService(cfg['sensors'],SensorLog(tmp_path))
    for name,sensor in service.sensors.items():
        service.latest[name] = (0,sample(name,sensor,cfg['sensors'][name]))
    assert service.fault(0,3) is None
    cfg['sensors']['battery']['trip_below'] = 13
    assert 'battery' in service.fault(0,3)
    cfg['sensors']['battery']['trip_below'] = None
    service.sensors['leak'].value = 1
    service.latest['leak'] = (0,sample('leak',service.sensors['leak'],cfg['sensors']['leak']))
    robot = Robot(cfg)
    start(robot)
    robot.tick(.02,service.fault(.02,3))
    assert robot.state == State.ERROR and not robot.bank.armed
    assert 'battery' in service.fault(4,3)


def test_blocked_sensor_does_not_block_motion_or_other_sensors(cfg,tmp_path):
    release, entered = threading.Event(), threading.Event()
    class Blocking(SimulatedSensor):
        def read(self):
            entered.set()
            release.wait(3)
            return 20
    service = SensorService(cfg['sensors'],SensorLog(tmp_path))
    service.sensors['temperature'] = Blocking(20)
    service.start()
    try:
        assert entered.wait(1)
        deadline = time.monotonic()+1
        while 'battery' not in service.snapshot()[0] and time.monotonic()<deadline:
            time.sleep(.01)
        assert 'battery' in service.snapshot()[0]
        robot = Robot(cfg)
        start(robot)
        run_ticks(robot,Command(forward=1))
        assert robot.state == State.WALKING
    finally:
        release.set()
        service.close()


def test_logging_failure_is_visible(cfg,tmp_path):
    log = SensorLog(tmp_path)
    log.write = Mock(side_effect=OSError('disk full'))
    service = SensorService(cfg['sensors'],log)
    service.start()
    try:
        deadline = time.monotonic()+1
        while not service.snapshot()[1] and time.monotonic()<deadline:
            time.sleep(.01)
        assert 'Logging' in service.fault(time.monotonic(),3)
    finally:
        service.close()


@pytest.mark.parametrize('mutate', [
    lambda c:c['joints']['left_front_shoulder'].update(rate=-1),
    lambda c:c['joints']['right_front_shoulder'].update(channel='left_front_shoulder'),
    lambda c:c['gait'].update(pattern='sweep_lift', shoulder_amplitude=90),
    lambda c:c['gait'].update(stance_fraction=1),
    lambda c:c['paddles'].update(stroke_degrees=100),
    lambda c:c.update(command_timeout=float('nan')),
    lambda c:c.update(driver='invented-board'),
])
def test_invalid_configuration(cfg,mutate):
    mutate(cfg)
    with pytest.raises(ValueError):
        validate(cfg)


def test_pose_dispatch_and_mode_guard(cfg):
    robot = Robot(cfg,selected_leg='left_front')
    start(robot,'manual')
    dispatch({'type':'pose','angles':{'left_front_knee':25}},robot,JoystickMapper(cfg['controller']),.02)
    robot.tick(.02)
    assert robot.bank.positions['left_front_knee'] > 0
    with pytest.raises(ValueError):
        robot.position({'right_front_knee':20})
    assert robot.state == State.ERROR


def test_vision_process_stop_is_independent(cfg):
    process = Mock()
    process.poll.return_value = None
    vision = VisionProcess(factory=Mock(return_value=process))
    vision.start()
    robot = Robot(cfg)
    start(robot)
    robot.accept(Command(action='estop'),.02)
    assert vision.status() == 'running'
    process.send_signal.assert_not_called()
    vision.close()
    process.send_signal.assert_called_once()
    assert '--headless' in vision.command and vision.command[1].endswith('main.py')


def test_existing_vision_recording_runs_while_robot_stopped(cfg,tmp_path):
    import numpy as np
    from aquatic_vision.recording import EventRecorder
    class Sink:
        def __init__(self,directory,fps,shape):
            self.path = directory/'sim.mp4'
            self.count = 0
        def write(self,*args):
            self.count += 1
        def close(self):
            pass
    robot = Robot(cfg)
    start(robot)
    recorder = EventRecorder(str(tmp_path),10,sink_factory=Sink)
    for i in range(10):
        if i == 1:
            robot.accept(Command(action='estop'),i*.02)
        robot.tick(i*.02)
        recorder.process(np.zeros((8,8,3),dtype=np.uint8),i*.1,True)
    assert robot.state == State.STOPPED and recorder.sink.count == 10
    recorder.close()
    assert len(recorder.saved_paths) == 1


def test_cli_single_leg_demo(cfg,tmp_path):
    cfg['log_dir'] = str(tmp_path/'logs')
    path = tmp_path/'robot.json'
    path.write_text(json.dumps(cfg))
    proc = subprocess.run([sys.executable,'-m','robot_control','--simulate','--demo',
                           '--duration','1','--leg','left_front','--config',str(path)],
                          capture_output=True,text=True,timeout=10,cwd=ROOT)
    assert proc.returncode == 0, proc.stderr
    frames = [json.loads(line) for line in proc.stdout.splitlines()]
    assert any(frame['state'] == 'WALKING' for frame in frames)
    assert list((tmp_path/'logs').glob('*.csv'))


def test_fault_must_clear_before_reset_and_arm(cfg):
    robot = Robot(cfg)
    robot.tick(0,'leak detected')
    robot.accept(Command(action='reset'),.01)
    robot.accept(Command(action='start'),.02)
    assert robot.state == State.ERROR and not robot.bank.armed
    robot.tick(.03,None)
    robot.accept(Command(action='reset'),.04)
    robot.accept(Command(action='start'),.05)
    assert robot.bank.armed


def test_vision_real_child_file_and_motion_concurrent(cfg,tmp_path):
    import cv2
    import numpy as np
    video = tmp_path/'synthetic input.avi'
    writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(64,48))
    assert writer.isOpened()
    for _ in range(20):
        writer.write(np.zeros((48,64,3),dtype=np.uint8))
    writer.release()
    vision = VisionProcess(ROOT/'config.yaml',str(video),camera_only=True)
    robot = Robot(cfg)
    start(robot)
    vision.start()
    try:
        # The independent child is decoding while motion advances and stops.
        run_ticks(robot,Command(forward=.5),10)
        robot.accept(Command(action='estop'),.21)
        assert robot.state == State.STOPPED
        assert vision.process.wait(timeout=15) == 0
        assert vision.status() == 'finished'
    finally:
        vision.close()
        robot.close()
