"""Steering-servo + leg-stroke behavior, without assuming a physical linkage."""
from copy import deepcopy
from pathlib import Path
import pytest
from robot_control.config import load_config, validate
from robot_control.controller import Command
from robot_control.motion import Gait
from robot_control.runtime import Robot, State


@pytest.fixture
def cfg():
    return load_config(Path(__file__).resolve().parents[1] / 'robot_config.json')


def test_straight_heading_is_constant_while_lower_servo_cycles(cfg):
    gait = Gait(cfg['legs'], cfg['gait'])
    samples = [gait.pose(1, 0, 1, 1, .02) for _ in range(300)]
    for leg in cfg['legs'].values():
        assert {p[leg['shoulder']] for p in samples} == {0}
        stroke = [p[leg['knee']] for p in samples[100:]]
        assert max(stroke) - min(stroke) > 29
        assert all(5 <= angle <= 35 for angle in stroke)


def test_heading_independent_of_phase_and_speed_with_per_leg_center(cfg):
    cfg['legs']['left_front']['steering_center'] = 3
    validate(cfg)
    for speed in (0, .25, 1):
        gait = Gait(cfg['legs'], cfg['gait'])
        for _ in range(100):
            pose = gait.pose(1, .5, speed, 1, .02)
            assert pose['left_front_shoulder'] == 13
            assert pose['right_front_shoulder'] == 10
            if speed == 0:
                assert pose['left_front_knee'] == 0


def test_alternating_pairs_have_different_strokes(cfg):
    gait = Gait(cfg['legs'], cfg['gait'])
    gait.forward = 1
    pose = gait.pose(1, 0, 1, 1, 0)
    assert pose['left_front_knee'] == pose['right_rear_knee']
    assert pose['right_front_knee'] == pose['left_rear_knee']
    assert pose['left_front_knee'] != pose['right_front_knee']


def test_reverse_changes_stroke_order_within_same_range(cfg):
    poses = []
    for sign in (1, -1):
        gait = Gait(cfg['legs'], cfg['gait'])
        gait.forward = sign
        poses.append(gait.pose(sign, 0, 1, 1, 0))
    assert poses[0]['left_front_knee'] == 35
    assert poses[1]['left_front_knee'] == 5
    assert poses[0]['left_front_shoulder'] == poses[1]['left_front_shoulder'] == 0


def test_step_zero_and_neutral_deceleration(cfg):
    gait = Gait(cfg['legs'], cfg['gait'])
    gait.forward = 1
    assert gait.pose(1, 0, 1, 0, .02)['left_front_knee'] == 0
    for _ in range(100):
        pose = gait.pose(0, 0, 1, 1, .02)
    assert all(value == 0 for value in pose.values())


@pytest.mark.parametrize('patch', [
    {'pattern':'unknown'}, {'steering_angle':51},
    {'stroke_center':40,'stroke_amplitude':15},
    {'stroke_center':10,'stroke_amplitude':15},
    {'stroke_amplitude':float('nan')},
])
def test_unsafe_pattern_config_rejected(cfg, patch):
    cfg['gait'].update(patch)
    with pytest.raises(ValueError):
        validate(cfg)


def test_individual_steering_and_step_remain_manual_and_isolated(cfg):
    robot = Robot(cfg, selected_leg='left_front')
    robot.tick(0)
    robot.accept(Command(action='start', mode='manual'), 0)
    robot.position({'left_front_shoulder':10, 'left_front_knee':15})
    for i in range(1, 26):
        robot.accept(Command(mode='manual'), i*.02)
        robot.tick(i*.02)
    assert robot.bank.positions['left_front_shoulder'] == 10
    assert robot.bank.positions['left_front_knee'] == 15
    assert set(robot.bank.driver.angles) == {'left_front_shoulder','left_front_knee'}
    robot.accept(Command(action='estop'), .51)
    assert robot.state == State.STOPPED and not robot.bank.armed


def test_legacy_config_without_pattern_keeps_original_behavior(cfg):
    cfg = deepcopy(cfg)
    del cfg['gait']['pattern']
    validate(cfg)
    gait = Gait(cfg['legs'], cfg['gait'])
    pose = gait.pose(1,0,1,1,.02)
    assert pose['left_front_shoulder'] > 0
    assert pose['right_front_shoulder'] < 0


def test_active_pattern_limits_do_not_require_unused_legacy_sweep(cfg):
    cfg['joints']['left_front_shoulder'].update(minimum=-20, maximum=20)
    validate(cfg)  # Steering fits; unused legacy sweep is +/-30.
    cfg['legs']['left_front']['steering_center'] = 1
    with pytest.raises(ValueError):
        validate(cfg)
