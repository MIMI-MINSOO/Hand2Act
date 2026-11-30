"""Absolute replay: scene registration, stacking goals and gap filling, without recordings."""

import numpy as np
import pytest

from handdata.apps import absolute_replay as ar


def scene_points(heights=(.041, .044, .039), y=(.12, 0., -.12), tilt=.45, distance=.53):
    """Points of a table with three cubes seen by a tilted 848x480 camera, ray cast."""
    f, n = 619., np.array([0, -np.sin(tilt), -np.cos(tilt)])
    v, u = np.mgrid[0:480, 0:848]
    rays = np.stack([(u - 424) / f, (v - 240) / f, np.ones_like(u, float)], -1)
    c = -distance * n
    B = ar.work_axes(n)
    depth = -distance / (rays @ n)
    for h, side in zip(heights, y):
        t = -(distance - h) / (rays @ n)                              # top face plane
        W = (rays * t[..., None] - c) @ B.T
        half = h / 2
        hit = (np.abs(W[..., 0] - .2) < half) & (np.abs(W[..., 1] - side) < half)
        depth = np.where(hit, t, depth)
    return rays * depth[..., None], n, c


def test_table_and_cubes_are_recovered_left_to_right():
    P, n, c = scene_points()
    q = P[200:470, 100:700].reshape(-1, 3)
    got_c, got_n = ar.fit_table(q[::30])
    assert np.degrees(np.arccos(got_n @ n)) < .3 and abs((got_c - c) @ n) < .001
    B = ar.work_axes(got_n)
    assert np.allclose(B @ B.T, np.eye(3), atol=1e-9) and np.linalg.det(B) > 0
    cubes = ar.find_cubes(P, got_c, B)
    assert [round(k[1] * 1e3) for k in cubes] == pytest.approx([41, 44, 39], abs=1)
    assert np.diff([k[0][1] for k in cubes]) == pytest.approx([-.12, -.12], abs=.004)
    with pytest.raises(ValueError):
        ar.find_cubes(P, got_c, B, count=2)


def test_goals_accumulate_real_heights():
    cubes = np.array([[0, .12, .0205], [0, 0, .022], [0, -.12, .0195]])
    events = [ar.parse_event("left:1010:1172:0:2"), ar.parse_event("right:768:900:2:1")]
    ar.goals(events, cubes, [.041, .044, .039])
    left, right = events
    assert np.allclose(right["grasp"], cubes[2]) and np.allclose(right["place"], [0, 0, .044 + .0195])
    assert np.allclose(left["grasp"], cubes[0]) and np.allclose(left["place"], [0, 0, .083 + .0205])


def test_smooth_fills_gaps_without_lag():
    x = np.column_stack([np.linspace(1, 2, 60)] * 3)
    x[20:25] = np.nan
    q, filled = ar.smooth(x)
    assert filled.sum() == 5 and np.allclose(q[5:-5, 0], np.linspace(1, 2, 60)[5:-5], atol=1e-6)
    assert np.all(np.abs(q - np.linspace(1, 2, 60)[:, None]) < .05)                 # ends are not pulled to zero


def test_auto_events_use_the_recorded_gripper_and_reject_ambiguity():
    g = np.ones(100)
    g[20:50] = 0
    g[30:33] = np.nan                                                 # a tracking gap is not an event
    z = {"gripper_right": g, "gripper_left": np.where(np.arange(100) > 60, 0., 1.)}
    assert ar.auto_events(z, {"right": (2, 1)}) == [{"side": "right", "close": 20, "open": 50, "cube": 2, "below": 1}]
    with pytest.raises(ValueError):
        ar.auto_events(z, {"left": (0, 2)})                           # never opens


def test_hand_mask_covers_hand_and_forearm_only():
    uv = np.tile([400., 200.], (21, 1)) + np.random.default_rng(0).normal(0, 20, (21, 2))
    uv[0], uv[9] = [400, 250], [400, 170]
    m = ar.hand_mask([uv, np.full((21, 2), np.nan)], (480, 848))
    assert m[200, 400] and m[400, 400] and not m[200, 600] and not m[60, 400]
