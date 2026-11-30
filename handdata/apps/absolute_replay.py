"""Replay a real hand demonstration on the simulated PiPER arms in absolute coordinates.

Offline, simulation only. The recorded session shows real cubes stacked by bare hands.
Depth is used only to register the fixed scene (table plane, cube positions and sizes)
before any hand appears. The hand position is the RGB estimate (`--source palm|pinch`).
`--source depth` is an evaluation-only upper bound: never a control or dataset source.

--event side:close:open:cube:below   frames from the video, cube indices left to right
                                     (0,1,2), `below` is the cube it is placed on
--anchor grasp                       one constant hand->cube offset per hand, taken at its
                                     first close frame (the place frame is the test)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

from ..config import load_config
from ..core.camera import Intrinsics
from ..core.depth_reference import align_depth_to_color, landmark_patches, palm_pose_from_depth
from .teleop import SimScene, _tcp_floor

SIDES = ("right", "left")


def fit_table(points, tol=.004, iters=300, seed=0):
    """RANSAC plane -> (point on it, unit normal toward the camera)."""
    rng, best = np.random.default_rng(seed), None
    for _ in range(iters):
        p = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        inlier = np.abs((points - p[0]) @ (n / np.linalg.norm(n))) < tol
        if best is None or inlier.sum() > best.sum():
            best = inlier
    q = points[best]
    c = q.mean(0)
    n = np.linalg.svd(q - c, full_matrices=False)[2][-1]
    return c, n * (-np.sign(n @ c))


def work_axes(n):
    """Rows: x away from the operator (image up), y image-left, z table normal (camera axes in)."""
    y = np.array([-1., 0, 0])
    y -= (y @ n) * n
    y /= np.linalg.norm(y)
    return np.stack([np.cross(y, n), y, n])


def find_cubes(points, c, B, count=3):
    """Table cubes in a hand-free aligned point image -> [(center xy, height)], left to right."""
    h = (points - c) @ B[2]
    mask = np.isfinite(h) & (h > .015) & (h < .10)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    out = []
    for j in range(1, n):
        if st[j, 4] < 300:
            continue
        m = lab == j
        level = np.nanpercentile(h[m], 90)
        top = m & (np.abs(h - level) < .006)
        W = (points[top] - c) @ B.T
        lo, hi = np.percentile(W[:, :2], [2, 98], axis=0)
        height = float(np.median(h[top]))
        if .025 < height < .07 and np.all((hi - lo > .02) & (hi - lo < .07)):
            out.append(((lo + hi) / 2, height))
    if len(out) != count:
        raise ValueError(f"expected {count} cubes in the hand-free scene, found {len(out)}")
    return sorted(out, key=lambda k: -k[0][1])


def hand_mask(uvs, shape, pad=26):
    """Hands (convex hull) plus the forearm continuing from the knuckles through the wrist."""
    m = np.zeros(shape, np.uint8)
    for uv in uvs:
        if np.isfinite(uv).all():
            cv2.fillConvexPoly(m, cv2.convexHull(np.int32(uv)), 1)
            wrist, d = uv[0], uv[0] - uv[9]
            cv2.line(m, tuple(np.int32(wrist)), tuple(np.int32(wrist + 2.5 * d)), 1, 90)
    return cv2.dilate(m, np.ones((2 * pad + 1,) * 2, np.uint8)).astype(bool)


def auto_events(z, pairs):
    """Grip events from the recorded fist gripper. pairs: {side: (cube, below)}; needs one close/open per side."""
    out = []
    for side, (cube, below) in pairs.items():
        g = z[f"gripper_{side}"]
        ok = np.flatnonzero(np.isfinite(g))
        closed = g[ok] < .5
        up = ok[1:][closed[1:] & ~closed[:-1]]
        down = ok[1:][~closed[1:] & closed[:-1]]
        if len(up) != 1 or len(down) != 1 or down[0] < up[0]:
            raise ValueError(f"{side}: expected one close and one open, got {up.tolist()} / {down.tolist()}")
        out.append({"side": side, "close": int(up[0]), "open": int(down[0]), "cube": cube, "below": below})
    return sorted(out, key=lambda e: e["open"])


class Session:
    def __init__(self, run):
        self.run = Path(run)
        self.z = np.load(self.run / "poses.npz", allow_pickle=True)
        self.intr = Intrinsics.load(self.run / "intrinsics_color.json")
        self.info = json.loads((self.run / "depth_info.json").read_text())
        self.frames = [json.loads(x) for x in (self.run / "frames.jsonl").read_text().splitlines()]
        self.t = self.z["t"]
        seen = [np.isfinite(self.z[f"uv_{s}"]).all((1, 2)) for s in SIDES]
        self.first_hand = int(np.argmax(seen[0] | seen[1]))

    def depth(self, i):
        name = self.frames[i].get("depth")
        if not name:
            return None
        raw = cv2.imread(str(self.run / name), -1)
        return align_depth_to_color(raw, self.info, self.intr.K, (self.intr.width, self.intr.height))

    def register(self, before=None):
        """Table/cube frame from frames before the first hand, or before frame `before` with hands masked."""
        last = self.first_hand - 20
        if last < 20:
            if before is None:
                raise ValueError("need a hand-free start of the recording, or a frame limit")
            last = before
        self.scene_frames = np.unique(np.linspace(min(60, last // 2), last, 25).astype(int))
        stack = []
        for i in self.scene_frames:
            a = self.depth(i)
            if a is None:
                continue
            a = a.astype(float)
            a[(a <= 0) | hand_mask([self.z[f"uv_{s}"][i] for s in SIDES], a.shape)] = np.nan
            stack.append(a)
        d = np.stack(stack)
        d = np.nanmedian(d, 0)
        v, u = np.mgrid[0:d.shape[0], 0:d.shape[1]]
        K = self.intr.K
        P = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1)
        h, w = d.shape
        q = P[int(.4 * h):int(.97 * h), int(.12 * w):int(.83 * w)].reshape(-1, 3)
        q = q[np.isfinite(q).all(1)]
        q = q[np.random.default_rng(0).choice(len(q), min(5000, len(q)), replace=False)]
        self.c, n = fit_table(q)
        self.B = work_axes(n)
        cubes = find_cubes(P, self.c, self.B)
        self.heights = [k[1] for k in cubes]
        self.origin = np.r_[cubes[1][0], 0.]
        self.cubes = np.array([np.r_[k[0], k[1] / 2] for k in cubes]) - self.origin
        return self

    def to_work(self, p):
        return (np.asarray(p) - self.c) @ self.B.T - self.origin

    def hand(self, side, source):
        z = self.z
        if source == "palm":
            p = z[f"T_camera_ee_steady_{side}"][:, :3, 3]
        elif source == "pinch":
            X = z[f"kp3d_camera_{side}"]
            p = (X[:, 4] + X[:, [8, 12]].mean(1)) / 2
        else:
            p = np.full((len(self.t), 3), np.nan)
            palm = np.array(json.loads((self.run / f"hand_model_{side}.json").read_text())["palm"])
            for i in np.flatnonzero(np.isfinite(z[f"uv_{side}"]).all((1, 2))):
                a = self.depth(i)
                f = None if a is None else palm_pose_from_depth(landmark_patches(a, z[f"uv_{side}"][i]), z[f"uv_{side}"][i], self.intr.K, palm)
                if f is not None:
                    p[i] = f[0][:3, :3] @ palm.mean(0) + f[0][:3, 3]
        return self.to_work(p)


def smooth(p):
    """Fill gaps linearly, then median 5 + Savitzky-Golay 9 (zero lag). -> positions, filled frames."""
    ok = np.isfinite(p[:, 0])
    idx = np.arange(len(p))
    inside = ~ok & (idx > idx[ok][0]) & (idx < idx[ok][-1])
    q = np.column_stack([np.interp(idx, idx[ok], p[ok, j]) for j in range(3)])
    q = np.column_stack([median_filter(q[:, j], 5, mode="nearest") for j in range(3)])
    return savgol_filter(q, 9, 2, axis=0), inside


def parse_event(text):
    side, close, open_, cube, below = text.split(":")
    if side not in SIDES:
        raise ValueError(f"unknown side {side}")
    return {"side": side, "close": int(close), "open": int(open_), "cube": int(cube), "below": int(below)}


def goals(events, cubes, heights):
    """Work-frame cube centers when closing (start position) and when opening (on `below`)."""
    top = list(heights)                                    # height of each cube's top face
    xy = [c[:2].copy() for c in cubes]
    for e in sorted(events, key=lambda e: e["open"]):
        e["grasp"] = np.r_[xy[e["cube"]], top[e["cube"]] - heights[e["cube"]] / 2]
        xy[e["cube"]] = xy[e["below"]].copy()
        top[e["cube"]] = top[e["below"]] + heights[e["cube"]]
        e["place"] = np.r_[xy[e["cube"]], top[e["cube"]] - heights[e["cube"]] / 2]
    return events


# cube0 right (image right), cube1 middle, cube2 left <-> cubes left to right 2, 1, 0
BODIES = ("cube2", "cube1", "cube0")


def real_cubes(model, scene, session, origin):
    import mujoco
    for body, c, height in zip(BODIES, session.cubes, session.heights):
        b, half = model.body(body).id, height / 2
        g, mass = model.body_geomadr[b], .08 * (height / .05) ** 3
        model.geom_size[g], model.geom_rbound[g] = half, half * 3 ** .5
        model.geom_aabb[g, 3:] = half
        model.body_mass[b], model.body_inertia[b] = mass, mass * height ** 2 / 6
        adr = model.jnt_qposadr[model.body_jntadr[b]]
        model.qpos0[adr:adr + 3] = origin + c
    mujoco.mj_setConst(model, scene.data)
    scene.reset()


def render_video(session, model, frames, qpos, path, label):
    """RGB (with the recorded landmarks) | MuJoCo front view."""
    import mujoco
    intr = session.intr
    model.vis.global_.offwidth, model.vis.global_.offheight = intr.width, intr.height
    data, cam = mujoco.MjData(model), mujoco.MjvCamera()
    cam.type, cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = 0, [.36, 0, .82], .95, 0, -32
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), 30, (intr.width * 2, intr.height))
    if not w.isOpened():
        raise OSError("could not open the MP4 writer")
    with mujoco.Renderer(model, intr.height, intr.width) as r:
        for i, q in zip(frames, qpos):
            if i < 0:
                continue
            im = cv2.imread(str(session.run / "rgb" / f"{i:06d}.png"))
            for s, color in (("right", (0, 0, 255)), ("left", (255, 80, 0))):
                uv = session.z[f"uv_{s}"][i]
                if np.isfinite(uv).all():
                    for p in uv:
                        cv2.circle(im, tuple(np.int32(p)), 3, color, -1)
            cv2.putText(im, f"{label}  frame {i}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2)
            data.qpos[:] = q
            mujoco.mj_forward(model, data)
            r.update_scene(data, cam)
            w.write(np.hstack([im, r.render()[:, :, ::-1]]))
    w.release()


def run(session, events, source="palm", anchor="grasp", origin=(.38, 0., .75), config="configs/bimanual_d415_piper.yaml"):
    cfg = load_config(config, [])
    origin = np.asarray(origin, float)
    scene = SimScene(cfg, list(SIDES), True, show_viewer=False)
    model, data = scene.model, scene.data
    real_cubes(model, scene, session, origin)
    goals(events, session.cubes, session.heights)
    report, path = {"source": source, "anchor": anchor, "events": [], "hands": {}}, {}
    for s in SIDES:
        if not np.isfinite(session.hand(s, "palm")).any():
            continue
        raw = session.hand(s, source)
        p, filled = smooth(raw)
        mine = [e for e in events if e["side"] == s]
        offset = p[mine[0]["close"]] - mine[0]["grasp"] if anchor == "grasp" and mine else np.zeros(3)
        path[s] = p - offset
        report["hands"][s] = {"offset_mm": (offset * 1e3).round(1).tolist(), "filled_frames": int(filled.sum())}
        for e in mine:
            report["events"].append({"side": s, "close": e["close"], "open": e["open"], "cube": e["cube"], "below": e["below"],
                                     "hand_minus_cube_close_mm": ((path[s][e["close"]] - e["grasp"]) * 1e3).round(1).tolist(),
                                     "hand_minus_cube_open_mm": ((path[s][e["open"]] - e["place"]) * 1e3).round(1).tolist()})
    home = {s: scene.arms[s].kin.fk(scene.arms[s].q) for s in path}
    start = session.first_hand
    stop = max(np.flatnonzero(np.isfinite(session.hand(s, "palm")[:, 0]))[-1] for s in path)
    ik, floor, frames, qpos, tcp = {s: [] for s in path}, {s: 0 for s in path}, [], [], {s: [] for s in path}
    peak = np.full(3, -np.inf)
    for i in list(range(-60, 0)) + list(range(start, stop + 1)):   # 2 s move from home to the first hand pose
        for s in path:
            arm, w = scene.arms[s], 1 if i >= 0 else (i + 61) / 60
            p, low = origin + path[s][max(i, start)], _tcp_floor(home[s][1], cfg.teleop.table_floor)
            if p[2] < low:
                floor[s] += i >= 0
                p = np.r_[p[:2], low]
            p = home[s][0] * (1 - w) + p * w
            arm.g = float(not any(e["side"] == s and e["close"] <= i < e["open"] for e in events))
            arm.ik = arm.solver.solve(arm.q, p, home[s][1])
            arm.q = arm.ik.q
            ik[s].append(arm.ik.pos_err)
        scene.step(1 / 30)
        frames.append(max(i, -1))
        qpos.append(data.qpos.copy())
        for s in path:
            tcp[s].append(np.r_[data.site(f"{s}_tcp").xpos, data.site(f"{s}_tcp").xmat, scene.arms[s].g])
        peak = np.maximum(peak, [data.body(b).xpos[2] for b in BODIES])
    final = np.array([data.body(b).xpos for b in BODIES]) - origin
    for e in report["events"]:
        gap = final[e["cube"]] - final[e["below"]]
        need = (session.heights[e["cube"]] + session.heights[e["below"]]) / 2
        e["stacked_at_end"] = bool(abs(gap[2] - need) < .006 and np.linalg.norm(gap[:2]) < .025)
    report.update(cube_heights_mm=(np.array(session.heights) * 1e3).round(1).tolist(),
                  cube_start_mm=(session.cubes * 1e3).round(1).tolist(), cube_final_mm=(final * 1e3).round(1).tolist(),
                  max_lift_mm=((peak - origin[2] - session.cubes[:, 2]) * 1e3).round(1).tolist(),
                  floor_frames=floor, ik_mm={s: [round(float(np.percentile(v, 95)) * 1e3, 1), round(max(v) * 1e3, 1)] for s, v in ik.items()})
    return report, model, np.array(frames), np.array(qpos), {s: np.array(v) for s, v in tcp.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session")
    p.add_argument("--event", action="append", help="side:close:open:cube:below")
    p.add_argument("--auto", action="append", help="side:cube:below, grip frames from the recorded fist gripper")
    p.add_argument("--source", choices=("palm", "pinch", "depth"), default="palm")
    p.add_argument("--anchor", choices=("grasp", "none"), default="grasp")
    p.add_argument("--out", required=True, help="new output folder")
    p.add_argument("--no-video", action="store_true")
    a = p.parse_args(argv)
    if bool(a.event) == bool(a.auto):
        p.error("give either --event or --auto")
    out = Path(a.out)
    s = Session(a.session)
    if a.auto:
        events = auto_events(s.z, {x.split(":")[0]: tuple(map(int, x.split(":")[1:])) for x in a.auto})
    else:
        events = [parse_event(e) for e in a.event]
    s.register(min(e["close"] for e in events) - 20)
    out.mkdir(parents=True)                                # never overwrite
    report, model, frames, qpos, tcp = run(s, events, a.source, a.anchor)
    report["grip_source"] = "recorded fist gripper" if a.auto else "hand-labeled frames"
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(out / "trajectory.npz", frame=frames, qpos=qpos, **{f"tcp_{k}": v for k, v in tcp.items()},
                        tcp_columns="x y z, R(9), gripper (1 open), sim world, after physics")
    if not a.no_video:
        render_video(s, model, frames, qpos, out / "replay.mp4", f"{a.source}/{a.anchor}")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
