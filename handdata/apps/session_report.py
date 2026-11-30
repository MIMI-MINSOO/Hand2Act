"""Automatic report for a recorded session (single- or two-hand).

    python -m handdata.apps.session_report <session>

Writes <session>/report/: motion.mp4 (RGB | recorded MuJoCo motion), report.html
(z tables and charts), z_frames.csv and z_summary.json. Started in the background
after every live --record run. Depth is an evaluation reference (skin surface at the
same MediaPipe pixels); it is never used for control.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from ..config import _wrap
from ..core.camera import Intrinsics
from ..core.depth_reference import align_depth_to_color, landmark_patches, palm_pose_from_depth
from ..core.landmarks import PALM

ROOT = Path(__file__).resolve().parents[2]


def start_report(run, owner=None):
    """Detached, low priority, as the invoking user: never delays the next recording."""
    python = Path(sys.prefix) / "bin" / "python"
    command = [str(python if python.exists() else sys.executable), "-m", "handdata.apps.session_report", str(run)]
    kwargs = {}
    env = {**os.environ, "MPLBACKEND": "Agg"}
    if os.name == "posix":
        command = ["nice", "-n", "15", *command]
        kwargs["start_new_session"] = True
        if owner is not None:
            import pwd
            kwargs.update(user=owner[0], group=owner[1], extra_groups=[])
            env["HOME"] = pwd.getpwuid(owner[0]).pw_dir
    try:
        log_path = run / "report.log"
        with log_path.open("w") as log:
            if owner is not None:
                os.chown(log_path, *owner)
            subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, **kwargs)
        print(f"report is being made in the background: {run / 'report' / 'report.html'}", flush=True)
    except OSError as exc:                               # the recording itself is already saved
        print(f"report not started ({exc}); run: python -m handdata.apps.session_report {run}", flush=True)


def sides_of(session):
    return ("right", "left") if session.get("app") == "bimanual" else (session["config"]["hand"]["side"],)


def _col(data, name, side, session):
    return data[f"{name}_{side}"] if session.get("app") == "bimanual" else data[name]


def palm_positions(run, session, data, frames):
    """{side: (rgb Nx3, depth Nx3)} palm centers in the camera frame [m], NaN if unavailable."""
    intr = Intrinsics.load(run / "intrinsics_color.json")
    info_path = run / "depth_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else None
    bimanual, n, out = session.get("app") == "bimanual", len(data["t"]), {}
    for side in sides_of(session):
        kp = _col(data, "kp3d_camera", side, session)
        ok = data[f"valid_{side}"] if bimanual else data["pinch_valid"]
        rgb = np.where(ok[:, None], kp[:, PALM].mean(1), np.nan)
        out[side] = (rgb, np.full((n, 3), np.nan))
    if info is None:
        return out
    models = {s: np.asarray(json.loads((run / (f"hand_model_{s}.json" if bimanual else "hand_model.json"))
                                       .read_text())["palm"]) for s in out}
    for i, f in enumerate(frames[:n]):
        raw = None
        for side, (_, depth) in out.items():
            uv = _col(data, "uv", side, session)[i]
            if not f.get("depth") or not np.isfinite(uv).all():
                continue
            if raw is None:
                raw = cv2.imread(str(run / f["depth"]), cv2.IMREAD_UNCHANGED)
                if raw is None or raw.dtype != np.uint16:
                    raise OSError(f"could not decode {f['depth']}")
            aligned = align_depth_to_color(raw, info, intr.K, (intr.width, intr.height), uv=uv[PALM])
            fit = palm_pose_from_depth(landmark_patches(aligned, uv), uv, intr.K, models[side])
            if fit is not None:
                depth[i] = fit[0][:3, :3] @ models[side].mean(0) + fit[0][:3, 3]
    return out


def z_series(positions, T_world_camera):
    """Camera z (distance along the optical axis) and world z (height above the table frame), mm."""
    T = np.asarray(T_world_camera, float)
    out = {}
    for side, (rgb, depth) in positions.items():
        height = lambda p: (p @ T[:3, :3].T + T[:3, 3])[:, 2] * 1e3
        out[side] = {"camera_rgb": rgb[:, 2] * 1e3, "camera_depth": depth[:, 2] * 1e3,
                     "world_rgb": height(rgb), "world_depth": height(depth)}
    return out


def table_check(run, session, data, frames, samples=5):
    """Camera-to-table distance from depth vs the board-based table frame (frames without hands)."""
    path = run / "depth_info.json"
    if not path.exists():
        return None
    intr, info = Intrinsics.load(run / "intrinsics_color.json"), json.loads(path.read_text())
    T = np.asarray(session["T_control_camera"], float)
    empty = [i for i, f in enumerate(frames[:len(data["t"])]) if i > 30 and f.get("depth") and
             not any(np.isfinite(_col(data, "uv", s, session)[i]).all() for s in sides_of(session))]
    found = []
    for i in empty[::max(1, len(empty) // samples)][:samples]:
        raw = cv2.imread(str(run / frames[i]["depth"]), cv2.IMREAD_UNCHANGED)
        depth = align_depth_to_color(raw, info, intr.K, (intr.width, intr.height))
        v, u = np.mgrid[intr.height // 5:intr.height * 9 // 10:8, intr.width // 5:intr.width * 2 // 3:8]
        d = depth[v, u].ravel()
        P = np.column_stack([(u.ravel() - intr.K[0, 2]) / intr.K[0, 0] * d, (v.ravel() - intr.K[1, 2]) / intr.K[1, 1] * d, d])[d > .1]
        if len(P) < 200:
            continue
        for _ in range(4):
            c = P.mean(0)
            n = np.linalg.svd(P - c, full_matrices=False)[2][-1]
            r = np.abs((P - c) @ n)
            P = P[r < max(2.5 * np.median(r), .003)]
        angle = np.degrees(np.arccos(np.clip(abs(n @ T[2, :3]), 0, 1)))
        if angle < 5:                                    # a hand, box or keyboard in view is not the table
            found.append((abs(n @ c) * 1e3, angle))
    if not found:
        return None
    distance, angle = np.median(found, axis=0)
    board = float(T[2, 3] * 1e3)
    return {"frames": len(found), "depth_distance_mm": float(distance), "board_distance_mm": board,
            "difference_mm": board - float(distance), "ratio_board_over_depth": board / float(distance), "normal_angle_deg": float(angle)}


def summarize(z):
    out = {}
    for frame in ("camera", "world"):
        a, b = z[f"{frame}_rgb"], z[f"{frame}_depth"]
        k = np.isfinite(a) & np.isfinite(b)
        d = (a - b)[k]
        row = {"rgb_frames": int(np.isfinite(a).sum()), "depth_frames": int(np.isfinite(b).sum()), "paired_frames": int(k.sum())}
        if k.any():
            row.update(rgb_mean=a[k].mean(), depth_mean=b[k].mean(), diff_mean=d.mean(), diff_std=d.std(),
                       diff_abs_median=np.median(np.abs(d)), diff_rmse=np.sqrt((d ** 2).mean()),
                       diff_abs_p95=np.percentile(np.abs(d), 95), diff_abs_max=np.abs(d).max())
        out[frame] = {key: (float(v) if isinstance(v, np.floating) else v) for key, v in row.items()}
    return out


def per_second(t, z):
    rows = []
    for s in range(int(t[-1]) + 1 if len(t) else 0):
        k = (t >= s) & (t < s + 1)
        row = [s]
        for frame in ("camera", "world"):
            a, b = z[f"{frame}_rgb"][k], z[f"{frame}_depth"][k]
            p = np.isfinite(a) & np.isfinite(b)
            row += [a[p].mean(), b[p].mean(), (a - b)[p].mean()] if p.any() else [None] * 3
        if row[1] is not None:
            rows.append(row + [int(p.sum())])
    return rows


CSS = """body{font:14px/1.5 -apple-system,"Apple SD Gothic Neo",sans-serif;margin:24px auto;max-width:1080px;padding:0 16px;
color:#191919;background:#fff}h1{font-size:22px}h2{font-size:18px;margin-top:32px}h3{font-size:15px;margin:20px 0 4px}
table{border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{padding:4px 12px;text-align:right;border-bottom:1px solid #e6e6e6}
th{font-weight:600;color:#666}td:first-child,th:first-child{text-align:left}.scroll{max-height:420px;overflow:auto;display:inline-block}
.scroll th{position:sticky;top:0;background:#fff}.note{color:#666}.key{display:inline-block;width:18px;height:2px;vertical-align:middle;margin:0 6px 0 14px}
svg{display:block;width:100%;height:auto}.tip{position:fixed;pointer-events:none;background:#fff;border:1px solid #ccc;border-radius:4px;
padding:6px 10px;font-size:12px;display:none}video{width:100%}"""

JS = """const tip=document.querySelector('.tip');
function chart(el,t,series,unit){const W=1040,H=230,L=56,R=10,T=10,B=26,NS='http://www.w3.org/2000/svg';
const all=series.flatMap(s=>s.v).filter(v=>v!==null);if(!all.length){el.textContent='값 없음';return}
let lo=Math.min(...all),hi=Math.max(...all);const pad=(hi-lo||1)*.06;lo-=pad;hi+=pad;
const x=v=>L+(v-t[0])/((t[t.length-1]-t[0])||1)*(W-L-R),y=v=>T+(hi-v)/(hi-lo)*(H-T-B);
const svg=document.createElementNS(NS,'svg');svg.setAttribute('viewBox',`0 0 ${W} ${H}`);el.append(svg);
const add=(n,a,txt)=>{const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);if(txt!==undefined)e.textContent=txt;svg.append(e);return e};
const step=r=>{const p=10**Math.floor(Math.log10(r/5));return [1,2,5,10].map(m=>m*p).find(s=>r/s<=6)};
const sy=step(hi-lo);for(let v=Math.ceil(lo/sy)*sy;v<=hi;v+=sy){add('line',{x1:L,x2:W-R,y1:y(v),y2:y(v),stroke:Math.abs(v)<1e-9?'#9c9c9c':'#ececec'});
add('text',{x:L-8,y:y(v)+4,'text-anchor':'end','font-size':11,fill:'#666'},Math.round(v*100)/100)}
const sx=step((t[t.length-1]-t[0])||1);for(let v=Math.ceil(t[0]/sx)*sx;v<=t[t.length-1];v+=sx)add('text',{x:x(v),y:H-8,'text-anchor':'middle','font-size':11,fill:'#666'},Math.round(v*100)/100+' s');
for(const s of series){let d='',pen=false;s.v.forEach((v,i)=>{if(v===null){pen=false;return}d+=(pen?'L':'M')+x(t[i]).toFixed(1)+' '+y(v).toFixed(1);pen=true});
add('path',{d,fill:'none',stroke:s.c,'stroke-width':2,'stroke-linejoin':'round'})}
const cross=add('line',{y1:T,y2:H-B,stroke:'#9c9c9c',visibility:'hidden'});
svg.addEventListener('mousemove',e=>{const r=svg.getBoundingClientRect(),q=t[0]+((e.clientX-r.left)/r.width*W-L)/(W-L-R)*(t[t.length-1]-t[0]);
let i=0,best=1e9;t.forEach((v,k)=>{const d=Math.abs(v-q);if(d<best){best=d;i=k}});cross.setAttribute('x1',x(t[i]));cross.setAttribute('x2',x(t[i]));cross.setAttribute('visibility','visible');
tip.style.display='block';tip.style.left=Math.min(e.clientX+14,innerWidth-190)+'px';tip.style.top=e.clientY+14+'px';
tip.innerText=t[i].toFixed(2)+' s\\n'+series.map(s=>s.n+': '+(s.v[i]===null?'없음':s.v[i].toFixed(1)+' '+unit)).join('\\n')});
svg.addEventListener('mouseleave',()=>{tip.style.display='none';cross.setAttribute('visibility','hidden')})}
for(const c of DATA)chart(document.getElementById(c.id),c.t,c.series,'mm');"""

NAMES = {"camera": "카메라 좌표 z (광축 방향 거리)", "world": "월드 좌표 z (테이블 기준 높이)"}
SIDE = {"right": "오른손", "left": "왼손"}


def write_html(path, name, t, zs, summaries, has_depth, video, table=None):
    esc, num = html.escape, lambda v: "–" if v is None else f"{v:.1f}"
    body, charts, stride = [], [], max(1, len(t) // 1500)
    if table:
        body.append("<h2>기준 점검: 카메라–책상 거리</h2><table><tr><th>depth</th><th>보드(월드 좌표)</th><th>차이</th><th>비율</th><th>면 각도 차</th></tr>"
                    f"<tr><td>{table['depth_distance_mm']:.1f}</td><td>{table['board_distance_mm']:.1f}</td><td>{table['difference_mm']:.1f}</td>"
                    f"<td>{table['ratio_board_over_depth']:.3f}</td><td>{table['normal_angle_deg']:.2f}°</td></tr></table>"
                    "<p class=note>단위 mm. 두 거리가 다르면 그만큼 아래 z 차이에 손 추정과 무관한 기준 오차가 섞여 있습니다.</p>")
    for side, z in zs.items():
        body.append(f"<h2>{SIDE[side]}</h2><table><tr><th>좌표계</th><th>비교 프레임</th><th>RGB 평균</th><th>depth 평균</th>"
                    "<th>차이 평균</th><th>차이 표준편차</th><th>|차이| 중앙값</th><th>RMSE</th><th>|차이| p95</th><th>|차이| 최대</th></tr>")
        for frame in ("camera", "world"):
            r = summaries[side][frame]
            body.append(f"<tr><td>{NAMES[frame]}</td><td>{r['paired_frames']}</td>" + "".join(
                f"<td>{num(r.get(k))}</td>" for k in ("rgb_mean", "depth_mean", "diff_mean", "diff_std", "diff_abs_median",
                                                     "diff_rmse", "diff_abs_p95", "diff_abs_max")) + "</tr>")
        r = summaries[side]["camera"]
        body.append(f"</table><p class=note>단위 mm, 차이 = RGB − depth. RGB 유효 {r['rgb_frames']}, depth 유효 {r['depth_frames']} 프레임.</p>")
        for frame in ("camera", "world"):
            a, b = z[f"{frame}_rgb"], z[f"{frame}_depth"]
            values = lambda v: [None if not np.isfinite(x) else round(float(x), 1) for x in v[::stride]]
            ident = f"{side}_{frame}"
            body.append(f"<h3>{NAMES[frame]}, mm <span class=key style='background:#257de0'></span>RGB"
                        f"<span class=key style='background:#f47230'></span>depth</h3><div id='{ident}'></div>"
                        f"<h3>차이 (RGB − depth), mm</h3><div id='{ident}_d'></div>")
            tt = [round(float(x), 3) for x in t[::stride]]
            charts.append({"id": ident, "t": tt, "series": [{"n": "RGB", "c": "#257de0", "v": values(a)},
                                                           {"n": "depth", "c": "#f47230", "v": values(b)}]})
            charts.append({"id": ident + "_d", "t": tt, "series": [{"n": "차이", "c": "#6a4ce2", "v": values(a - b)}]})
        body.append("<h3>초별 평균 (두 값이 모두 있는 프레임만, mm)</h3><div class=scroll><table><tr><th>초</th><th>카메라 RGB</th><th>카메라 depth</th>"
                    "<th>차이</th><th>월드 RGB</th><th>월드 depth</th><th>차이</th><th>프레임</th></tr>" +
                    "".join("<tr>" + f"<td>{x[0]}</td>" + "".join(f"<td>{num(v)}</td>" for v in x[1:7]) + f"<td>{x[7]}</td></tr>"
                            for x in per_second(t, z)) + "</table></div>")
    note = ("depth는 피부 표면을 재고 손 픽셀은 RGB와 같은 MediaPipe 결과를 씁니다. 절대 정답이 아닌 비교 기준이며 제어에는 쓰지 않았습니다. "
            "월드 좌표는 고정 테이블 좌표(control frame)라 카메라를 옮겼다면 맞지 않습니다.")
    if not has_depth:
        note = "depth가 저장되지 않은 녹화입니다(--record-depth 없음). RGB 값만 있습니다. " + note
    movie = "<video src='motion.mp4' controls muted preload='auto'></video>" if video else ""
    path.write_text(f"<!doctype html><html lang=ko><meta charset=utf-8><meta name=viewport content='width=device-width'>"
                    f"<title>{esc(name)} z 비교</title><style>{CSS}</style><h1>{esc(name)}: RGB와 depth의 z 비교</h1>"
                    f"<p class=note>{note}</p>{movie}{''.join(body)}<div class=tip></div>"
                    f"<script>const DATA={json.dumps(charts)};{JS}</script></html>", encoding="utf-8")


def render(run, session, data, frames, zs, path):
    import mujoco
    from .teleop import SimScene
    cfg = _wrap(session["config"])
    cfg["_root"] = str(ROOT)
    kw = {}
    intr = Intrinsics.load(run / "intrinsics_color.json")
    if session.get("simulation_view"):
        kw["camera_view"] = (np.array(session["T_control_camera"]), intr, cfg.teleop.camera_view)
    scene = SimScene(cfg, list(sides_of(session)), False, show_viewer=False, **kw)
    camera = scene.view_info["camera"] if scene.view_info else -1
    W, H = intr.width, intr.height
    fps = float(np.clip(1 / np.median(np.diff(data["t"])), 1, 60)) if len(data["t"]) > 1 else 30.
    partial = path.with_name("motion.partial.mp4")
    for codec in ("avc1", "mp4v"):                       # H.264 plays in browsers; MPEG-4 is the fallback
        writer = cv2.VideoWriter(str(partial), cv2.VideoWriter_fourcc(*codec), fps, (W * 2, H))
        if writer.isOpened():
            break
    else:
        raise OSError("could not open the MP4 writer")
    d = mujoco.MjData(scene.model)
    scene.model.vis.global_.offwidth, scene.model.vis.global_.offheight = max(W, 640), max(H, 480)

    def label(im, lines):
        for k, x in enumerate(lines):
            cv2.rectangle(im, (4, 4 + 22 * k), (12 + 9 * len(x), 26 + 22 * k), (0, 0, 0), -1)
            cv2.putText(im, x, (8, 21 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
        return im

    with mujoco.Renderer(scene.model, H, W) as renderer:
        for i, f in enumerate(frames[:len(data["t"])]):
            rgb = cv2.imread(str(run / f["image"])) if f.get("image") else None
            rgb = np.zeros((H, W, 3), np.uint8) if rgb is None else rgb
            d.qpos[:] = data["sim_qpos"][i]
            mujoco.mj_forward(scene.model, d)
            renderer.update_scene(d, camera=camera)
            sim = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            lines = [f"t={data['t'][i]:.2f}s"]
            for side, z in zs.items():
                uv = _col(data, "uv", side, session)[i]
                if np.isfinite(uv).all():
                    for q in np.rint(uv).astype(int):
                        cv2.circle(rgb, tuple(q.tolist()), 3, (224, 125, 37), -1)
                show = lambda v: f"{v:.0f}" if np.isfinite(v) else "-"
                lines.append(f"{side}: cam z RGB {show(z['camera_rgb'][i])} depth {show(z['camera_depth'][i])} | "
                             f"world z RGB {show(z['world_rgb'][i])} depth {show(z['world_depth'][i])} mm")
            writer.write(np.hstack([label(rgb, lines), label(sim, ["MuJoCo (recorded)"])]))
    writer.release()
    os.replace(partial, path)


def build(run, video=True):
    run = Path(run).resolve()
    session = json.loads((run / "session.json").read_text(encoding="utf-8"))
    data = dict(np.load(run / "poses.npz"))
    frames = [json.loads(x) for x in (run / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    out = run / "report"
    out.mkdir(exist_ok=True)
    zs = z_series(palm_positions(run, session, data, frames), session["T_control_camera"])
    summaries = {side: summarize(z) for side, z in zs.items()}
    table = table_check(run, session, data, frames)
    (out / "z_summary.json").write_text(json.dumps({"unit": "mm", "difference": "rgb - depth", "point": "palm center",
                                                    "world": "T_control_camera table frame, z up", "table_check": table, "sides": summaries}, indent=2), encoding="utf-8")
    with (out / "z_frames.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        keys = ("camera_rgb", "camera_depth", "world_rgb", "world_depth")
        w.writerow(["frame", "t"] + [f"{s}_{k}_mm" for s in zs for k in keys] +
                   [f"{s}_{c}_diff_mm" for s in zs for c in ("camera", "world")])
        cell = lambda v: f"{v:.2f}" if np.isfinite(v) else ""
        for i, t in enumerate(data["t"]):
            w.writerow([i, f"{t:.4f}"] + [cell(zs[s][k][i]) for s in zs for k in keys] +
                       [cell(zs[s][f"{c}_rgb"][i] - zs[s][f"{c}_depth"][i]) for s in zs for c in ("camera", "world")])
    has_depth = (run / "depth_info.json").exists()
    write_html(out / "report.html", run.name, data["t"], zs, summaries, has_depth, False, table)   # usable while the video renders
    if video and "sim_qpos" in data:
        render(run, session, data, frames, zs, out / "motion.mp4")
        write_html(out / "report.html", run.name, data["t"], zs, summaries, has_depth, True, table)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", type=Path)
    p.add_argument("--no-video", action="store_true")
    a = p.parse_args(argv)
    print(build(a.session, not a.no_video), flush=True)


if __name__ == "__main__":
    main()
