"""動きの記録を短い文字列にして、別のマシンで動画にする。学習済みモデルや動画を外に出さずに済む。

記録 (モデルのあるマシン): python traj.py export <方策.pt> motion.txt
動画 (どこでも)          : python traj.py render motion.txt out.mp4
各行の末尾に検査用の 4 文字が付くので、写し間違いは行番号で分かる。
"""
import base64
import lzma
import sys
import zlib

import numpy as np

import play
from skills import SKILLS, ZERO, command

# (字幕, 動作, 引数, 秒)
TOUR = [("前進", "drive", {}, 3), ("後退", "drive", dict(speed=-.3), 2.5),
        ("左へ横走り", "strafe", {}, 2.5), ("右へ横走り", "strafe", dict(speed=-.3), 2.5),
        ("その場旋回", "spin", {}, 3), ("蛇行", "slalom", {}, 5),
        ("斜め歩行", "walk", dict(vx=.08, vy=.08), 3.5), ("前脚を上げる", "wave", {}, 3),
        ("お辞儀", "bow", {}, 2.4), ("首かしげ", "tilt", {}, 2), ("伏せる", "crouch", {}, 1.6),
        ("背伸び", "stretch", {}, 1.6), ("弾む", "bounce", {}, 3), ("踊る", "dance", {}, 5)]
REST = .8                       # 動作の間に止まる秒数
EVERY = 4                       # 50 Hz を 12.5 Hz に間引いて記録
UNIT = np.r_[[.002] * 3, [.01] * 3, [.02] * 12]      # 位置 2 mm、傾き 0.01 rad、関節 0.02 rad


def export(ckpt, path):
    net, servo = play.load_policy(ckpt)
    r = play.SimRobot(net, servo)
    rows, k = [], 0
    for _, name, kw, sec in TOUR:
        for i in range(int(round((sec + REST) / r.dt))):
            t = i * r.dt
            r.set_command(command(name, t, **kw) if t < sec else ZERO)
            r.tick()
            if k % EVERY == 0:
                s = r.state()
                rows.append(np.r_[r.d.qpos[:3], s["yaw"], s["pitch"], s["roll"], s["joints"]])
            k += 1
    x = np.array(rows)
    x[:, 3] = np.unwrap(x[:, 3])
    q = np.round(x / UNIT).astype(int)
    d = np.diff(q, axis=0, prepend=0)
    assert abs(d).max() < 128, abs(d).max()
    b = base64.b64encode(lzma.compress(d.astype(np.int8).T.tobytes(), lzma.FORMAT_ALONE)).decode()
    lines = [b[i:i + 80] for i in range(0, len(b), 80)]
    with open(path, "w") as f:
        for i, s in enumerate(lines):
            f.write(f"{i:03d} {s} {zlib.crc32(s.encode()) & 0xffff:04x}\n")
    knee(path)
    print(len(rows), "コマ", len(b), "文字", len(lines), "行 crc", f"{zlib.crc32(b.encode()):08x}")


def knee(path):
    """動作ごとの関節の振れ幅 (最大 - 最小、4 脚の平均、度)。"""
    g = np.degrees(load(path)[:, 6:]).reshape(-1, 4, 3)
    i = 0
    for label, _, _, sec in TOUR:
        a, b = int(round((i + 25) / EVERY)), int(round((i + sec * 50) / EVERY))
        r = np.ptp(g[a:b], 0).mean(0)
        m = g[a:b].mean(0)
        print(f"{label}: 振れ幅 旋回 {r[0]:.0f} 上下 {r[1]:.0f} 膝 {r[2]:.0f} 度、平均 (旋回/上下/膝) "
              + " ".join(f"{n} {x[0]:+.0f}/{x[1]:+.0f}/{x[2]:+.0f}" for n, x in zip(("右前", "左前", "右後", "左後"), m)))
        i += (sec + REST) * 50


def load(path):
    out = []
    for n, line in enumerate(l.split() for l in open(path) if l.strip()):
        i, s, c = line
        if int(i) != n or f"{zlib.crc32(s.encode()) & 0xffff:04x}" != c:
            raise SystemExit(f"{n} 行目が壊れています")
        out.append(s)
    b = lzma.decompress(base64.b64decode("".join(out)))
    d = np.frombuffer(b, np.int8).reshape(len(UNIT), -1).T.astype(int)
    return np.cumsum(d, axis=0) * UNIT


def render(path, out, notes=None, size=(960, 540), fps=25, only=None, title=None):
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    import model as M
    x = load(path)
    m = M.build(visual=True)
    d = mujoco.MjData(m)
    qi = [m.joint(f"{l}_{j}").qposadr[0] for l in M.LEGS for j in M.JOINTS]
    ts = np.arange(len(x)) * .02 * EVERY
    T = np.arange(0, ts[-1], 1 / fps)
    # 3 次補間でなめらかにつなぐ
    i = np.clip((T / (.02 * EVERY)).astype(int), 0, len(x) - 2)
    u = (T / (.02 * EVERY) - i)[:, None]
    p0, p1, p2, p3 = x[np.maximum(i - 1, 0)], x[i], x[i + 1], x[np.minimum(i + 2, len(x) - 1)]
    X = .5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * u ** 3)
    ren = mujoco.Renderer(m, size[1], size[0])
    cam, opt = mujoco.MjvCamera(), mujoco.MjvOption()
    cam.distance, cam.elevation, cam.azimuth = .95, -18, 140
    opt.geomgroup[:] = [1, 0, 1, 0, 0, 0]
    font = None
    for f in ("C:/Windows/Fonts/meiryo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"):
        try:
            font = ImageFont.truetype(f, 30)
            break
        except OSError:
            pass
    ends = np.cumsum([s + REST for *_, s in TOUR])
    w = imageio.get_writer(out, fps=fps, codec="libx264", pixelformat="yuv420p", quality=5, macro_block_size=4,
                           output_params=["-movflags", "+faststart"])
    look = np.array([*X[0, :2], .1])
    shown = -1
    for t, r in zip(T, X):
        k = min(int(np.searchsorted(ends, t, "right")), len(TOUR) - 1)
        if k != shown:                  # 動作ごとに、始めの向きを基準に同じ角度から写す
            shown, cam.azimuth = k, 140 + np.degrees(r[3])
        if only and TOUR[k][0] not in only:
            continue
        d.qpos[:3] = r[:3]
        y, p, ro = r[3:6] / 2
        cy, sy, cp, sp, cr, sr = np.cos(y), np.sin(y), np.cos(p), np.sin(p), np.cos(ro), np.sin(ro)
        d.qpos[3:7] = [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                       cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]
        d.qpos[qi] = r[6:]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        look += .15 * (np.array([*r[:2], .1]) - look)
        cam.lookat = look
        ren.update_scene(d, cam, opt)
        im = Image.fromarray(ren.render())
        note = (notes or {}).get(TOUR[k][0], "")
        dr = ImageDraw.Draw(im)
        dr.text((24, 18), TOUR[k][0], fill=(20, 30, 50), font=font)
        if title:
            dr.text((size[0] - 24 - dr.textlength(title, font=font), 18), title, fill=(20, 30, 50), font=font)
        if note:
            dr.text((24, 58), note, fill=(170, 40, 30) if "ない" in note or "小さ" in note else (25, 105, 60), font=font)
        w.append_data(np.asarray(im))
    w.close()


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export(*sys.argv[2:4])
    else:
        # 追加の引数: 字幕は「動作名=注記」、絞り込みは only=動作名,動作名、右上の題は title=文字
        opt = dict(a.split("=", 1) for a in sys.argv[4:])
        only, title = opt.pop("only", None), opt.pop("title", None)
        render(sys.argv[2], sys.argv[3], opt, only=only and only.split(","), title=title)
