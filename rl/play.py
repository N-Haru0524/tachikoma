"""学習した方策を 1 台で動かして、数値の確認と動画の書き出しをする。

python play.py runs/v1/latest.pt                 # 全動作の成績表
python play.py runs/v1/latest.pt --video out.mp4 # 動作を順に見せる動画 (Linux で画面がなければ MUJOCO_GL=osmesa)
"""
import argparse
import math

import mujoco
import numpy as np
import torch

import model as M
from env import CMD, GAIT_HZ, RATE, STANCE, build_obs, rotate_inv, servo_target
from ppo import ActorCritic
from skills import SKILLS, ZERO, command


def load_policy(path):
    net = ActorCritic()
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(ck["net"])
    return net.eval(), ck.get("servo", "7.4V")


class SimRobot:
    """方策 1 つとシミュレーション上の 1 台。実機版も同じ口 (set_command / tick / state) にする。"""
    dt = .02
    RATE = np.array(RATE)

    def __init__(self, policy, servo="7.4V", visual=False):
        self.net = policy
        self.m = M.build(M.Params(servo=servo), visual=visual)
        self.d = mujoco.MjData(self.m)
        self.sub = round(self.dt / self.m.opt.timestep)
        J = [self.m.joint(f"{l}_{j}") for l in M.LEGS for j in M.JOINTS]
        W = [self.m.joint(f"{l}_wheel") for l in M.LEGS]
        self.qi, self.vi = [j.qposadr[0] for j in J], [j.dofadr[0] for j in J]
        self.wi, self.wq = [j.dofadr[0] for j in W], [j.qposadr[0] for j in W]
        self.lo, self.hi = np.array([j.range for j in J]).T
        self.reset()

    def reset(self):
        self.goal, self.cmd = np.zeros(9), np.zeros(9)
        self.last, self.phase = np.zeros(16), 0.
        mujoco.mj_resetData(self.m, self.d)
        self.target = STANCE[None].clone()
        self.d.qpos[self.qi] = STANCE[:12].numpy()
        mujoco.mj_forward(self.m, self.d)

    def set_command(self, c):
        self.goal = np.array([c[k] for k in CMD])

    def tick(self):
        d = self.d
        self.cmd += np.clip(self.goal - self.cmd, -self.RATE, self.RATE)
        self.phase = (self.phase + 2 * math.pi * GAIT_HZ * self.dt) % (2 * math.pi)
        T = lambda x: torch.tensor(np.asarray(x), dtype=torch.float)[None]
        grav = rotate_inv(T(d.qpos[3:7]), T([0, 0, -1]))
        o = build_obs(T(d.sensordata[:3]), grav, T(self.cmd), torch.tensor([self.phase], dtype=torch.float),
                      T(d.qpos[self.qi]), T(d.qvel[self.vi]), T(d.qvel[self.wi]), T(self.last))
        with torch.no_grad():
            a = self.net.mean(o)[0].clamp(-4, 4).numpy()
        self.last = a
        self.target = servo_target(torch.tensor(a)[None], self.target, T(d.qpos[self.qi]), T(d.qvel[self.vi]), T(self.cmd))
        c = self.target[0].numpy()
        self.target[0, :12] = torch.tensor(np.clip(c[:12], self.lo, self.hi), dtype=torch.float)
        d.ctrl[:12], d.ctrl[12:] = self.target[0, :12].numpy(), np.clip(c[12:], -33, 33)
        for _ in range(self.sub):
            mujoco.mj_step(self.m, d)

    def state(self):
        d, q = self.d, self.d.qpos[3:7]
        yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        g = rotate_inv(torch.tensor(q[None]), torch.tensor([[0, 0, -1.]], dtype=torch.double))[0].numpy()
        c, s = math.cos(yaw), math.sin(yaw)
        return dict(
            x=d.qpos[0], y=d.qpos[1], yaw=yaw, pitch=math.asin(np.clip(g[0], -1, 1)),
            roll=math.asin(np.clip(-g[1], -1, 1)), dz=d.qpos[2] - .1377 * (1 + g[2]),
            vx=c * d.qvel[0] + s * d.qvel[1], vy=-s * d.qvel[0] + c * d.qvel[1], wz=d.sensordata[2],
            joints=d.qpos[self.qi].copy(), wheels=d.qpos[self.wq].copy(), wheel_vel=d.qvel[self.wi].copy(),
            wheel_h=d.sensordata[6:18].reshape(4, 3)[:, 2] - M.WHEEL_R,
            torque=d.actuator_force[:12].copy(), touch=d.sensordata[30:34].copy(),
            scrape=int((d.sensordata[35:47] > .3).sum()),
            gap=float(np.linalg.norm(np.diff(d.sensordata[6:18].reshape(4, 3)[[[0, 2], [1, 3]], :2], axis=1), axis=2).min()),
            fallen=bool(g[2] > -.7 or d.sensordata[34] > .5))


TOUR = [("drive", {}, 3), ("drive", dict(speed=-.3), 2.5), ("strafe", {}, 2.5), ("strafe", dict(speed=-.3), 2.5),
        ("spin", {}, 3), ("slalom", {}, 5), ("walk", dict(vx=.08, vy=.08), 4), ("wave", {}, 3),
        ("wave", dict(side="left"), 3), ("bow", {}, 2.4), ("peek", {}, 2.5), ("tilt", {}, 2),
        ("crouch", {}, 2), ("stretch", {}, 2), ("bounce", {}, 3), ("wiggle", {}, 3), ("dance", {}, 6)]


def table(net, servo):
    """動作ごとに、指令と実測の平均、時間変化も含めた追従誤差 (二乗平均) を出す。"""
    keys = ("vx", "vy", "wz", "dz", "pitch", "roll")
    unit = dict(dz=("mm", 1000), pitch=("度", 57.3), roll=("度", 57.3))
    for name, kw, sec in TOUR:
        r = SimRobot(net, servo)
        rows, cmds = [], []
        for i in range(int(sec / r.dt)):
            r.set_command(command(name, i * r.dt, **kw))
            r.tick()
            if i * r.dt > .8:                                   # 動き出しの 0.8 秒は除く
                rows.append(r.state())
                cmds.append(r.cmd.copy())
        c = np.array(cmds)
        out = []
        for k in keys:
            u, f = unit.get(k, ("", 1))
            got, ask = np.array([x[k] for x in rows]) * f, c[:, CMD.index(k)] * f
            err = np.sqrt(np.mean((got - ask) ** 2))
            if abs(ask).max() > 1e-3 or err > dict(vx=.05, vy=.05, wz=.15, dz=6, pitch=3, roll=3)[k]:
                out.append(f"{k} {ask.mean():+.2f}→{got.mean():+.2f}{u} (誤差{err:.2f})")
        foot = np.array([x["wheel_h"] for x in rows]) * 1000
        if c[:, 6:].any():
            out.append("足の高さ 最大" + "/".join(f"{x:.0f}" for x in foot.max(0)) + " 平均" + "/".join(f"{x:.0f}" for x in foot.mean(0)) + "mm")
        tq = np.array([abs(x["torque"]) for x in rows])
        print(f"{name:<8}{' '.join(map(str, kw.values())):<10}{'転倒 ' if any(x['fallen'] for x in rows) else ''}{'、'.join(out) or '静止'}"
              f" | トルク 平均{tq.mean():.2f} 最大{tq.max():.2f}N·m、足間隔{min(x['gap'] for x in rows)*1000:.0f}mm、"
              f"車輪以外の接地{np.mean([x['scrape'] > 0 for x in rows]):.0%}")


def loads(net, servo):
    """サーボ選定用: 動作ごと・関節の種類ごとのトルクと角速度 (50 Hz で採取、動き出しも含む)。"""
    stall = M.SERVO[servo][0]
    print("動作,関節,トルク最大,トルク99%,トルク実効,角速度最大,角速度99%,上限張り付き%  (N·m, rad/s)")
    for name, kw, sec in TOUR:
        r = SimRobot(net, servo)
        tq, wv, wt, ww = [], [], [], []
        for i in range(int(sec / r.dt)):
            r.set_command(command(name, i * r.dt, **kw))
            r.tick()
            tq.append(abs(r.d.actuator_force[:12]).reshape(4, 3))
            wv.append(abs(r.d.qvel[r.vi]).reshape(4, 3))
            wt.append(abs(r.d.actuator_force[12:]))
            ww.append(abs(r.d.qvel[r.wi]))
        tq, wv, wt, ww = map(np.array, (tq, wv, wt, ww))
        rows = [(j, tq[:, :, k], wv[:, :, k], stall) for k, j in enumerate(M.JOINTS)] + [("wheel", wt, ww, r.m.actuator_forcerange[12, 1])]
        for j, t, v, lim in rows:
            print(f"{name} {' '.join(map(str, kw.values()))},{j},{t.max():.3f},{np.percentile(t, 99):.3f},{np.sqrt((t ** 2).mean()):.3f},"
                  f"{v.max():.2f},{np.percentile(v, 99):.2f},{(t > .98 * lim).mean() * 100:.1f}")


def video(net, servo, path, only=None, size=(960, 540)):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont
    r = SimRobot(net, servo, visual=True)
    ren = mujoco.Renderer(r.m, size[1], size[0])
    cam, opt = mujoco.MjvCamera(), mujoco.MjvOption()
    cam.distance, cam.elevation, cam.azimuth = .95, -18, 140
    opt.geomgroup[:] = [1, 0, 1, 0, 0, 0]
    font = None
    for f in ("/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf", "C:/Windows/Fonts/meiryo.ttc",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        try:
            font = ImageFont.truetype(f, 26)
            break
        except OSError:
            pass
    w = imageio.get_writer(path, fps=25, quality=7, macro_block_size=4)
    look = np.array([0, 0, .1])
    for name, kw, sec in TOUR:
        if only and name not in only:
            continue
        label = SKILLS[name][2] if font else name
        for i in range(int((sec + .8) / r.dt)):
            t = i * r.dt
            r.set_command(command(name, t, **kw) if t < sec else ZERO)
            r.tick()
            if i % 2:
                continue
            look += .15 * (np.array([r.d.qpos[0], r.d.qpos[1], .1]) - look)
            cam.lookat = look
            ren.update_scene(r.d, cam, opt)
            im = Image.fromarray(ren.render())
            ImageDraw.Draw(im).text((24, 20), f"{name}  {label}", fill=(20, 30, 50), font=font)
            w.append_data(np.asarray(im))
    w.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--video")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--loads", action="store_true", help="サーボ選定用のトルクと角速度の表")
    a = ap.parse_args()
    net, servo = load_policy(a.ckpt)
    if a.loads:
        loads(net, servo)
    else:
        video(net, servo, a.video, a.only) if a.video else table(net, servo)
