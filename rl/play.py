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
from env import ACT_SCALE, CMD, GAIT_HZ, build_obs, rotate_inv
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
    RATE = np.array([.02, .02, .12, .002, .015, .015, 9, 9, 9])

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
        c = a * ACT_SCALE.numpy()
        d.ctrl[:12], d.ctrl[12:] = np.clip(c[:12], self.lo, self.hi), np.clip(c[12:], -33, 33)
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
    print(f"{'動作':<22}{'指令':<26}{'実測 (後半の平均)':<44}{'最大トルク':<9}最高速  前後の足の間隔  車輪以外の接地")
    for name, kw, sec in TOUR:
        r = SimRobot(net, servo)
        rows, fell, tq, sp = [], False, 0, 0
        for i in range(int((sec + 1) / r.dt)):
            r.set_command(command(name, i * r.dt, **kw))
            r.tick()
            s = r.state()
            rows.append(s)
            fell |= s["fallen"]
            tq, sp = max(tq, abs(s["torque"]).max()), max(sp, abs(r.d.qvel[r.vi]).max())
        h = rows[len(rows) // 2:]
        c = command(name, sec * .5, **kw)
        ask = " ".join(f"{k}={v:.2f}" for k, v in c.items() if v)
        got = " ".join(f"{k}={np.mean([x[k] for x in h]):+.2f}" for k in ("vx", "vy", "wz", "pitch", "roll"))
        got += f" dz={np.mean([x['dz'] for x in h])*1000:+.0f}mm"
        up = np.array([x["wheel_h"] for x in h]).max(0) * 1000
        print(f"{name:<10}{str(kw or ''):<26}{ask:<34}{got}  足{up.round().astype(int)}mm {tq:.2f}N·m {sp:.1f}rad/s {min(x['gap'] for x in rows)*1000:.0f}mm {np.mean([x['scrape'] > 0 for x in rows]):.0%} {'転倒' if fell else 'OK'}")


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
    a = ap.parse_args()
    net, servo = load_policy(a.ckpt)
    video(net, servo, a.video, a.only) if a.video else table(net, servo)
