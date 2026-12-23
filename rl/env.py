"""タチコマの多動作環境。1 つの方策が「指令」だけで動作を切り替える。

指令 (9 次元): vx, vy [m/s], wz [rad/s], dz [m], pitch, roll [rad], walk, lift_R, lift_L (0/1)
  walk=0 は車輪走行、walk=1 は足踏み歩行、lift_* は前脚を上げる (手を振る動きの元)。
行動 (16 次元): サーボ 12 個の目標角 + 車輪 4 個の目標速度。50 Hz。
"""
import math

import torch

import model as M
from sim import make_sim

CMD = ["vx", "vy", "wz", "dz", "pitch", "roll", "walk", "lift_R", "lift_L"]
NC, NA = len(CMD), 16
N_OBS = 3 + 3 + NC + 2 + 12 + 12 + 4 + NA
N_PRIV = N_OBS + 3 + 1 + 4 + 4 + 2
LIMIT = dict(vx=.4, vy=.4, wz=2.0, dz=(-.035, .025), pitch=.2, roll=.2,
             walk_v=.12, walk_wz=.6)
CMD_SCALE = torch.tensor([2.5, 2.5, .6, 25., 4., 4., 1., 1., 1.])
ACT_SCALE = torch.tensor([.4, .35, .4] * 4 + [12.] * 4)
# 膝を軽く曲げた構え。膝を伸ばした CAD の立位は内側の可動域が 8 度しか残らず、膝を使えない。
# 胴体の高さは CAD の立位と同じになる組み合わせ (股を下げ、膝を外へ開く)
STANCE = torch.tensor([0., math.radians(4.7), math.radians(-15.)] * 4 + [0.] * 4)
SMOOTH = .5             # サーボへの指令をならす強さ (0 でそのまま)
RATE = [.014, .014, .08, .0015, .01, .01, 9, .035, .035]     # 指令が 1 歩 (20 ms) で変われる量
GAIT_HZ = 1.6
SWING_H = .03
LIFT_H = .075

# 左右の鏡映。脚は RF<->LF, RB<->LB、旋回と車輪は符号も反転する
_leg = [1, 0, 3, 2]
ACT_PERM = [l * 3 + k for l in _leg for k in range(3)] + [12 + l for l in _leg]
ACT_SIGN = [-1., 1., 1.] * 4 + [-1.] * 4


def _obs_mirror():
    perm, sign = [], []
    def add(p, s):
        o = len(perm)
        perm.extend(o + i for i in p)
        sign.extend(s)
    add(range(3), [-1, 1, -1])
    add(range(3), [1, -1, 1])
    add([0, 1, 2, 3, 4, 5, 6, 8, 7], [1, -1, -1, 1, 1, -1, 1, 1, 1])
    add(range(2), [-1, -1])
    for _ in range(2):
        add(ACT_PERM[:12], ACT_SIGN[:12])
    add(_leg, [-1] * 4)
    add(ACT_PERM, ACT_SIGN)
    add(range(3), [1, -1, 1])
    add([0], [1])
    add(_leg, [1] * 4)
    add(_leg, [1] * 4)
    add(range(2), [1, -1])
    return perm, sign


OBS_PERM, OBS_SIGN = _obs_mirror()


HIP_XY = torch.tensor([[.0665, -.0665], [.0665, .0665], [-.0665, -.0665], [-.0665, .0665]])
AZ = torch.tensor(M.AZIMUTH, dtype=torch.float)
YAW_LO = torch.deg2rad(torch.tensor([-60., -45., -45., -60.]))
YAW_HI = torch.deg2rad(torch.tensor([45., 60., 60., 45.]))


def wheel_base(cmd, jq):
    """走行の指令から幾何で決まる分: 車輪が転がれる脚の向きと、車輪の回転速度。

    車輪は脚の向きと直角にしか転がれないので、進みたい向きに合わせて脚を旋回させる必要がある。
    これは計算で決まるので方策に探させず、方策にはここからの差分だけを出させる。
    戻り値は (脚の旋回角 [n,4]、車輪の速度 [n,4])。歩行の指令のときは 0。
    """
    dev = cmd.device
    q = jq.view(-1, 4, 3)
    reach = .034 + .068 * torch.cos(math.radians(25) - q[:, :, 1]) + .112 * torch.sin(math.radians(8) - q[:, :, 1] - q[:, :, 2])
    ang = AZ.to(dev) + q[:, :, 0]                                   # 今の脚の向き
    rx = HIP_XY[:, 0].to(dev) + reach * ang.cos()
    ry = HIP_XY[:, 1].to(dev) + reach * ang.sin()
    on = (1 - cmd[:, 6:7]).clamp(0, 1)
    vx = (cmd[:, 0:1] - cmd[:, 2:3] * ry) * on                      # 車輪の位置で必要な速度
    vy = (cmd[:, 1:2] + cmd[:, 2:3] * rx) * on
    sp = (vx ** 2 + vy ** 2).sqrt()
    yaw = torch.atan2(vy, vx) - AZ.to(dev) - math.pi / 2            # 転がる向き (脚の向き + 90 度) を合わせる
    yaw = torch.remainder(yaw + math.pi / 2, math.pi) - math.pi / 2  # 逆回しでもよいので ±90 度に畳む
    yaw = torch.max(torch.min(yaw, YAW_HI.to(dev)), YAW_LO.to(dev)) * (sp / .08).clamp(max=1.)
    wheel = (vx * ang.sin() - vy * ang.cos()) / M.WHEEL_R           # 今の脚の向きで転がれる成分だけ回す
    return yaw, wheel, reach


def servo_target(action, prev, jq, jv, cmd):
    """方策の出力 -> サーボの目標角と車輪の目標速度。

    prev は前回の目標 (なめらかにつなぐため)、jq と jv はサーボの今の角度と角速度、cmd は指令。
    方策の出力は、構えの姿勢と wheel_base の値からの差分として足す。
    脚を旋回させると車輪は地面の上を円弧に動くので、その分の回転も車輪に足しておく。
    これがないと、車輪が踏ん張ったまま脚を振ることになり、胴体が押されて動いてしまう。
    """
    dev = action.device
    a = action.clamp(-4, 4) * ACT_SCALE.to(dev) + STANCE.to(dev)
    yaw, wheel, reach = wheel_base(cmd, jq)
    servo = a[:, :12].clone()
    servo[:, 0::3] = torch.max(torch.min(servo[:, 0::3] + yaw, YAW_HI.to(dev)), YAW_LO.to(dev))
    wheel = a[:, 12:] + wheel - reach / M.WHEEL_R * jv.view(-1, 4, 3)[:, :, 0]
    return torch.cat([SMOOTH * prev[:, :12] + (1 - SMOOTH) * servo, wheel], 1)


def lift_height(cmd):
    """前脚上げの指令 0→1 の前半は重心を移すだけ、後半で脚を上げる。"""
    x = ((cmd - .4) / .6).clamp(0, 1)
    return LIFT_H * x * x * (3 - 2 * x)


def rotate_inv(q, v):
    w, u = q[:, :1], q[:, 1:]
    t = 2 * torch.linalg.cross(u, v)
    return v - w * t + torch.linalg.cross(u, t)


def build_obs(gyro, grav, cmd, phase, q, qd, wheel, last_action):
    """実機でも同じ並びで作れる観測。使うのは IMU、サーボと車輪のエンコーダー、指令だけ。"""
    walk = cmd[:, 6:7]
    clock = torch.stack([phase.sin(), phase.cos()], 1) * walk
    return torch.cat([gyro * .3, grav, cmd * CMD_SCALE.to(cmd.device), clock,
                      q, qd * .15, wheel * .04, last_action * .5], 1)


class TachikomaEnv:
    dt = .02

    def __init__(self, n=1024, backend="auto", seed=0, dr=1.0, params=None, train=True, robot_dir=None):
        self.p = params or M.Params(ridges=True)
        self.sim = make_sim(self.p, n, round(self.dt / self.p.timestep), backend, seed, dr, robot_dir=robot_dir)
        self.n, self.dr, self.train, self.device = n, dr, train, self.sim.device
        dev, m = self.device, self.sim.m
        self.g = torch.Generator(dev).manual_seed(seed)
        jid = [m.joint(f"{l}_{j}").id for l in M.LEGS for j in M.JOINTS]
        wid = [m.joint(f"{l}_wheel").id for l in M.LEGS]
        T = lambda a, t=torch.long: torch.as_tensor(a, dtype=t, device=dev)
        self.qi, self.vi, self.wvi = T(m.jnt_qposadr[jid]), T(m.jnt_dofadr[jid]), T(m.jnt_dofadr[wid])
        self.lo, self.hi = T(m.jnt_range[jid, 0], torch.float), T(m.jnt_range[jid, 1], torch.float)
        self.az = T(M.AZIMUTH, torch.float)
        self.home = T(m.qpos0, torch.float)
        self.stance = STANCE.to(dev)
        self.rate = torch.tensor(RATE, device=dev)
        self.target = self.stance.repeat(n, 1)
        self.wave = torch.zeros(n, 4, device=dev)       # 姿勢の指令を揺らす: 周期, 位相, 種類, 有無
        self.last_jv = torch.zeros(n, 12, device=dev)
        self.leg_phase = T([0, math.pi, math.pi, 0], torch.float)      # 対角の脚を組にする
        self.t = torch.zeros(n, device=dev, dtype=torch.long)
        self.cmd_t = torch.zeros(n, device=dev, dtype=torch.long)
        self.cmd, self.goal = torch.zeros(n, NC, device=dev), torch.zeros(n, NC, device=dev)
        self.phase = torch.zeros(n, device=dev)
        self.last, self.last2, self.sent = (torch.zeros(n, NA, device=dev) for _ in range(3))
        self.delay = torch.rand(n, 1, device=dev, generator=self.g) < (.5 * dr)
        self.enc_bias = (self._u(n, 12) * .03 * dr)
        self.reg = 1.                   # 動きの粗さへの罰の強さ。学習の初めは弱くする (train.py)
        self.reset(torch.arange(n, device=dev))
        self.sim.step(self.target)
        self._read(self.sim.read())

    def _u(self, *s):
        return torch.rand(*s, device=self.device, generator=self.g) * 2 - 1

    # ---- 指令の出し方 ----
    def sample_cmd(self, ids):
        k, u = len(ids), self._u
        c = torch.zeros(k, NC, device=self.device)
        kind = torch.rand(k, device=self.device, generator=self.g)
        def pick(a, b):
            return (kind >= a) & (kind < b)
        speed = lambda: (.25 + .75 * u(k).abs()) * u(k).sign()
        pose = pick(0, .17)                                     # その場で体を動かす
        c[pose, 3] = (self._u(k) * .03 - .005)[pose]
        c[pose, 4], c[pose, 5] = (u(k) * LIMIT["pitch"])[pose], (u(k) * LIMIT["roll"])[pose]
        fwd, side, spin, arc = pick(.17, .31), pick(.31, .42), pick(.42, .52), pick(.52, .62)
        c[:, 0] += speed() * LIMIT["vx"] * fwd
        c[:, 1] += speed() * LIMIT["vy"] * side
        c[:, 2] += speed() * LIMIT["wz"] * spin
        v = speed() * LIMIT["vx"]
        c[:, 0] += v * arc
        c[:, 2] += v.abs() * u(k) / .35 * arc                   # 旋回半径 0.35 m 以上
        walk = pick(.62, .80)
        ang, r = u(k) * math.pi, (.3 + .7 * u(k).abs()) * LIMIT["walk_v"] * (u(k) > -.7)
        c[:, 0] += r * ang.cos() * walk
        c[:, 1] += r * ang.sin() * walk
        c[:, 2] += u(k) * LIMIT["walk_wz"] * (u(k) > 0) * walk
        c[:, 6] = walk.float()
        lift, right = pick(.80, .96), u(k) > 0
        c[:, 7], c[:, 8] = (lift & right).float(), (lift & ~right).float()
        # 走りながらでも体を傾け、上下できるように
        mix = (fwd | side | spin | arc) & (u(k) > 0)
        c[mix, 3] = (u(k) * .02)[mix]
        c[mix, 4], c[mix, 5] = (u(k) * .1)[mix], (u(k) * .1)[mix]
        self.goal[ids] = c                                      # 残り 4% は静止
        w = torch.stack([.4 + .8 * u(k).abs(), u(k) * math.pi, u(k), ((pose | mix) & (u(k) > 0)).float()], 1)
        self.wave[ids] = w
        self.cmd_t[ids] = torch.randint(150, 450, (k,), device=self.device, generator=self.g)

    def reset(self, ids):
        k = len(ids)
        if k == 0:
            return
        q, v = self.home.repeat(k, 1), torch.zeros(k, self.sim.m.nv, device=self.device)
        q[:, self.qi] = self.stance[:12]
        if self.train:
            q[:, self.qi] += self._u(k, 12) * torch.tensor([.75, .12, .12] * 4, device=self.device)
            yaw = self._u(k) * math.pi
            q[:, 3], q[:, 6] = (yaw / 2).cos(), (yaw / 2).sin()
            q[:, 2] += .012
            q[:, 0], q[:, 1] = 3. * self._u(k), 1.5 * self._u(k)
            q[:, 0] += 1.
            v[:, :6] = self._u(k, 6) * .15
        self.sim.write(ids, q, v)
        for a in (self.last, self.last2, self.sent, self.cmd, self.last_jv):
            a[ids] = 0
        self.target[ids] = self.stance
        self.t[ids] = 0
        self.phase[ids] = (self._u(k) + 1) * math.pi
        if self.train:
            self.sample_cmd(ids)

    def _read(self, out):
        q, v, s = out
        self.qpos, self.qvel = q, v
        quat = q[:, 3:7]
        self.quat = quat
        down = torch.zeros(self.n, 3, device=self.device)
        down[:, 2] = -1
        self.grav = rotate_inv(quat, down)
        self.gyro, self.linvel = s[:, 0:3], s[:, 3:6]
        self.wpos, self.wvel = s[:, 6:18].view(-1, 4, 3), s[:, 18:30].view(-1, 4, 3)
        self.touch, self.base_touch, self.leg_touch = s[:, 30:34], s[:, 34], s[:, 35:47]
        self.com, self.comvel = s[:, 47:50], s[:, 50:53]
        self.height = q[:, 2] - .1377 * (1 + self.grav[:, 2])   # 胴体中心の高さ (立位 = 0)
        self.jq, self.jv, self.wv = q[:, self.qi], v[:, self.vi], v[:, self.wvi]
        self.yaw = torch.atan2(2 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
                               1 - 2 * (quat[:, 2] ** 2 + quat[:, 3] ** 2))

    def obs(self):
        nz = self.dr if self.train else 0.
        r = lambda x, s: x + self._u(*x.shape) * s * nz
        a = build_obs(r(self.gyro, .15), r(self.grav, .04), self.cmd, self.phase,
                      r(self.jq + self.enc_bias, .01), r(self.jv, .4), r(self.wv, 1.), self.last)
        clean = build_obs(self.gyro, self.grav, self.cmd, self.phase, self.jq, self.jv, self.wv, self.last)
        off = self.com[:, :2] - self.qpos[:, :2]
        cy, sy = self.yaw.cos(), self.yaw.sin()
        com = torch.stack([cy * off[:, 0] + sy * off[:, 1], cy * off[:, 1] - sy * off[:, 0]], 1)
        priv = torch.cat([clean, self.linvel * 2, self.height[:, None] * 25,
                          (self.touch > .3).float(), (self.wpos[:, :, 2] - M.WHEEL_R) * 20, com * 20], 1)
        return a, priv

    def step(self, action):
        a = action.clamp(-4, 4)
        use = torch.where(self.delay, self.sent, a)             # 半分の環境は通信遅れ 20 ms
        self.sent = a
        self.target = servo_target(use, self.target, self.jq, self.jv, self.cmd)
        # 可動域の外を狙った目標は、その場で端に戻す (外に溜めると戻りが遅れる)
        self.over = ((self.target[:, :12] - self.hi).clamp(min=0) + (self.lo - self.target[:, :12]).clamp(min=0)).sum(1)
        self.target[:, :12] = torch.max(torch.min(self.target[:, :12], self.hi), self.lo)
        ctrl = self.target.clone()
        ctrl[:, 12:] = ctrl[:, 12:].clamp(-33, 33)
        # 指令は急に変えず、なめらかに追わせる
        goal = self.goal.clone()
        s = 1 - self.wave[:, 3] + self.wave[:, 3] * torch.sin(
            2 * math.pi * self.wave[:, 0] * self.t * self.dt + self.wave[:, 1])
        goal[:, 3:6] *= s[:, None]
        self.cmd += (goal - self.cmd).clamp(-self.rate, self.rate)
        self.phase = (self.phase + 2 * math.pi * GAIT_HZ * self.dt) % (2 * math.pi)
        self._read(self.sim.step(ctrl))
        rew, parts = self._reward(a, ctrl)
        self.last2, self.last, self.last_jv = self.last, a, self.jv.clone()
        self.t += 1
        self.cmd_t -= 1
        bad = ~torch.isfinite(self.qpos).all(1) | ~torch.isfinite(self.qvel).all(1)
        fall = (self.base_touch > .5) | (self.grav[:, 2] > -.7) | bad
        timeout = self.t >= 1000
        rew = torch.where(fall, torch.full_like(rew, -2.), rew)
        info = dict(parts=parts, fall=fall, timeout=timeout & ~fall)
        done = fall | timeout
        if self.train:
            info["final"] = self.obs()[1]
            ids = done.nonzero().flatten()
            if len(ids):
                self.reset(ids)
                out = self.sim.read()
                self._read((out[0], out[1], torch.where(done[:, None], torch.zeros_like(out[2]), out[2])))
            new = (self.cmd_t <= 0).nonzero().flatten()
            if len(new):
                self.sample_cmd(new)
            push = torch.rand(self.n, device=self.device, generator=self.g) < .003 * self.dr
            ids = push.nonzero().flatten()
            if len(ids):
                v = self.qvel[ids].clone()
                v[:, :2] += self._u(len(ids), 2) * .2
                v[:, 3:6] += self._u(len(ids), 3) * .5
                self.sim.write(ids, self.qpos[ids], v)
        return rew, done, info

    def _margin(self, lift):
        """重心 (速度の分だけ先を見た位置) が、上げる脚以外の 3 輪の三角形の内側に何 m 入っているか。"""
        h = self.com[:, 2:3].clamp(min=.05)
        x = self.com[:, :2] + self.comvel[:, :2] * (h / 9.81).sqrt()
        w = self.wpos[:, :, :2]
        right = lift[:, 0] >= lift[:, 1]
        # 上から見て反時計回りの 3 点
        tri = torch.where(right[:, None, None], w[:, [1, 3, 2]], w[:, [0, 3, 2]])
        nxt = tri[:, [1, 2, 0]]
        e, r = nxt - tri, x[:, None] - tri
        return ((e[:, :, 0] * r[:, :, 1] - e[:, :, 1] * r[:, :, 0]) / (e.norm(dim=2) + 1e-6)).min(1).values

    def _reward(self, a, ctrl):
        c, ex = self.cmd, torch.exp
        walk, lift = c[:, 6], c[:, 7:9]
        lifting = lift.sum(1)
        wheels = (1 - walk) * (lifting == 0)
        # 胴体の傾きに左右されないよう、水平面での速度で比べる
        cy, sy = self.yaw.cos(), self.yaw.sin()
        vx = cy * self.qvel[:, 0] + sy * self.qvel[:, 1]
        vy = -sy * self.qvel[:, 0] + cy * self.qvel[:, 1]
        ev = (vx - c[:, 0]) ** 2 + (vy - c[:, 1]) ** 2
        ew = (self.gyro[:, 2] - c[:, 2]) ** 2
        # pitch の + は前のめり、roll の + は右へ傾く
        eg = (self.grav[:, 0] - c[:, 4].sin()) ** 2 + (self.grav[:, 1] + c[:, 5].sin()) ** 2
        on = (self.touch > .3).float()
        wz = self.wpos[:, :, 2] - M.WHEEL_R
        # 車輪の軸方向 (= 脚の向き) への横滑り
        head = self.yaw[:, None] + self.az + self.jq[:, 0::3]
        lat = self.wvel[:, :, 0] * head.cos() + self.wvel[:, :, 1] * head.sin()
        speed = self.wvel[:, :, :2].norm(dim=2)
        slip = (on * torch.where(walk[:, None] > 0, speed, lat.abs())).sum(1)
        # 指令どおりに動いたら車輪が軸方向へ引きずられる量。脚を転がれる向きへ向ける手がかり
        rx = self.wpos[:, :, 0] - self.qpos[:, :1]
        ry = self.wpos[:, :, 1] - self.qpos[:, 1:2]
        gx = (cy * c[:, 0] - sy * c[:, 1])[:, None] - c[:, 2:3] * ry
        gy = (sy * c[:, 0] + cy * c[:, 1])[:, None] + c[:, 2:3] * rx
        # 角度で測る (内積のままだと、真逆を向いたときに勾配が消えて抜け出せない)
        gn = (gx ** 2 + gy ** 2).sqrt()
        off = torch.asin(((gx * head.cos() + gy * head.sin()).abs() / (gn + 1e-6)).clamp(max=1.))
        align = (off * (gn / .15).clamp(max=1.)).sum(1) * (1 - walk)
        eh = self.height - c[:, 3]
        soft = 1 - .7 * (lifting > 0).float()                                 # 脚を上げる間は体の傾きを許す
        # 歩行の足並み
        s = torch.sin(self.phase[:, None] + self.leg_phase)
        swing = (s > 0).float()
        match = (on == 1 - swing).float().mean(1)
        clear = (swing * (wz - SWING_H * s).abs()).sum(1) / SWING_H / 2
        want = torch.cat([lift_height(lift), torch.zeros_like(lift)], 1)    # 脚ごとの目標の高さ
        up = (want > .002).float()
        lift_err = ((torch.cat([lift, torch.zeros_like(lift)], 1) > 0) * (wz - want).abs()).sum(1)
        margin = self._margin(lift)
        servo = self.jq
        # 端に押し付けて止める動きを覚えないよう、股上下と膝は端の手前 0.12 rad から罰する
        near = ((servo - (self.hi - .12)).clamp(min=0) + ((self.lo + .12) - servo).clamp(min=0))
        near = near.view(-1, 4, 3)[:, :, 1:].sum((1, 2))         # 旋回は端まで使ってよい
        # 同じ側の前後の足先は、爪 (左右 30 mm ずつ) が当たらない距離を保つ
        gap = (self.wpos[:, [0, 1], :2] - self.wpos[:, [2, 3], :2]).norm(dim=2)
        dev = servo.view(-1, 4, 3)
        still_z = 1 - self.wave[:, 3]                           # 弾む指令の間は上下動を罰しない
        still = (c[:, :3].abs().sum(1) < .02).float() * (1 - walk)
        tq = (self.p.servo_kp * (ctrl[:, :12] - servo)).clamp(-1.91, 1.91)
        pose_dev = (dev - self.stance[:12].view(4, 3))
        p = dict(
            alive=torch.full_like(ev, .3),
            lin=1.2 * ex(-ev / .01) + 1. * ex(-ev / .08) - .8 * (ev + 1e-6).sqrt(),
            yaw=.8 * ex(-ew / .1) + .5 * ex(-ew / 1.5),
            align=-.45 * align,
            height=soft * (.4 * ex(-(eh / .008) ** 2) + .4 * ex(-(eh / .025) ** 2)),
            tilt=soft * .5 * ex(-eg / .004) + .5 * ex(-eg / .04),
            slip=-1.2 * slip,
            grip=-.25 * (1 - walk) * ((1 - on) * (1 - up)).sum(1),
            gait=walk * (1.2 * match - .9 * clear),
            lift=(lifting > 0) * (1.2 * (1 - lift_err / LIFT_H).clamp(0, 1) + .8 * ex(-(lift_err / .02) ** 2)
                                  - .5 * (up * (self.touch / 4.5).clamp(max=1.5)).sum(1)),
            # 上げる脚を除いた 3 点の内側へ、動いている分も見込んだ重心を入れる
            shift=(lifting > 0) * 1.0 * (margin / .02).clamp(-2, 1),
            wheel=-.0012 * ((1 - wheels)[:, None] * self.wv.abs()).sum(1),
            scrape=-.3 * (self.leg_touch > .3).float().sum(1),
            limit=-3. * near - 1.5 * self.over,
            apart=-20. * (.08 - gap).clamp(min=0).sum(1),
            posture=-.1 * (pose_dev[:, :, 1:] ** 2 * (1 - up)[:, :, None]).sum((1, 2))
                    - .08 * still * (dev[:, :, 0] ** 2).sum(1),
            torque=-.012 * (tq ** 2).sum(1),
            jvel=-.0025 * (self.jv ** 2).sum(1) - .006 * ((self.jv - self.last_jv) ** 2).sum(1),
            bounce=-2. * self.qvel[:, 2] ** 2 * still_z - .05 * (self.gyro[:, :2] ** 2).sum(1),
            smooth=-.02 * ((a - self.last) ** 2).sum(1)
                   - .012 * ((a - 2 * self.last + self.last2) ** 2).sum(1),
        )
        for k in ("slip", "torque", "jvel", "smooth", "bounce", "posture"):
            p[k] = p[k] * self.reg
        return sum(p.values()), p
