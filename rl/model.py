"""CAD が書き出した robot/model.zip (URDF と STL) から MuJoCo の学習用モデルを組み立てる。

CAD が更新されたら robot/model.zip を新しい書き出しに置き換えるだけでよい。
未確定の値 (サーボ電圧、サスのばね定数など) は Params にまとめてある。
"""
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import zipfile

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
LEGS = ["RF", "LF", "RB", "LB"]                    # URDF と同じ並び。右 = -y
AZIMUTH = np.deg2rad([-45, 45, -135, 135])          # 立位で脚が向く方位
JOINTS = ["hip_yaw", "hip_pitch", "knee"]
WHEEL_R = 0.015

SERVO = {  # 停動トルク [N·m]、無負荷速度 [rad/s] (どちらの速度も控えめな目安)
    "7.4V": (1.91, 4.7),
    "12V": (2.94, 4.7),
}


@dataclass
class Params:
    servo: str = "7.4V"
    servo_kp: float = 17.8          # 位置ゲイン。実機で同定するまでの仮値
    servo_armature: float = 0.028   # 1/345 減速後の回転子慣性の目安
    servo_friction: float = 0.05
    wheel_stall: float = 0.06       # N20 の目安
    wheel_noload: float = 40.0      # rad/s (約 380 rpm)
    sus_k: float = 1200.0           # 足首サス。CAD の設計値 (ばねは未購入)
    sus_preload: float = 2.4        # N
    sus_c: float = 8.0
    sus_armature: float = .025      # kg。0 だと 4 ms 刻みで接地が振動するので、数値を安定させるために足す
    friction: float = 0.8
    timestep: float = 0.004
    ridges: bool = False            # 床に低い段 (敷居やコード) を置く。学習用


def _robot_dir():
    """zip を robot/export に展開する。zip が変わっていれば展開し直す。"""
    src, dst = ROOT / "robot/model.zip", ROOT / "robot/export"
    stamp = dst / ".source"
    with zipfile.ZipFile(src) as z:
        key = " ".join(f"{i.CRC:08x}" for i in z.infolist())
        if not (stamp.exists() and stamp.read_text() == key):
            shutil.rmtree(dst, ignore_errors=True)
            for i in z.infolist():                  # zip の中のフォルダ名には頼らない
                name = Path(i.filename).name
                if name:
                    out = dst / ("meshes" if name.lower().endswith(".stl") else "") / name
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(z.read(i))
            stamp.write_text(key)
    return dst


def _foot_points(stl, out, r=.002):
    """足先の形状から、床に最初に触れる点を傾きごとに拾う。"""
    raw = stl.read_bytes()
    tri = np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")])
    v = np.frombuffer(raw, tri, int.from_bytes(raw[80:84], "little"), 84)["v"].reshape(-1, 3).astype(float)
    side = np.array([-out[1], out[0], 0])
    pts = []
    for lean, axis in ((25, out), (50, out), (75, out), (-30, out), (-60, out), (35, side), (-35, side)):
        a = np.deg2rad(lean)
        d = np.sin(a) * axis - np.cos(a) * np.array([0, 0, 1.])
        p = v[np.argmax(v @ d)] - r * d
        # 左右の爪のように同じ高さの点は中央にまとめない (左右対称を保つため軸上に寄せる)
        if axis is out:
            p = p - side * (p @ side)
        if all(np.linalg.norm(p - q) > .003 for q in pts):
            pts.append(p)
    return pts


def build_spec(p: Params = Params(), visual: bool = False, robot_dir=None) -> mujoco.MjSpec:
    robot_dir = Path(robot_dir or _robot_dir())
    urdf = (robot_dir / "tachikoma.urdf").read_text(encoding="utf-8")
    head = (f'<mujoco><compiler meshdir="{robot_dir.as_posix()}" strippath="false" '
            'discardvisual="false" fusestatic="false" balanceinertia="true"/></mujoco>')
    urdf = re.sub(r'(<robot name="[^"]*">)', lambda m: m.group(1) + head, urdf, count=1)
    # 脚の当たり判定メッシュは重いので、下でカプセルに置き換える
    urdf = re.sub(r'<collision><geometry><mesh [^>]*/></geometry></collision>', '', urdf)
    if not visual:
        urdf = re.sub(r'<visual>.*?</visual>', '', urdf, flags=re.S)
    s = mujoco.MjSpec.from_string(urdf)
    s.option.timestep = p.timestep
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    s.option.iterations, s.option.ls_iterations = 8, 12
    s.visual.global_.offwidth, s.visual.global_.offheight = 1280, 720

    world, base = s.worldbody, s.body("base")
    if not base.joints:
        base.add_freejoint(name="root")
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, .05],
                   friction=[p.friction, .005, .0001], contype=1, conaffinity=0)

    if p.ridges:                    # x > 0.6 m の側だけに置き、反対側は平らなまま残す
        rng = np.random.default_rng(0)
        for i in range(20):
            top, r = rng.uniform(.003, .008), .02
            along_y = i % 2 == 0
            c = [.8 + .28 * i, 0] if along_y else [3.4, -3 + .32 * i]
            d = np.array([rng.uniform(-.15, .15), 1]) if along_y else np.array([1, rng.uniform(-.15, .15)])
            a, b = np.array(c) - 2.8 * d, np.array(c) + 2.8 * d
            world.add_geom(name=f"ridge{i}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[r, 0, 0],
                           fromto=[*a, top - r, *b, top - r], contype=8, conaffinity=0,
                           friction=[p.friction, .005, .0001])

    def is_visual(g):
        return g.type == mujoco.mjtGeom.mjGEOM_MESH

    # contype/conaffinity: 床1 / 胴体2 / 脚は床と胴体に当たる。脚どうしは下の leg_leg で見る
    for g in base.geoms:
        if not is_visual(g):
            g.contype, g.conaffinity, g.group = 2, 1, 3
    stall, speed = SERVO[p.servo]
    for leg, az in zip(LEGS, AZIMUTH):
        out = np.array([np.cos(az), np.sin(az), 0])
        thigh, shin = s.body(f"{leg}_thigh"), s.body(f"{leg}_shin")
        foot, wheel = s.body(f"{leg}_foot"), s.body(f"{leg}_wheel")
        ankle = np.array(foot.pos)
        # 太ももは股側を少し空けて胴体との常時接触を避ける
        knee = np.array(shin.pos)
        for body, name, a, b, r in ((thigh, "thigh", knee * .5, knee, .018),
                                    (shin, "shin", ankle * .1, ankle, .014)):
            body.add_geom(name=f"{leg}_{name}_col", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                          fromto=[*a, *b], size=[r, 0, 0], contype=4 if name == "shin" else 0,
                          conaffinity=3 | (4 if name == "shin" else 0), group=3, mass=0)
        # 車輪より先にフォークや爪が床に付かないかを、出っ張りに置いた小球で見る (凸包より速い)
        for i, c in enumerate(_foot_points(robot_dir / f"meshes/{leg}_foot.stl", out)):
            foot.add_geom(name=f"{leg}_foot{i}_col", type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=c,
                          size=[.002, 0, 0], contype=0, conaffinity=1, group=3, mass=0)
        for g in wheel.geoms:
            if not is_visual(g):
                g.name = f"{leg}_tire"
                g.contype, g.conaffinity, g.group = 0, 1 | 8, 3
                g.friction = [p.friction, .005, .0001]
                g.solref, g.solimp = [.008, 1], [.95, .99, .001, .5, 2]

        for jn in JOINTS:
            j = s.joint(f"{leg}_{jn}")
            # 停動トルクと無負荷速度を結ぶ直線を、逆起電力ぶんの粘性として入れる
            j.damping, j.armature, j.frictionloss = [stall / speed, 0, 0], p.servo_armature, p.servo_friction
            j.actfrcrange = [0, 0]
            j.actfrclimited = False
            a = s.add_actuator(name=f"{leg}_{jn}", target=f"{leg}_{jn}",
                               trntype=mujoco.mjtTrn.mjTRN_JOINT)
            a.set_to_position(kp=p.servo_kp)
            a.forcelimited, a.forcerange = True, [-stall, stall]
        j = s.joint(f"{leg}_ankle_sus")
        j.stiffness, j.damping = [p.sus_k, 0, 0], [p.sus_c, 0, 0]
        j.armature = p.sus_armature
        j.springref = p.sus_preload / p.sus_k
        j.actfrclimited = False
        j = s.joint(f"{leg}_wheel")
        j.damping, j.armature, j.frictionloss = [p.wheel_stall / p.wheel_noload, 0, 0], 1e-5, .001
        j.actfrclimited = False
    for leg in LEGS:
        a = s.add_actuator(name=f"{leg}_wheel", target=f"{leg}_wheel",
                           trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_velocity(kv=.02)
        a.forcelimited, a.forcerange = True, [-p.wheel_stall, p.wheel_stall]

    # ---- センサ (順番は env.py の SENSORS と対応) ----
    base.add_site(name="imu", pos=[0, 0, .1377])
    T, O = mujoco.mjtSensor, mujoco.mjtObj
    def sensor(name, typ, objtype, obj):
        s.add_sensor(name=name, type=typ, objtype=objtype, objname=obj)
    sensor("gyro", T.mjSENS_GYRO, O.mjOBJ_SITE, "imu")
    sensor("linvel", T.mjSENS_VELOCIMETER, O.mjOBJ_SITE, "imu")
    for leg in LEGS:
        sensor(f"{leg}_wpos", T.mjSENS_FRAMEPOS, O.mjOBJ_BODY, f"{leg}_wheel")
    for leg in LEGS:
        sensor(f"{leg}_wvel", T.mjSENS_FRAMELINVEL, O.mjOBJ_BODY, f"{leg}_wheel")
    def touch(body, name, pos, r):
        body.add_site(name=name, pos=pos, size=[r, r, r], type=mujoco.mjtGeom.mjGEOM_SPHERE, group=5)
        sensor(name, T.mjSENS_TOUCH, O.mjOBJ_SITE, name)
    for leg in LEGS:
        touch(s.body(f"{leg}_wheel"), f"{leg}_touch", [0, 0, 0], .03)
    touch(base, "base_touch", [0, 0, .15], .4)
    for part in ("thigh", "shin", "foot"):
        for leg in LEGS:
            touch(s.body(f"{leg}_{part}"), f"{leg}_{part}_touch", [0, 0, 0], .2)

    sensor("com", T.mjSENS_SUBTREECOM, O.mjOBJ_BODY, "base")
    sensor("comvel", T.mjSENS_SUBTREELINVEL, O.mjOBJ_BODY, "base")

    if visual:
        _decorate(s)
    return s


def _decorate(s):
    s.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                  builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                  rgb1=[.86, .9, .95], rgb2=[.55, .62, .72], width=256, height=1536)
    s.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                  builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                  rgb1=[.80, .82, .85], rgb2=[.70, .73, .77], width=256, height=256)
    m = s.add_material(name="grid", texrepeat=[10, 10], texuniform=True)
    m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    s.geom("floor").material = "grid"
    s.worldbody.add_light(pos=[.5, -1, 2.5], dir=[-.2, .4, -1], diffuse=[.6, .6, .6],
                          type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    color = dict(base=[.13, .33, .75, 1], hip=[.42, .44, .48, 1], thigh=[.13, .33, .75, 1],
                 shin=[.13, .33, .75, 1], foot=[.45, .47, .5, 1], wheel=[.08, .08, .09, 1])
    for b in s.bodies:
        for g in b.geoms:
            if g.type == mujoco.mjtGeom.mjGEOM_MESH:
                g.rgba = color[b.name.split("_")[-1]]
                g.group, g.contype, g.conaffinity = 2, 0, 0
    # 目の位置が分かるように白い球を足す (見た目だけ、質量なし)
    for pos in ([.0625, 0, .195], [0, .0625, .195], [0, -.0625, .195]):
        s.body("base").add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[.0175, 0, 0], pos=pos,
                                rgba=[.95, .95, .92, 1], group=2, contype=0, conaffinity=0, mass=0)


def build(p: Params = Params(), visual=False, robot_dir=None) -> mujoco.MjModel:
    return build_spec(p, visual, robot_dir).compile()


if __name__ == "__main__":
    m = build()
    print("nq", m.nq, "nv", m.nv, "nu", m.nu, "質量", m.body_mass.sum())
