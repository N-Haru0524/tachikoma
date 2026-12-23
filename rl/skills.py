"""動作の一覧。名前つきの動作を、方策への指令 (env.CMD の 9 次元) の時間変化に直す。

ここに関数を足せば、学習し直さずに新しいしぐさを作れる。
"""
import math

ZERO = dict(vx=0., vy=0., wz=0., dz=0., pitch=0., roll=0., walk=0., lift_R=0., lift_L=0.)
S = math.sin
TAU = 2 * math.pi


def _drive(t, speed=.3, turn=0.):       return dict(vx=speed, wz=turn)
def _strafe(t, speed=.3):               return dict(vy=speed)
def _spin(t, speed=1.6):                return dict(wz=speed)
def _slalom(t, speed=.3):               return dict(vx=speed, wz=.75 * S(TAU * t / 2.4))
def _walk(t, vx=.1, vy=0., turn=0.):    return dict(walk=1., vx=vx, vy=vy, wz=turn)
def _tiptoe(t):                         return dict(walk=1.)
def _wave(t, side="right"):
    # 前脚を上げたまま、体を小さく揺らして手を振る
    return {"lift_R" if side == "right" else "lift_L": 1., "roll": .05 * S(TAU * t * .9)}
def _bow(t):                            return dict(pitch=.2 * min(1, t / .6) if t < 1.6 else 0.)
def _peek(t):                           return dict(pitch=-.18, dz=.02 * min(1, t))
def _tilt(t, side="right"):             return dict(roll=.18 if side == "right" else -.18)
def _crouch(t):                         return dict(dz=-.035)
def _stretch(t):                        return dict(dz=.025)
def _bounce(t):                         return dict(dz=-.005 + .018 * S(TAU * t * 1.1))
def _wiggle(t):                         return dict(roll=.13 * S(TAU * t * 1.0))
def _dance(t):
    return dict(wz=1.2 * (1 if int(t / 2) % 2 == 0 else -1), dz=-.005 + .012 * S(TAU * t),
                roll=.08 * S(TAU * t / 2))


# 名前: (関数, 既定の秒数, 説明, アニメでの元ネタ)
SKILLS = {
    "stop":    (lambda t: {}, 1., "その場で静止する", "待機"),
    "drive":   (_drive, 3., "車輪で前進・後退。turn を付けると曲がる", "脚を開いたままのローラー走行"),
    "strafe":  (_strafe, 3., "向きを変えずに横へ走る (+ は左)", "射線を避ける横走り"),
    "spin":    (_spin, 3., "その場で旋回 (+ は左回り)", "その場でくるっと向き直る"),
    "slalom":  (_slalom, 5., "左右に蛇行しながら前進", "車の間を縫う走り"),
    "walk":    (_walk, 4., "脚を上げて歩く。斜めにも進める", "室内や段差での歩き"),
    "tiptoe":  (_tiptoe, 3., "その場で足踏み", "落ち着きのない足踏み"),
    "wave":    (_wave, 3., "前脚を上げて振る", "「はーい」と前脚を上げる返事"),
    "bow":     (_bow, 2.4, "前のめりになって戻る", "お辞儀、足元をのぞき込む"),
    "peek":    (_peek, 2.5, "体を起こして上を見る", "人の顔を見上げる"),
    "tilt":    (_tilt, 2., "体を横に傾ける", "首をかしげる"),
    "crouch":  (_crouch, 2., "低く伏せる", "物陰に身を低くする"),
    "stretch": (_stretch, 2., "背を高くする", "背伸び"),
    "bounce":  (_bounce, 3., "上下に弾む", "うれしい時の屈伸"),
    "wiggle":  (_wiggle, 3., "左右に揺れる", "わくわくして体を揺する"),
    "dance":   (_dance, 6., "回りながら弾む", "仲間とはしゃぐ"),
}
# 受け付ける範囲。上流から何が来ても、方策が学習した範囲に収める
BOUNDS = dict(vx=.4, vy=.4, wz=2., pitch=.2, roll=.2)


def command(name, t, **kw):
    """時刻 t [s] の指令を返す。"""
    return clamp({**ZERO, **SKILLS[name][0](t, **kw)})


def clamp(c):
    c = {k: float(c[k]) if math.isfinite(float(c[k])) else 0. for k in ZERO}
    b = dict(BOUNDS)
    if c["walk"]:
        b.update(vx=.12, vy=.12, wz=.6)
    for k, m in b.items():
        c[k] = max(-m, min(m, c[k]))
    c["dz"] = max(-.035, min(.025, c["dz"]))
    return c
