"""Claude Code から タチコマを動かすための MCP サーバー。

  Claude Code (考える側、数秒に 1 回) --MCP--> このサーバー --指令 9 個--> 方策 (50 Hz) --> サーボと車輪

シミュレーションで試す:
  claude mcp add tachikoma -- python <このフォルダ>/claude_link.py runs/v1/latest.pt
ロボット側 (Raspberry Pi) で常駐させ、LAN の PC からつなぐ:
  TACHIKOMA_TOKEN=<長い合言葉> python claude_link.py policy.pt --http 0.0.0.0:8000
  claude mcp add --transport http tachikoma http://<ロボットの IP>:8000/mcp --header "Authorization: Bearer <合言葉>"

安全のための決まり: 動作には必ず終わりの時刻があり、次の指示が来なければ自分で止まる。
指令は学習した範囲に収める。転倒したら指令を受け付けない (reset で復帰)。
"""
import argparse
import hmac
import io
import math
import os
import threading
import time

import numpy as np
from mcp.server import MCPServer
from mcp.server.mcpserver import Image
from mcp.server.mcpserver.exceptions import ToolError

import model as M
from env import CMD
from skills import SKILLS, ZERO, clamp, command

MAX_SECONDS = 10.
SPEEDS = {"speed": "速さ [m/s] (spin は rad/s)", "turn": "旋回 [rad/s]", "vx": "前 [m/s]",
          "vy": "左 [m/s]", "side": "right / left"}


class Runner:
    """方策を 50 Hz で回し続けるスレッド。robot は play.SimRobot と同じ口を持つもの。"""

    def __init__(self, robot, camera=None):
        self.robot, self.camera = robot, camera
        self.lock = threading.Lock()
        self.plan, self.t0, self.until, self.name = (lambda t: ZERO), 0., 0., "stop"
        self.shot, self.shot_ready = False, threading.Event()
        self.image, self.fallen, self.alive = None, False, True
        self.status = robot.state()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        nxt = time.monotonic()
        while self.alive:
            with self.lock:
                now = time.monotonic()
                active = now < self.until and not self.fallen
                self.robot.set_command(self.plan(now - self.t0) if active else ZERO)
                if not self.fallen:
                    self.robot.tick()
                self.status = self.robot.state()
                self.fallen |= self.status["fallen"]
                if not active:
                    self.name = "fallen" if self.fallen else "stop"
                # 描画の道具は作ったスレッドでしか使えないので、撮影もここでする
                if self.shot and self.camera:
                    self.image, self.shot = self.camera(self.robot), False
                    self.shot_ready.set()
            nxt = max(nxt + self.robot.dt, time.monotonic() - .1)
            time.sleep(max(0, nxt - time.monotonic()))

    def start(self, name, plan, seconds):
        if self.fallen:
            raise ToolError("転倒しています。reset を呼んでください")
        if not (math.isfinite(seconds) and seconds > 0):
            raise ToolError("seconds は正の数にしてください")
        seconds = min(seconds, MAX_SECONDS)
        try:
            plan(0.)                               # 引数の誤りは動き出す前に見つける
        except (TypeError, ValueError) as e:
            raise ToolError(f"options が正しくありません: {e}") from e
        with self.lock:
            self.plan, self.name = plan, name
            self.t0 = time.monotonic()
            self.until = self.t0 + seconds
        return seconds

    def take_photo(self):
        if self.camera is None:
            raise ToolError("カメラがありません")
        self.shot_ready.clear()
        self.shot = True
        if not self.shot_ready.wait(10):
            raise ToolError("カメラの応答がありません")
        return self.image


def sim_camera():
    """正面の目の位置から見た画像 (シミュレーション用)。"""
    import mujoco
    from PIL import Image as PImage
    keep = {}

    def shoot(robot):
        if "r" not in keep:
            keep["r"] = mujoco.Renderer(robot.m, 480, 640)
        q = robot.d.qpos
        R = robot.d.body("base").xmat.reshape(3, 3)
        cam = mujoco.MjvCamera()
        f = R @ [1, 0, 0]
        cam.distance = .3
        cam.lookat = q[:3] + R @ [.09, 0, .195] + f * cam.distance
        cam.azimuth, cam.elevation = math.degrees(math.atan2(f[1], f[0])), math.degrees(math.asin(f[2]))
        keep["r"].update_scene(robot.d, cam)
        b = io.BytesIO()
        PImage.fromarray(keep["r"].render()).save(b, "JPEG", quality=80)
        return b.getvalue()
    return shoot


def build_server(run: Runner):
    s = MCPServer("tachikoma", instructions=(
        "小型 4 脚車輪ロボットを動かす。向きは前 +x、左 +y、左回りが正。"
        "動作は指定した秒数で自動的に止まる。長く動かすときは、カメラと状態を確かめながら短い動作を重ねる。"))

    @s.tool()
    def list_actions() -> dict:
        """使える動作の名前と説明の一覧。"""
        import inspect
        out = {}
        for k, (fn, sec, text, _) in SKILLS.items():
            args = {n: dict(default=p.default, meaning=SPEEDS.get(n, "")) for n, p in inspect.signature(fn).parameters.items() if n != "t"}
            out[k] = dict(text=text, seconds=sec, options=args)
        return out

    @s.tool()
    def act(name: str, seconds: float | None = None, options: dict | None = None) -> str:
        """名前つきの動作を始める (すぐ戻る)。前の動作は打ち切られる。最長 10 秒。"""
        if name not in SKILLS:
            raise ToolError(f"知らない動作です: {name}。使えるのは {', '.join(SKILLS)}")
        opts = options or {}
        sec = run.start(name, lambda t: command(name, t, **opts), seconds or SKILLS[name][1])
        return f"{name} を {sec:.1f} 秒"

    @s.tool()
    def move(vx: float = 0, vy: float = 0, turn: float = 0, seconds: float = 1, walk: bool = False) -> str:
        """速度を直接指定して動く。vx, vy [m/s]、turn [rad/s]。walk=false は車輪 (前後か横か旋回)、true は歩行 (斜めも可、最高 0.12 m/s)。"""
        c = clamp({**ZERO, "vx": vx, "vy": vy, "wz": turn, "walk": float(walk)})
        sec = run.start("move", lambda t: c, seconds)
        return f"vx={c['vx']:.2f} vy={c['vy']:.2f} turn={c['wz']:.2f} を {sec:.1f} 秒"

    @s.tool()
    def pose(height_mm: float = 0, pitch_deg: float = 0, roll_deg: float = 0, seconds: float = 2) -> str:
        """その場で姿勢を変える。height -35〜25 mm、pitch + は前のめり、roll + は右へ傾く (各 11 度まで)。"""
        c = clamp({**ZERO, "dz": height_mm / 1000, "pitch": math.radians(pitch_deg), "roll": math.radians(roll_deg)})
        return f"姿勢を {run.start('pose', lambda t: c, seconds):.1f} 秒"

    @s.tool()
    def stop() -> str:
        """すぐに止まる。"""
        with run.lock:
            run.until = 0.
        return "停止"

    @s.tool()
    def get_state() -> dict:
        """今の動作、残り秒数、姿勢、サーボと車輪のエンコーダーの値。"""
        x = run.status
        d = np.rad2deg(x["joints"]).round(1)
        return dict(
            action=run.name, remaining_s=round(max(0., run.until - time.monotonic()), 2), fallen=run.fallen,
            pitch_deg=round(math.degrees(x["pitch"]), 1), roll_deg=round(math.degrees(x["roll"]), 1),
            joints_deg={l: dict(zip(M.JOINTS, map(float, d[i * 3:i * 3 + 3]))) for i, l in enumerate(M.LEGS)},
            wheel_rad=dict(zip(M.LEGS, map(float, np.round(x["wheels"], 2)))),
            wheel_rad_s=dict(zip(M.LEGS, map(float, np.round(x["wheel_vel"], 1)))))

    @s.tool()
    def get_camera() -> Image:
        """正面カメラの今の画像。"""
        return Image(data=run.take_photo(), format="jpeg")

    if hasattr(run.robot, "reset"):
        @s.tool()
        def reset() -> str:
            """シミュレーションを立った状態に戻す。"""
            with run.lock:
                run.robot.reset()
                run.fallen, run.until = False, 0.
            return "初期姿勢に戻しました"
    return s


def require_token(app, token):
    """合言葉のない HTTP 接続を断る。"""
    async def guarded(scope, receive, send):
        if scope["type"] == "http":
            got = dict(scope["headers"]).get(b"authorization", b"")
            if not hmac.compare_digest(got, b"Bearer " + token.encode()):
                await send(dict(type="http.response.start", status=401, headers=[]))
                await send(dict(type="http.response.body", body=b"unauthorized"))
                return
        await app(scope, receive, send)
    return guarded


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--http", metavar="HOST:PORT", help="省略すると標準入出力でつなぐ")
    a = ap.parse_args()
    from play import SimRobot, load_policy
    net, servo = load_policy(a.ckpt)
    server = build_server(Runner(SimRobot(net, servo, visual=True), sim_camera()))
    if a.http:
        import uvicorn
        token = os.environ.get("TACHIKOMA_TOKEN")
        if not token:
            ap.error("--http には環境変数 TACHIKOMA_TOKEN が必要です")
        host, port = a.http.rsplit(":", 1)
        uvicorn.run(require_token(server.streamable_http_app(host=host), token), host=host, port=int(port))
    else:
        server.run()
