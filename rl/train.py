"""学習。例: python train.py --envs 4096 --iters 3000 --out runs/v1

GPU があれば MuJoCo Warp、なければ CPU で動く。--resume で続きから。
進捗は <out>/progress.json と log.csv に書く。
"""
import argparse
import json
import time
from pathlib import Path

import torch

import model as M
from env import TachikomaEnv
from ppo import PPO, ActorCritic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--servo", default="7.4V", choices=list(M.SERVO))
    ap.add_argument("--backend", default="auto", choices=["auto", "cpu", "warp"])
    ap.add_argument("--dr", type=float, default=1.0)
    ap.add_argument("--out", default="runs/default")
    ap.add_argument("--resume")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=1e9)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = TachikomaEnv(a.envs, a.backend, a.seed, a.dr, M.Params(servo=a.servo))
    dev = env.device
    net = ActorCritic().to(dev)
    algo = PPO(net)
    it0 = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev, weights_only=True)
        net.load_state_dict(ck["net"])
        if "opt" in ck:
            algo.opt.load_state_dict(ck["opt"])
            algo.lr = algo.opt.param_groups[0]["lr"]
        it0 = ck.get("iter", 0)

    def save(name, it):
        torch.save(dict(net=net.state_dict(), opt=algo.opt.state_dict(), iter=it, servo=a.servo), out / name)

    log = open(out / "log.csv", "a", encoding="utf-8")
    o, pr = env.obs()
    t0, H = time.time(), a.horizon
    for it in range(it0, a.iters):
        B = {k: [] for k in ("obs", "priv", "act", "logp", "mean", "val", "rew", "done")}
        parts, falls = {}, 0.
        env.reg = min(1., .15 + .85 * it * a.envs * H / 60e6)    # 6000 万歩かけて本来の強さへ
        with torch.no_grad():
            std = net.std()
            for _ in range(H):
                d = net.dist(o)
                act = d.sample()
                val = net.value(pr)
                rew, done, info = env.step(act)
                rew = rew * .1
                to = info["timeout"]
                if to.any():                                    # 時間切れは転倒ではないので価値で補う
                    rew = rew + algo.gamma * net.value(info["final"]) * to
                for k, v in zip(B, (o, pr, act, d.log_prob(act).sum(1), d.loc, val, rew, done.float())):
                    B[k].append(v)
                for k, v in info["parts"].items():
                    parts[k] = parts.get(k, 0) + v.mean().item() / H
                falls += info["fall"].float().sum().item()
                o, pr = env.obs()
            B = {k: torch.stack(v) for k, v in B.items()}
            adv, ret = algo.returns(B["rew"], B["val"], B["done"], net.value(pr))
        flat = {k: v.flatten(0, 1) for k, v in B.items()}
        flat.update(adv=adv.flatten(), ret=ret.flatten(), std=std)
        kl = algo.update(flat)
        if it == it0 and log.tell() == 0:
            log.write("iter,steps,sec,falls_per_min,total," + ",".join(parts) + "\n")
        sec = time.time() - t0
        fpm = falls / (a.envs * H * env.dt / 60)
        log.write(f"{it+1},{(it+1)*a.envs*H},{sec:.0f},{fpm:.3f},{sum(parts.values()):.4f},"
                  + ",".join(f"{v:.4f}" for v in parts.values()) + "\n")
        log.flush()
        if (it + 1) % 20 == 0 or it + 1 == a.iters:
            eta = sec / (it + 1 - it0) * (a.iters - it - 1)
            (out / "progress.json").write_text(json.dumps(dict(
                iter=it + 1, total=a.iters, elapsed_s=round(sec), eta_s=round(eta), reward=sum(parts.values()))))
            print(f"{it+1}/{a.iters} {(it+1-it0)*a.envs*H/sec:.0f}step/s 報酬{sum(parts.values()):.2f} "
                  f"転倒{fpm:.2f}/分 kl{kl:.3f} lr{algo.lr:.1e} std{net.std().mean():.2f} "
                  + " ".join(f"{k}{v:.2f}" for k, v in parts.items()), flush=True)
            save("latest.pt", it + 1)
        if (it + 1) % 500 == 0:
            save(f"iter{it+1}.pt", it + 1)
        if sec / 60 > a.max_minutes:
            break
    save("latest.pt", it + 1)


if __name__ == "__main__":
    main()
