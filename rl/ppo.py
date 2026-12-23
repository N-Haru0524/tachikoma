"""小さな PPO。方策は左右の鏡映に対して必ず対称になる作りにしてある。"""
import torch
import torch.nn as nn

from env import ACT_PERM, ACT_SIGN, N_OBS, N_PRIV, NA, OBS_PERM, OBS_SIGN


VSCALE = 10.         # 価値の網の出力を 1 前後に保つ


def mlp(i, h, o):
    layers = []
    for w in h:
        layers += [nn.Linear(i, w), nn.ELU()]
        i = w
    return nn.Sequential(*layers, nn.Linear(i, o))


class ActorCritic(nn.Module):
    def __init__(self, hidden=(256, 128, 64)):
        super().__init__()
        self.pi, self.vf = mlp(N_OBS, hidden, NA), mlp(N_PRIV, hidden, 1)
        self.pi[-1].weight.data *= .01
        self.logstd = nn.Parameter(torch.full((8,), -.7))        # 前後 x (旋回, 上下, 膝, 車輪)
        self.register_buffer("op", torch.tensor(OBS_PERM), persistent=False)
        self.register_buffer("os", torch.tensor(OBS_SIGN, dtype=torch.float), persistent=False)
        self.register_buffer("ap", torch.tensor(ACT_PERM), persistent=False)
        self.register_buffer("as_", torch.tensor(ACT_SIGN), persistent=False)
        self.register_buffer("si", torch.tensor([0, 1, 2] * 2 + [4, 5, 6] * 2 + [3, 3, 7, 7]), persistent=False)

    def mean(self, o):
        m = o[:, self.op[:N_OBS]] * self.os[:N_OBS]
        a, b = self.pi(torch.cat([o, m])).chunk(2)
        return .5 * (a + b[:, self.ap] * self.as_)

    def value(self, o):
        m = o[:, self.op] * self.os
        a, b = self.vf(torch.cat([o, m])).chunk(2)
        return VSCALE * .5 * (a + b)[:, 0]

    def std(self):
        return self.logstd.clamp(-2.5, -.4).exp()[self.si]

    def dist(self, o):
        return torch.distributions.Normal(self.mean(o), self.std(), validate_args=False)


class PPO:
    def __init__(self, net, lr=1e-3, gamma=.99, lam=.95, clip=.2, epochs=4, batches=4,
                 ent=.003, kl=.012):
        self.net, self.opt = net, torch.optim.Adam(net.parameters(), lr=lr)
        self.lr, self.gamma, self.lam, self.clip = lr, gamma, lam, clip
        self.epochs, self.batches, self.ent, self.kl = epochs, batches, ent, kl

    def returns(self, rew, val, done, last):
        adv, g = torch.zeros_like(rew), 0
        for t in reversed(range(len(rew))):
            nxt = last if t == len(rew) - 1 else val[t + 1]
            nd = 1. - done[t]
            g = rew[t] + self.gamma * nd * nxt - val[t] + self.gamma * self.lam * nd * g
            adv[t] = g
        return adv, adv + val

    def update(self, b):
        n, kls = len(b["obs"]), []
        adv = (b["adv"] - b["adv"].mean()) / (b["adv"].std() + 1e-8)
        for _ in range(self.epochs):
            for i in torch.randperm(n, device=adv.device).chunk(self.batches):
                d = self.net.dist(b["obs"][i])
                logp = d.log_prob(b["act"][i]).sum(1)
                with torch.no_grad():
                    s0, m0 = b["std"], b["mean"][i]
                    kl = (torch.log(d.scale / s0) + (s0 ** 2 + (m0 - d.loc) ** 2) / (2 * d.scale ** 2) - .5).sum(1).mean()
                    kls.append(kl.item())
                    if kl > 2 * self.kl:
                        self.lr = max(1e-4, self.lr / 1.5)
                    elif kl < .5 * self.kl:
                        self.lr = min(1e-3, self.lr * 1.5)
                    for g in self.opt.param_groups:
                        g["lr"] = self.lr
                r = (logp - b["logp"][i]).exp()
                pl = -torch.min(r * adv[i], r.clamp(1 - self.clip, 1 + self.clip) * adv[i]).mean()
                v = self.net.value(b["priv"][i])
                vl = (((v - b["ret"][i]) / VSCALE) ** 2).mean()
                loss = pl + vl - self.ent * d.entropy().sum(1).mean()
                self.opt.zero_grad()
                loss.backward()
                # 価値の大きな勾配で方策の学習が弱まらないよう、別々に抑える
                nn.utils.clip_grad_norm_([*self.net.pi.parameters(), self.net.logstd], 1.)
                nn.utils.clip_grad_norm_(self.net.vf.parameters(), 1.)
                self.opt.step()
        return sum(kls) / len(kls)
