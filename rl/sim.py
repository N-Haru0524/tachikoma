"""並列シミュレーションの土台。CPU (MuJoCo 本体) と GPU (MuJoCo Warp) を同じ口で使う。

step(ctrl) -> (qpos, qvel, sensor)  いずれも torch.Tensor [環境数, 次元]
各環境の質量・摩擦・サーボの強さは最初に一度だけばらつかせる。
"""
import mujoco
import numpy as np
import torch

import model as M


def randomize(m: mujoco.MjModel, n: int, rng: np.random.Generator, scale: float = 1.0):
    """環境ごとに変えるモデルの値を作る。印刷部品の質量が概算なので広めに取る。"""
    u = lambda lo, hi, shape: 1 + scale * (rng.uniform(lo, hi, shape) - 1)
    f = {}
    base = m.body("base").id
    k = u(.9, 1.1, (n, m.nbody))
    k[:, base] = u(.85, 1.2, n)
    f["body_mass"] = m.body_mass[None] * k
    f["body_inertia"] = m.body_inertia[None] * k[..., None]
    ipos = np.repeat(m.body_ipos[None], n, 0)
    ipos[:, base] += scale * rng.uniform(-1, 1, (n, 3)) * [.012, .008, .01]
    f["body_ipos"] = ipos
    fr = np.repeat(m.geom_friction[None], n, 0)
    fr[:, :, 0] *= u(.5, 1.4, (n, 1))
    f["geom_friction"] = fr
    servo = np.array([m.actuator(f"{l}_{j}").id for l in M.LEGS for j in M.JOINTS])
    dofs = m.jnt_dofadr[m.actuator_trnid[servo, 0]]
    gain, bias = np.repeat(m.actuator_gainprm[None], n, 0), np.repeat(m.actuator_biasprm[None], n, 0)
    kp = u(.75, 1.25, (n, len(servo)))
    gain[:, servo, 0] *= kp
    bias[:, servo, 1] *= kp
    f["actuator_gainprm"], f["actuator_biasprm"] = gain, bias
    rngf = np.repeat(m.actuator_forcerange[None], n, 0)
    rngf[:, servo] *= u(.75, 1.0, (n, 1, 1))      # 電池の電圧低下
    f["actuator_forcerange"] = rngf
    damp = np.repeat(m.dof_damping[None], n, 0)
    damp[:, dofs] *= u(.85, 1.3, (n, len(dofs)))
    f["dof_damping"] = damp
    sus = m.jnt_dofadr[[m.joint(f"{l}_ankle_sus").id for l in M.LEGS]]
    f["dof_damping"][:, sus] *= u(.6, 1.6, (n, 1))
    st = np.repeat(m.jnt_stiffness[None], n, 0)
    st[:, [m.joint(f"{l}_ankle_sus").id for l in M.LEGS]] *= u(.6, 1.6, (n, 1))
    f["jnt_stiffness"] = st
    return f


class CpuSim:
    def __init__(self, m, n, substeps, fields, threads):
        from mujoco import rollout
        self.m, self.n, self.substeps, self.device = m, n, substeps, "cpu"
        self.models = []
        for i in range(n):
            mi = __import__("copy").copy(m)
            for k, v in fields.items():
                getattr(mi, k)[:] = v[i]
            self.models.append(mi)
        self.data = [mujoco.MjData(m) for _ in range(threads)]
        self.pool = rollout.Rollout(nthread=threads)
        spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.ns = mujoco.mj_stateSize(m, spec)
        s0 = np.zeros(self.ns)
        d = mujoco.MjData(m)
        mujoco.mj_getState(m, d, s0, spec)
        self.state = np.repeat(s0[None], n, 0)
        self.warm = np.zeros((n, m.nv))
        self.out = np.zeros((n, substeps, self.ns))
        self.sens = np.zeros((n, substeps, m.nsensordata))

    def step(self, ctrl):
        c = np.repeat(ctrl.numpy().astype(np.float64)[:, None], self.substeps, 1)
        self.pool.rollout(self.models, self.data, self.state, c, initial_warmstart=self.warm,
                          state=self.out, sensordata=self.sens)
        self.state = self.out[:, -1].copy()
        return self.read()

    def read(self):
        nq, nv = self.m.nq, self.m.nv
        t = lambda a: torch.from_numpy(a.astype(np.float32))
        return t(self.state[:, 1:1 + nq]), t(self.state[:, 1 + nq:1 + nq + nv]), t(self.sens[:, -1])

    def write(self, ids, qpos, qvel):
        i, nq, nv = ids.numpy(), self.m.nq, self.m.nv
        self.state[i, 1:1 + nq] = qpos.numpy()
        self.state[i, 1 + nq:1 + nq + nv] = qvel.numpy()


class WarpSim:
    def __init__(self, m, n, substeps, fields, device):
        import mujoco_warp as mjw
        import warp as wp
        wp.config.quiet = True
        self.mjw, self.wp, self.m, self.n, self.substeps, self.device = mjw, wp, m, n, substeps, device
        self.ctx = wp.ScopedDevice(device)
        with self.ctx:
            self.mw = mjw.put_model(m)
            self.mw.opt.warn_overflow &= ~(mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS)
            for k, v in fields.items():
                old = getattr(self.mw, k)
                setattr(self.mw, k, wp.array(v.astype(np.float32), dtype=old.dtype))
            self.d = mjw.make_data(m, nworld=n, nconmax=24, njmax=110)
            if wp.get_device(device).is_cuda:
                with wp.ScopedCapture() as cap:
                    self._sub()
                self.graph = cap.graph
            else:
                self.graph = None
        self.qpos, self.qvel = wp.to_torch(self.d.qpos), wp.to_torch(self.d.qvel)
        self.ctrl, self.sensor = wp.to_torch(self.d.ctrl), wp.to_torch(self.d.sensordata)
        self.warm = wp.to_torch(self.d.qacc_warmstart)

    def _sub(self):
        for _ in range(self.substeps):
            self.mjw.step(self.mw, self.d)

    def step(self, ctrl):
        self.ctrl[:] = ctrl
        with self.ctx:
            self.wp.capture_launch(self.graph) if self.graph else self._sub()
        return self.read()

    def read(self):
        return self.qpos.clone(), self.qvel.clone(), self.sensor.clone()

    def write(self, ids, qpos, qvel):
        self.qpos[ids], self.qvel[ids], self.warm[ids] = qpos, qvel, 0.


def make_sim(p: M.Params, n, substeps, backend="auto", seed=0, dr=1.0, threads=None, robot_dir=None):
    import os
    if backend == "auto":
        backend = "warp" if torch.cuda.is_available() else "cpu"
    m = M.build(p, robot_dir=robot_dir)
    fields = randomize(m, n, np.random.default_rng(seed), dr)
    if backend == "cpu":
        return CpuSim(m, n, substeps, fields, threads or os.cpu_count())
    return WarpSim(m, n, substeps, fields, "cuda:0" if torch.cuda.is_available() else "cpu")
