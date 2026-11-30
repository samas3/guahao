import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import copy
import os
import time
from collections import Counter

# =========================================================
# 1. 规则引擎
# =========================================================
RESOURCE, ATK1, ATK2, ATK3, DEF1, DEF2, DEF3, ALLDEF, SUICIDE = range(9)
N_ACTIONS = 9
CONTINUE, WIN, LOSE, DRAW = 0, 1, 2, 3

R_MAX = 10   # 资源上限（必须定义在 legal_mask / resolve 之前）

def is_attack(a):  return ATK1 <= a <= ATK3
def is_defense(a): return DEF1 <= a <= DEF3
def atk_power(a):  return a - ATK1 + 1
def def_kind(a):   return a - DEF1 + 1

def cost(a):
    if is_attack(a): return atk_power(a)
    if a == ALLDEF:  return 1
    return 0

def legal_mask(res):
    m = np.ones(N_ACTIONS, dtype=bool)
    for a in (ATK1, ATK2, ATK3, ALLDEF):
        if cost(a) > res:
            m[a] = False
    if res >= R_MAX:
        m[RESOURCE] = False
    return m

def resolve(r1, r2, a1, a2):
    ok1, ok2 = cost(a1) <= r1, cost(a2) <= r2
    if not ok1 and not ok2: return DRAW, r1, r2
    if not ok1:             return LOSE, r1, r2
    if not ok2:             return WIN,  r1, r2

    if a1 == SUICIDE and a2 == SUICIDE: return DRAW, r1, r2
    if a1 == SUICIDE: return (WIN if is_attack(a2) else LOSE), r1, r2
    if a2 == SUICIDE: return (LOSE if is_attack(a1) else WIN), r1, r2

    a1_atk, a2_atk = is_attack(a1), is_attack(a2)
    a1_def, a2_def = is_defense(a1), is_defense(a2)

    if a1_atk and a2_atk:
        p1, p2 = atk_power(a1), atk_power(a2)
        if p1 > p2: return WIN,  r1, r2
        if p1 < p2: return LOSE, r1, r2
        return CONTINUE, r1 - p1, r2 - p2

    if a1_atk and a2_def:
        if atk_power(a1) == def_kind(a2):
            return CONTINUE, r1 - atk_power(a1), r2
        return WIN, r1, r2

    if a2_atk and a1_def:
        if atk_power(a2) == def_kind(a1):
            return CONTINUE, r1, r2 - atk_power(a2)
        return LOSE, r1, r2

    if a1_atk and a2 == ALLDEF: return CONTINUE, r1 - atk_power(a1), r2 - 1
    if a2_atk and a1 == ALLDEF: return CONTINUE, r1 - 1, r2 - atk_power(a2)

    if a1_atk: return WIN,  r1, r2
    if a2_atk: return LOSE, r1, r2

    nr1 = min(R_MAX, r1 + int(a1 == RESOURCE)) - int(a1 == ALLDEF)
    nr2 = min(R_MAX, r2 + int(a2 == RESOURCE)) - int(a2 == ALLDEF)
    return CONTINUE, nr1, nr2


class GameEnv:
    def __init__(self, max_turns=150, hist_len=4):
        self.max_turns = max_turns
        self.hist_len  = hist_len
        self.reset()

    def reset(self):
        self.r1, self.r2 = 0, 0
        self.turn = 0
        self.history = []
        self.done = False
        self.winner = None

    def step(self, a1, a2):
        out, nr1, nr2 = resolve(self.r1, self.r2, a1, a2)
        self.r1, self.r2 = nr1, nr2
        self.history.append((a1, a2))
        if len(self.history) > self.hist_len:
            self.history = self.history[-self.hist_len:]
        self.turn += 1
        if   out == WIN:  self.done, self.winner = True, 1
        elif out == LOSE: self.done, self.winner = True, 2
        elif out == DRAW: self.done, self.winner = True, 0
        elif self.turn >= self.max_turns:
            self.done, self.winner = True, 0
        return self.done, self.winner


# =========================================================
# 2. 超参数
# =========================================================
HIST_LEN = 0
OBS_DIM  = 6 + HIST_LEN * 2 * N_ACTIONS

LAYER_DIM = 128

# PPO
LR         = 1e-4
GAMMA      = 0.97
LAM        = 0.95
CLIP       = 0.2
ENT_COEF   = 0.08
VF_COEF    = 0.5
CLIP_NORM  = 0.5

# 训练
MAX_TURNS  = 20
ITERS      = 300
PER_ITER   = 128
EPOCHS     = 2

# 对手池
POOL_SIZE  = 20
POOL_EVERY = 25

# 对手采样比例（总和 = 1.0）
SELF_RATIO      = 0.30
POOL_RATIO      = 0.35
RANDOM_RATIO    = 0.15
GREEDY_RATIO    = 0.10
DEFENSIVE_RATIO = 0.10

# 奖励
STEP_PENALTY = -0.05
DRAW_REWARD  = -0.8

CHECKPOINT_DIR = "checkpoints"
SAVE_EVERY     = 100


# =========================================================
# 3. 状态编码
# =========================================================
def encode(r_self, r_opp, turn, history, max_turns, perspective):
    base = np.array([
        min(r_self, R_MAX) / R_MAX,
        min(r_opp,  R_MAX) / R_MAX,
        np.tanh((r_self - r_opp) / 3.0),
        np.log1p(r_self) / 5.0,
        np.log1p(r_opp)  / 5.0,
        turn / max(1, max_turns),
    ], dtype=np.float32)

    h = np.zeros(HIST_LEN * 2 * N_ACTIONS, dtype=np.float32)
    if HIST_LEN > 0:
        recent = list(reversed(history[-HIST_LEN:]))
        for i, (a1, a2) in enumerate(recent):
            my, opp = (a1, a2) if perspective == 1 else (a2, a1)
            b = i * 2 * N_ACTIONS
            h[b + my] = 1.0
            h[b + N_ACTIONS + opp] = 1.0
    return np.concatenate([base, h])


# =========================================================
# 4. 策略网络
# =========================================================
class PolicyNet(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, n_actions=N_ACTIONS, hidden=LAYER_DIM):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, hidden)
        self.pi  = nn.Linear(hidden, n_actions)
        self.v   = nn.Linear(hidden, 1)

    def forward(self, x):
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        h = F.relu(self.fc3(h))
        return self.pi(h), self.v(h).squeeze(-1)

    def act(self, x, mask, deterministic=False):
        logits, v = self.forward(x)
        logits = logits.masked_fill(~mask, -1e9)
        dist = torch.distributions.Categorical(logits=logits)
        a = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        return a, dist.log_prob(a), v


def net_action(net, obs, mask, device, deterministic=False):
    x = torch.as_tensor(obs,  dtype=torch.float32, device=device).unsqueeze(0)
    m = torch.as_tensor(mask, dtype=torch.bool,    device=device).unsqueeze(0)
    with torch.no_grad():
        a, lp, v = net.act(x, m, deterministic)
    return int(a.item()), float(lp.item()), float(v.item())


class PPOAgent:
    def __init__(self, device="cuda", lr=LR):
        self.device = device
        self.net = PolicyNet().to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)


# =========================================================
# 5. checkpoint
# =========================================================
def get_config():
    return {
        "OBS_DIM":   OBS_DIM,
        "HIST_LEN":  HIST_LEN,
        "R_MAX":     R_MAX,
        "LAYER_DIM": LAYER_DIM,
        "N_ACTIONS": N_ACTIONS,
        "MAX_TURNS": MAX_TURNS,
        "LR":        LR,
    }


def save_checkpoint(path, agent, pool, extra=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    ckpt = {
        "net":    agent.net.state_dict(),
        "opt":    agent.opt.state_dict(),
        "pool":   [p.state_dict() for p in pool],
        "config": get_config(),
        "extra":  extra or {},
    }
    torch.save(ckpt, path)
    return path


def _torch_load(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_checkpoint(path, device="cuda", load_opt=True, load_pool=True):
    ckpt = _torch_load(path, device)
    cfg  = ckpt.get("config", {})

    if cfg.get("OBS_DIM") and cfg["OBS_DIM"] != OBS_DIM:
        raise ValueError(
            f"OBS_DIM mismatch: ckpt={cfg['OBS_DIM']} current={OBS_DIM}. "
            f"请把 HIST_LEN 改成 {cfg.get('HIST_LEN')} 再加载。"
        )
    if cfg.get("LAYER_DIM") and cfg["LAYER_DIM"] != LAYER_DIM:
        raise ValueError(
            f"LAYER_DIM mismatch: ckpt={cfg['LAYER_DIM']} current={LAYER_DIM}"
        )

    agent = PPOAgent(device)
    agent.net.load_state_dict(ckpt["net"])
    agent.net.to(device)

    if load_opt and "opt" in ckpt:
        agent.opt.load_state_dict(ckpt["opt"])

    pool = []
    if load_pool:
        for sd in ckpt.get("pool", []):
            n = copy.deepcopy(agent.net)
            n.load_state_dict(sd)
            n.to(device).eval()
            pool.append(n)

    return agent, pool, cfg, ckpt.get("extra", {})


# =========================================================
# 6. 规则基线策略
# =========================================================
def policy_random(r_self, r_opp, mask, rng):
    return int(rng.choice(np.where(mask)[0]))

def policy_greedy_attack(r_self, r_opp, mask, rng):
    for a in (ATK3, ATK2, ATK1):
        if mask[a]:
            return a
    return RESOURCE

def policy_defensive(r_self, r_opp, mask, rng):
    if r_opp >= 1 and rng.random() < 0.6:
        if mask[ALLDEF]:
            return ALLDEF
        return int(rng.choice([DEF1, DEF2, DEF3]))
    return RESOURCE


# =========================================================
# 7. 轨迹采样 + GAE
# =========================================================
def gae_returns(rewards, values, gamma=GAMMA, lam=LAM):
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last = 0.0
    for t in reversed(range(T)):
        next_v = values[t + 1] if t + 1 < T else 0.0
        delta = rewards[t] + gamma * next_v - values[t]
        last  = delta + gamma * lam * last
        adv[t] = last
    ret = adv + np.asarray(values, dtype=np.float32)
    return adv, ret


def collect(agent, pool, env, n_episodes, device,
            gamma=GAMMA, lam=LAM, step_penalty=STEP_PENALTY, rng=None, train_epsilon=0.05):
    if rng is None:
        rng = random.Random()

    samples = []
    stats = {
        "episodes": 0,
        "steps":    0,
        "lengths":  [],
        "opp_types": Counter(),
    }

    for _ in range(n_episodes):
        env.reset()

        # 根据比例决定对手类型
        pool_ratio = POOL_RATIO if len(pool) > 0 else 0.0
        self_ratio = SELF_RATIO + (POOL_RATIO - pool_ratio)  # pool 空时全给 self
        r = rng.random()

        if r < self_ratio:
            opp_type = "self"
            opp = agent.net
        elif r < self_ratio + pool_ratio:
            opp_type = "pool"
            opp = rng.choice(pool)
        elif r < self_ratio + pool_ratio + RANDOM_RATIO:
            opp_type = "random"
            opp = None
        elif r < self_ratio + pool_ratio + RANDOM_RATIO + GREEDY_RATIO:
            opp_type = "greedy"
            opp = None
        else:
            opp_type = "defensive"
            opp = None

        stats["opp_types"][opp_type] += 1

        traj1, traj2 = [], []
        while not env.done:
            r1, r2, turn, hist = env.r1, env.r2, env.turn, env.history
            o1 = encode(r1, r2, turn, hist, env.max_turns, 1)
            o2 = encode(r2, r1, turn, hist, env.max_turns, 2)
            m1, m2 = legal_mask(r1), legal_mask(r2)

            a1, lp1, v1 = net_action(agent.net, o1, m1, device)
            if rng.random() < train_epsilon:
                valid = np.where(m1)[0]
                a1 = int(rng.choice(valid))

            if opp_type == "self":
                a2, lp2, v2 = net_action(agent.net, o2, m2, device)
            elif opp_type == "pool":
                a2, _, _ = net_action(opp, o2, m2, device)
                lp2 = v2 = None
            elif opp_type == "random":
                a2 = policy_random(r2, r1, m2, rng)
                lp2 = v2 = None
            elif opp_type == "greedy":
                a2 = policy_greedy_attack(r2, r1, m2, rng)
                lp2 = v2 = None
            else:  # defensive
                a2 = policy_defensive(r2, r1, m2, rng)
                lp2 = v2 = None

            traj1.append(dict(obs=o1, mask=m1, a=a1, logp=lp1, v=v1))
            if opp_type == "self":
                traj2.append(dict(obs=o2, mask=m2, a=a2, logp=lp2, v=v2))

            env.step(a1, a2)
            stats["steps"] += 1

        stats["episodes"] += 1
        stats["lengths"].append(env.turn)

        w = env.winner
        def final_reward(persp, turn_count):
            if w == 0:
                return DRAW_REWARD
            base = 1.0 if w == persp else -1.0
            # 局长越短，奖励/惩罚越重；最多 ±30% 调整
            speed = 1.0 - min(turn_count, MAX_TURNS) / MAX_TURNS
            scale = 1.0 + 0.3 * speed
            return base * scale

        for traj, persp, include in [(traj1, 1, True),
                                     (traj2, 2, opp_type == "self")]:
            if not include or len(traj) == 0:
                continue
            rewards = [step_penalty] * len(traj)
            rewards[-1] += final_reward(persp, env.turn)
            values = [s["v"] for s in traj]
            adv, ret = gae_returns(rewards, values, gamma, lam)
            for s, ad, rt in zip(traj, adv, ret):
                s["adv"] = float(ad)
                s["ret"] = float(rt)
            samples.extend(traj)

    return samples, stats


# =========================================================
# 8. PPO 更新
# =========================================================
def ppo_update(agent, samples, epochs=EPOCHS, batch=256,
               clip=CLIP, ent_coef=ENT_COEF, vf_coef=VF_COEF, target_kl=0.03):
    stats = {
        "pi_loss": [], "v_loss": [], "entropy": [], "total_loss": [],
        "approx_kl": [], "clip_frac": [], "n_updates": 0,
    }
    if not samples:
        return stats

    obs    = torch.as_tensor(np.stack([s["obs"]  for s in samples]),
                             dtype=torch.float32, device=agent.device)
    masks  = torch.as_tensor(np.stack([s["mask"] for s in samples]),
                             dtype=torch.bool,    device=agent.device)
    acts   = torch.as_tensor([s["a"]    for s in samples],
                             dtype=torch.long,    device=agent.device)
    old_lp = torch.as_tensor([s["logp"] for s in samples],
                             dtype=torch.float32, device=agent.device)
    adv    = torch.as_tensor([s["adv"]  for s in samples],
                             dtype=torch.float32, device=agent.device)
    ret    = torch.as_tensor([s["ret"]  for s in samples],
                             dtype=torch.float32, device=agent.device)

    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    N = len(samples)

    for _ in range(epochs):
        idx = torch.randperm(N, device=agent.device)
        for start in range(0, N, batch):
            b = idx[start:start + batch]
            logits, v = agent.net(obs[b])
            logits = logits.masked_fill(~masks[b], -1e9)
            dist = torch.distributions.Categorical(logits=logits)

            new_lp = dist.log_prob(acts[b])
            log_ratio = new_lp - old_lp[b]
            ratio  = log_ratio.exp()

            s1 = ratio * adv[b]
            s2 = torch.clamp(ratio, 1 - clip, 1 + clip) * adv[b]
            pi_loss = -torch.min(s1, s2).mean()
            v_loss  = F.mse_loss(v, ret[b])
            entropy = dist.entropy().mean()

            loss = pi_loss + vf_coef * v_loss - ent_coef * entropy
            agent.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.net.parameters(), CLIP_NORM)
            agent.opt.step()

            with torch.no_grad():
                approx_kl = ((ratio - 1) - log_ratio).mean().item()
                clip_frac = ((ratio - 1).abs() > clip).float().mean().item()

            stats["pi_loss"].append(pi_loss.item())
            stats["v_loss"].append(v_loss.item())
            stats["entropy"].append(entropy.item())
            stats["total_loss"].append(loss.item())
            stats["approx_kl"].append(approx_kl)
            stats["clip_frac"].append(clip_frac)
            stats["n_updates"] += 1
            if approx_kl > target_kl:
                return stats   # 提前结束

    return stats


# =========================================================
# 9. 评估
# =========================================================
def eval_vs(agent, opp_fn, env, n=200, device="cuda", seed=123):
    rng = random.Random(seed)
    w = l = d = 0
    for _ in range(n):
        env.reset()
        while not env.done:
            r1, r2, turn, hist = env.r1, env.r2, env.turn, env.history
            o1 = encode(r1, r2, turn, hist, env.max_turns, 1)
            m1 = legal_mask(r1)
            a1, _, _ = net_action(agent.net, o1, m1, device)

            m2 = legal_mask(r2)
            a2 = opp_fn(r2, r1, m2, rng)

            env.step(a1, a2)
        if   env.winner == 1: w += 1
        elif env.winner == 2: l += 1
        else:                 d += 1
    return w / n, l / n, d / n


def eval_self(agent, env, pool=None, n=200, device="cuda"):
    w = l = d = 0
    for _ in range(n):
        env.reset()
        use_pool = pool is not None and len(pool) > 0 and random.random() < 0.5
        opp = random.choice(pool) if use_pool else agent.net
        while not env.done:
            r1, r2, turn, hist = env.r1, env.r2, env.turn, env.history
            o1 = encode(r1, r2, turn, hist, env.max_turns, 1)
            o2 = encode(r2, r1, turn, hist, env.max_turns, 2)
            a1, _, _ = net_action(agent.net, o1, legal_mask(r1), device)
            a2, _, _ = net_action(opp,       o2, legal_mask(r2), device)
            env.step(a1, a2)
        if   env.winner == 1: w += 1
        elif env.winner == 2: l += 1
        else:                 d += 1
    return w / n, l / n, d / n


def eval_deterministic(agent, env, n=200, device="cuda"):
    """双方都用 argmax，专门检测策略塌缩"""
    w = l = d = 0
    for _ in range(n):
        env.reset()
        while not env.done:
            r1, r2, turn, hist = env.r1, env.r2, env.turn, env.history
            o1 = encode(r1, r2, turn, hist, env.max_turns, 1)
            o2 = encode(r2, r1, turn, hist, env.max_turns, 2)
            a1, _, _ = net_action(agent.net, o1, legal_mask(r1), device, deterministic=True)
            a2, _, _ = net_action(agent.net, o2, legal_mask(r2), device, deterministic=True)
            env.step(a1, a2)
        if   env.winner == 1: w += 1
        elif env.winner == 2: l += 1
        else:                 d += 1
    return w / n, l / n, d / n


# =========================================================
# 10. 训练主循环
# =========================================================
def train(total_iters=ITERS, episodes_per_iter=PER_ITER, pool_size=POOL_SIZE,
          pool_every=POOL_EVERY, device="cuda", seed=0,
          checkpoint_dir=CHECKPOINT_DIR, save_every=SAVE_EVERY):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rng = random.Random(seed)

    env = GameEnv(max_turns=MAX_TURNS, hist_len=HIST_LEN)
    agent = PPOAgent(device)
    pool = []

    os.makedirs(checkpoint_dir, exist_ok=True)
    PRINT_EVERY = 10
    log_hist = {k: [] for k in
                ["pi_loss", "v_loss", "entropy", "total_loss", "approx_kl", "clip_frac"]}
    n_samples_hist = []
    total_train_episodes = 0
    total_train_steps = 0

    for it in range(total_iters):
        samples, cs = collect(agent, pool, env, episodes_per_iter, device, rng=rng)
        total_train_episodes += cs["episodes"]
        total_train_steps += cs["steps"]

        stats = ppo_update(agent, samples)

        if stats["n_updates"] > 0:
            for k in log_hist:
                log_hist[k].append(np.mean(stats[k]))
            n_samples_hist.append(len(samples))

        if (it + 1) % PRINT_EVERY == 0 and len(log_hist["pi_loss"]) > 0:
            avg = {k: float(np.mean(v[-PRINT_EVERY:])) for k, v in log_hist.items()}
            n_samp = float(np.mean(n_samples_hist[-PRINT_EVERY:]))
            avg_len = total_train_steps / max(1, total_train_episodes)
            print(
                f"iter {it+1:4d} | "
                f"pi {avg['pi_loss']:+.3f} | "
                f"v {avg['v_loss']:.3f} | "
                f"ent {avg['entropy']:.3f} | "
                f"kl {avg['approx_kl']:.4f} | "
                f"clip {avg['clip_frac']:.2f} | "
                f"samples {n_samp:.0f} | "
                f"eps {total_train_episodes} | "
                f"avg_len {avg_len:.1f}"
            )
            # print(f"  opp dist: {dict(cs['opp_types'])}")

        if (it + 1) % 10 == 0:
            wr, lr, dr = eval_vs(agent, policy_random, env, n=100, device=device)
            sw, sl, sd = eval_self(agent, env, pool=pool, n=100, device=device)
            print(f"  eval | random {wr:.2f}/{lr:.2f}/{dr:.2f} | "
                  f"self-vs-pool {sw:.2f}/{sl:.2f}/{sd:.2f} | pool {len(pool)}")

        if (it + 1) % pool_every == 0:
            pool.append(copy.deepcopy(agent.net).to(device))
            if len(pool) > pool_size:
                pool.pop(0)

        if save_every > 0 and (it + 1) % save_every == 0:
            path = os.path.join(checkpoint_dir, f"iter_{it+1:04d}.pt")
            save_checkpoint(path, agent, pool,
                            extra={"iter": it + 1, "seed": seed,
                                   "train_episodes": total_train_episodes,
                                   "train_steps": total_train_steps})
            print(f"  saved -> {path}")
            old = sorted([f for f in os.listdir(checkpoint_dir)
                          if f.startswith("iter_") and f.endswith(".pt")])
            for f in old[:-5]:
                os.remove(os.path.join(checkpoint_dir, f))

    final_path = os.path.join(checkpoint_dir, "final.pt")
    save_checkpoint(final_path, agent, pool,
                    extra={"iter": total_iters, "seed": seed,
                           "train_episodes": total_train_episodes,
                           "train_steps": total_train_steps,
                           "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    print(f"\n[final] saved -> {final_path}")
    print(f"total train episodes: {total_train_episodes}, steps: {total_train_steps}")

    return agent, pool, final_path


# =========================================================
# 11. 入口
# =========================================================
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    agent, pool, final_path = train(total_iters=ITERS, device=device)

    env = GameEnv(max_turns=MAX_TURNS, hist_len=HIST_LEN)
    print("\n=== final evaluation (n=500) ===")
    for name, fn in [("random",     policy_random),
                     ("greedy_atk", policy_greedy_attack),
                     ("defensive",  policy_defensive)]:
        w, l, d = eval_vs(agent, fn, env, n=500, device=device)
        print(f"vs {name:10s}: win {w:.2f}  lose {l:.2f}  draw {d:.2f}")

    w, l, d = eval_self(agent, env, pool=pool, n=500, device=device)
    print(f"self-vs-pool  : win1 {w:.2f} win2 {l:.2f} draw {d:.2f}")

    w, l, d = eval_deterministic(agent, env, n=200, device=device)
    print(f"deterministic : win1 {w:.2f} win2 {l:.2f} draw {d:.2f}")

    save_checkpoint(
        os.path.join(CHECKPOINT_DIR, "final_eval.pt"),
        agent, pool,
        extra={"iter": ITERS},
    )
    print(f"\nmodel path: {final_path}")