# play_gui.py —— tkinter 人机对战
import os
import argparse
import tkinter as tk
from tkinter import ttk

import torch

from game import (
    RESOURCE, ATK1, ATK2, ATK3, DEF1, DEF2, DEF3, ALLDEF, SUICIDE,
    N_ACTIONS, WIN, LOSE, DRAW, CONTINUE,
    R_MAX, HIST_LEN, MAX_TURNS,
    cost, legal_mask, resolve, encode, net_action,
    load_checkpoint,
)

ACTION_NAMES = {
    RESOURCE: "回复", ATK1: "攻击1", ATK2: "攻击2", ATK3: "攻击3",
    DEF1: "防御1", DEF2: "防御2", DEF3: "防御3",
    ALLDEF: "全防", SUICIDE: "自杀",
}
ACTION_KEYS = [RESOURCE, ATK1, ATK2, ATK3, DEF1, DEF2, DEF3, ALLDEF, SUICIDE]


def button_text(a):
    name = ACTION_NAMES[a]
    c = cost(a)
    return f"{name} ({c})" if c > 0 else name


class GameGUI:
    def __init__(self, root, agent, device, deterministic=False):
        self.root = root
        self.agent = agent
        self.device = device
        self.deterministic = deterministic

        self.stats = {"win": 0, "lose": 0, "draw": 0}
        self.buttons = {}

        self._build_ui()
        self.new_game()

    # ---------- UI 构建 ----------
    def _build_ui(self):
        self.root.title("资源攻防 — 人机对战")
        self.root.geometry("760x680")
        self.root.minsize(680, 600)

        # 顶部标题 + 战绩
        top = ttk.Frame(self.root, padding=(10, 8))
        top.pack(fill="x")
        ttk.Label(top, text="资源攻防", font=("Helvetica", 16, "bold")).pack(side="left")
        self.stats_var = tk.StringVar(value="胜 0 / 负 0 / 平 0")
        ttk.Label(top, textvariable=self.stats_var,
                  font=("Helvetica", 11)).pack(side="right")

        # 状态栏
        status = ttk.LabelFrame(self.root, text="状态", padding=(10, 8))
        status.pack(fill="x", padx=10, pady=(0, 6))

        self.turn_var = tk.StringVar()
        self.user_res_var = tk.StringVar()
        self.ai_res_var = tk.StringVar()
        self.last_var = tk.StringVar(value="—")

        ttk.Label(status, textvariable=self.turn_var,
                  font=("Helvetica", 11, "bold")).pack(anchor="w")

        row = ttk.Frame(status); row.pack(anchor="w", pady=(4, 0))
        ttk.Label(row, text="你:").pack(side="left")
        ttk.Label(row, textvariable=self.user_res_var,
                  foreground="#1a7f37", font=("Helvetica", 11, "bold")
                  ).pack(side="left", padx=(2, 16))
        ttk.Label(row, text="机器:").pack(side="left")
        ttk.Label(row, textvariable=self.ai_res_var,
                  foreground="#b42318", font=("Helvetica", 11, "bold")
                  ).pack(side="left", padx=(2, 16))
        ttk.Label(row, text="上一回合:").pack(side="left")
        ttk.Label(row, textvariable=self.last_var).pack(side="left", padx=(2, 0))

        # 日志
        log_frame = ttk.LabelFrame(self.root, text="对局日志", padding=(6, 6))
        log_frame.pack(fill="both", expand=True, padx=10, pady=(0, 6))

        self.log = tk.Text(log_frame, height=12, wrap="word",
                           state="disabled", font=("Courier", 10))
        scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        self.log.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        self.log.tag_configure("head", font=("Courier", 10, "bold"))
        self.log.tag_configure("win",  foreground="#1a7f37")
        self.log.tag_configure("lose", foreground="#b42318")
        self.log.tag_configure("draw", foreground="#946200")
        self.log.tag_configure("info", foreground="#555")

        # 操作按钮
        ops = ttk.LabelFrame(self.root, text="你的操作", padding=(8, 8))
        ops.pack(fill="x", padx=10, pady=(0, 6))

        r1 = ttk.Frame(ops); r1.pack()
        for a in (RESOURCE, ATK1, ATK2, ATK3):
            b = ttk.Button(r1, text=button_text(a), width=12,
                           command=lambda aa=a: self.on_action(aa))
            b.pack(side="left", padx=3, pady=2)
            self.buttons[a] = b

        r2 = ttk.Frame(ops); r2.pack()
        for a in (DEF1, DEF2, DEF3, ALLDEF, SUICIDE):
            b = ttk.Button(r2, text=button_text(a), width=10,
                           command=lambda aa=a: self.on_action(aa))
            b.pack(side="left", padx=3, pady=2)
            self.buttons[a] = b

        # 底部
        bottom = ttk.Frame(self.root, padding=(10, 6))
        bottom.pack(fill="x")
        self.status_var = tk.StringVar(value="点击上方按钮出招")
        ttk.Label(bottom, textvariable=self.status_var).pack(side="left")
        ttk.Button(bottom, text="新游戏", command=self.new_game).pack(side="right")

    # ---------- 工具 ----------
    def log_write(self, text, tag=None):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n", tag)
        self.log.see("end")
        self.log.configure(state="disabled")

    # ---------- 游戏流程 ----------
    def new_game(self):
        self.r_user = 0
        self.r_ai = 0
        self.turn = 0
        self.history = []
        self.done = False
        self.status_var.set("点击上方按钮出招")

        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.log_write(f"新游戏。资源上限 {R_MAX}，最大回合 {MAX_TURNS}", "info")

        self.update_ui()

    def update_ui(self):
        self.turn_var.set(f"回合 {self.turn + 1} / {MAX_TURNS}")
        self.user_res_var.set(str(self.r_user))
        self.ai_res_var.set(str(self.r_ai))
        self.stats_var.set(f"胜 {self.stats['win']} / 负 {self.stats['lose']} "
                           f"/ 平 {self.stats['draw']}")
        if self.history:
            lu, la = self.history[-1]
            self.last_var.set(f"你[{ACTION_NAMES[lu]}] 机器[{ACTION_NAMES[la]}]")
        else:
            self.last_var.set("—")

        mask = legal_mask(self.r_user)
        for a, btn in self.buttons.items():
            btn.configure(state="normal" if (not self.done and mask[a]) else "disabled")

    def on_action(self, a_user):
        if self.done or not legal_mask(self.r_user)[a_user]:
            return

        # 机器决策（视角 perspective=2）
        obs_ai = encode(self.r_ai, self.r_user, self.turn, self.history,
                        MAX_TURNS, perspective=2)
        mask_ai = legal_mask(self.r_ai)
        a_ai, _, _ = net_action(self.agent.net, obs_ai, mask_ai, self.device,
                                deterministic=self.deterministic)

        outcome, nr_user, nr_ai = resolve(self.r_user, self.r_ai, a_user, a_ai)

        self.log_write(
            f"[回合 {self.turn + 1}] 你出 {ACTION_NAMES[a_user]}({self.r_user})  |  "
            f"机器出 {ACTION_NAMES[a_ai]}({self.r_ai})",
            "head",
        )
        probs = self.machine_probs(self.agent, obs_ai, mask_ai, self.device)
        top = probs.argmax()
        print("机器概率:", {ACTION_NAMES[i]: round(float(p), 3)
                            for i, p in enumerate(probs) if p > 0.05})

        self.history.append((a_user, a_ai))
        if len(self.history) > HIST_LEN:
            self.history = self.history[-HIST_LEN:]

        self.r_user, self.r_ai = nr_user, nr_ai
        self.turn += 1

        if outcome == WIN:
            self.log_write("→ 你赢了！", "win")
            self.end_game("win")
        elif outcome == LOSE:
            self.log_write("→ 你输了。", "lose")
            self.end_game("lose")
        elif outcome == DRAW:
            self.log_write("→ 平局。", "draw")
            self.end_game("draw")
        else:
            if self.turn >= MAX_TURNS:
                self.log_write(f"→ 达到最大回合 {MAX_TURNS}，判平局。", "draw")
                self.end_game("draw")
            else:
                self.log_write(f"→ 继续。你 {self.r_user} 资源，机器 {self.r_ai} 资源。",
                               "info")
                self.status_var.set("点击上方按钮出招")
                self.update_ui()

    def end_game(self, result):
        self.done = True
        self.stats[result] += 1
        self.update_ui()
        msg = {"win": "你赢了", "lose": "你输了", "draw": "平局"}[result]
        self.status_var.set(f"游戏结束：{msg}（共 {self.turn} 回合）")

    def machine_probs(self, agent, obs, mask, device):
        import torch
        x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        m = torch.as_tensor(mask, dtype=torch.bool, device=device).unsqueeze(0)
        with torch.no_grad():
            logits, _ = agent.net(x)
            logits = logits.masked_fill(~m, -1e9)
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        return probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/final.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--sample", action="store_true",
                        help="机器按概率采样；默认确定性 argmax")
    args = parser.parse_args()

    if not os.path.exists(args.ckpt):
        raise SystemExit(f"找不到模型: {args.ckpt}")

    agent, pool, cfg, extra = load_checkpoint(
        args.ckpt, device=args.device, load_opt=False, load_pool=False
    )
    agent.net.eval()
    print(f"loaded {args.ckpt}, device={args.device}")
    print(f"config: {cfg}")

    root = tk.Tk()
    GameGUI(root, agent, args.device, deterministic=not args.sample)
    root.mainloop()


if __name__ == "__main__":
    main()