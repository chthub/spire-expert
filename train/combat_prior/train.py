"""训练战斗 MCTS 出牌先验：上游推演网络同款的分解 softmax，拟合 CombatSolver 的动作。

网络结构与权重格式和上游 ``sts2_mcts::rollout_net::RolloutNet`` 相同（``sts2-pycli/python/ppo/rollout_learn.py``
的 ``_playout_net``），输出的 JSON 可直接给 ``STS2_RUNAI_PRIOR_NET``（先验）或 ``STS2_ROLLOUT_NET``（推演）::

    q(s)     = W2 · relu(W1 · s + b1) + b2
    logit(a) = q(s) · (E[key(a)] + P · x(a)) + bias[key(a)] + w · x(a)

数据来自 ``scripts/combat_prior_dataset.py``（每角色一个 npz）。按种子划分：种子 % 5 == 0 为验证集；
种子 0—19 不可能出现在数据里（构建时已拒绝，这里再断言一次）。损失为“CS 动作及其同牌同目标副本”的
概率之和的负对数。验证集报告 top-1／top-3 命中率，并对照均匀先验、上游启发式出牌顺序（动作特征 21）、
上游推演网络，以及铁甲的上游真人先验（v1 网络，取 v5 特征的前 32／24 维）。

运行（torch 在 train/sft 环境）::

    uv run --project train/sft --locked python -m train.combat_prior.train --data data/combat_prior/dataset_v5 \\
        --out outputs/combat_prior/v5 --device cuda:0
"""
from __future__ import annotations

from release_config import path as release_path

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

UPSTREAM = release_path('TRAIN_THIRD_PARTY_SPIRE_MENTOR_STS2_RS_DATA', 'third_party/spire-mentor/sts2-rs/data')
HEUR_FEATURE = 21
V1_DIMS = (32, 24)


def load(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    z = np.load(path)
    data = {k: z[k] for k in z.files}
    meta = json.loads(path.with_suffix(".vocab.json").read_text(encoding="utf-8"))
    if (data["seed"] < 20).any():
        raise AssertionError("评测保留种子 0—19 混入先验训练数据")
    return data, meta


def pad(data: dict[str, np.ndarray], idx: np.ndarray, max_a: int) -> dict[str, np.ndarray]:
    """把决策 idx 的变长动作表补齐成 [B, A, ...]。"""
    b = len(idx)
    xdim = data["X"].shape[1]
    X = np.zeros((b, max_a, xdim), np.float32)
    K = np.zeros((b, max_a), np.int64)
    Y = np.zeros((b, max_a), np.float32)
    M = np.zeros((b, max_a), bool)
    for r, i in enumerate(idx):
        s, n = int(data["starts"][i]), min(int(data["n_act"][i]), max_a)
        X[r, :n] = data["X"][s:s + n]
        K[r, :n] = data["K"][s:s + n]
        Y[r, :n] = data["Y"][s:s + n]
        M[r, :n] = True
    return {"S": data["S"][idx], "X": X, "K": K, "Y": Y, "M": M}


def build_net(torch: Any, state_dim: int, action_dim: int, hidden: int, emb_dim: int, n_keys: int) -> Any:
    class PriorNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.state_dim, self.action_dim, self.hidden, self.emb_dim = state_dim, action_dim, hidden, emb_dim
            self.mlp = torch.nn.Sequential(torch.nn.Linear(state_dim, hidden), torch.nn.ReLU(),
                                           torch.nn.Linear(hidden, emb_dim))
            self.emb = torch.nn.Embedding(n_keys, emb_dim)
            self.bias = torch.nn.Embedding(n_keys, 1)
            self.proj = torch.nn.Linear(action_dim, emb_dim, bias=False)
            self.lin = torch.nn.Linear(action_dim, 1, bias=False)

        def forward(self, S: Any, X: Any, K: Any, M: Any) -> Any:
            q = self.mlp(S)
            k = self.emb(K) + self.proj(X)
            z = (k * q[:, None, :]).sum(-1) + self.bias(K)[..., 0] + self.lin(X)[..., 0]
            return z.masked_fill(~M, -1e9)

        def to_json(self, keys: list[str], version: int, meta: dict[str, Any]) -> dict[str, Any]:
            def w(t: Any) -> Any:
                return t.detach().cpu().numpy().astype(float).round(6).tolist()

            return {"feature_version": version, "state_dim": self.state_dim, "action_dim": self.action_dim,
                    "hidden": self.hidden, "emb_dim": self.emb_dim, "temperature": 1.0, "no_early_end_turn": False,
                    "keys": keys, "w1": w(self.mlp[0].weight), "b1": w(self.mlp[0].bias), "w2": w(self.mlp[2].weight),
                    "b2": w(self.mlp[2].bias), "emb": w(self.emb.weight), "bias": w(self.bias.weight[:, 0]),
                    "proj": w(self.proj.weight), "lin": w(self.lin.weight[0]), "meta": meta}

    return PriorNet()


def json_logits(net: dict[str, Any], batch: dict[str, np.ndarray], keys: list[str]) -> np.ndarray:
    """用一个上游格式的 JSON 网络（如真人先验、推演网络）在 numpy 里算 logits（按其特征维数截取）。"""
    sd, ad = net["state_dim"], net["action_dim"]
    row = {k: i for i, k in enumerate(net["keys"])}
    remap = np.array([row.get(k, 0) for k in keys], np.int64)
    w1, b1 = np.asarray(net["w1"], np.float32), np.asarray(net["b1"], np.float32)
    w2, b2 = np.asarray(net["w2"], np.float32), np.asarray(net["b2"], np.float32)
    emb, bias = np.asarray(net["emb"], np.float32), np.asarray(net["bias"], np.float32)
    proj, lin = np.asarray(net["proj"], np.float32), np.asarray(net["lin"], np.float32)
    S, X = batch["S"][:, :sd], batch["X"][:, :, :ad]
    q = np.maximum(S @ w1.T + b1, 0) @ w2.T + b2
    K = remap[batch["K"]]
    k = emb[K] + X @ proj.T
    z = (k * q[:, None, :]).sum(-1) + bias[K] + X @ lin
    return np.where(batch["M"], z, -1e9)


def scores(logits: np.ndarray, batch: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, float]:
    """top-1／top-3 命中率（同分随机打破）与 CS 动作的平均概率。"""
    noise = rng.random(logits.shape) * 1e-6
    order = np.argsort(-(logits + noise), axis=1)
    Y, M = batch["Y"], batch["M"]
    hit1 = Y[np.arange(len(Y)), order[:, 0]] > 0
    top3 = np.zeros(len(Y), bool)
    for c in range(3):
        top3 |= (Y[np.arange(len(Y)), order[:, c]] > 0) & M[np.arange(len(Y)), order[:, c]]
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z) * M
    p /= p.sum(1, keepdims=True)
    return {"top1": float(hit1.mean()), "top3": float(top3.mean()), "p_cs": float((p * Y).sum(1).mean()),
            "nll": float(-np.log(np.clip((p * Y).sum(1), 1e-9, None)).mean())}


def uniform_scores(batch: dict[str, np.ndarray]) -> dict[str, float]:
    n = batch["M"].sum(1)
    good = batch["Y"].sum(1)
    top1 = good / n
    top3 = np.array([1 - math.comb(int(a - g), min(3, int(a))) / math.comb(int(a), min(3, int(a)))
                     for a, g in zip(n, good)])
    return {"top1": float(top1.mean()), "top3": float(top3.mean()), "p_cs": float(top1.mean()),
            "nll": float(-np.log(top1).mean())}


def train_character(character: str, args: argparse.Namespace) -> dict[str, Any]:
    import torch

    data, meta = load(args.data / f"{character}.npz")
    keys, version = meta["keys"], int(meta["feature_version"])
    if args.feature_version == 1 and version == 5:
        # v5 的前 32／24 维就是 v1 特征（上游 rollout_net 模块文档：v4／v5 在 v1 之后追加）
        data["S"], data["X"], version = data["S"][:, :V1_DIMS[0]], data["X"][:, :V1_DIMS[1]], 1
    n = len(data["n_act"])
    val = data["seed"] % 5 == 0
    tr_idx, va_idx = np.nonzero(~val)[0], np.nonzero(val)[0]
    max_a = int(data["n_act"].max())
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    init = None
    if args.init == "playout":
        # 从上游该角色的推演网络（v1、隐层 64、嵌入 32）起步微调：词表取并集，v5 多出的输入列补零
        init = json.loads((UPSTREAM / f"rollout_nets/{character.lower()}.json").read_text())
        old_keys = list(init["keys"])
        extra = [k for k in keys if k not in set(old_keys)]
        remap = {k: i for i, k in enumerate(old_keys + extra)}
        data["K"] = np.array([remap[keys[i]] for i in data["K"]], np.int64)
        keys = old_keys + extra
    net = build_net(torch, data["S"].shape[1], data["X"].shape[1], args.hidden, args.emb_dim, len(keys)).to(device)
    if init is not None:
        assert (init["hidden"], init["emb_dim"]) == (args.hidden, args.emb_dim)
        sd, ad, rows = init["state_dim"], init["action_dim"], len(init["keys"])
        with torch.no_grad():
            def t(a: Any) -> Any:
                return torch.as_tensor(np.asarray(a, np.float32), device=device)

            net.mlp[0].weight.zero_()
            net.mlp[0].weight[:, :sd] = t(init["w1"])
            net.mlp[0].bias.copy_(t(init["b1"]))
            net.mlp[2].weight.copy_(t(init["w2"]))
            net.mlp[2].bias.copy_(t(init["b2"]))
            net.emb.weight[:rows] = t(init["emb"])
            net.emb.weight[rows:] = t(init["emb"])[0]
            net.bias.weight[:rows, 0] = t(init["bias"])
            net.bias.weight[rows:, 0] = t(init["bias"])[0]
            net.proj.weight.zero_()
            net.proj.weight[:, :ad] = t(init["proj"])
            net.lin.weight.zero_()
            net.lin.weight[0, :ad] = t(init["lin"])
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    tr, va = pad(data, tr_idx, max_a), pad(data, va_idx, max_a)

    def tensors(b: dict[str, np.ndarray], sel: np.ndarray | slice) -> tuple[Any, ...]:
        return (torch.as_tensor(b["S"][sel], device=device), torch.as_tensor(b["X"][sel], device=device),
                torch.as_tensor(b["K"][sel], device=device), torch.as_tensor(b["M"][sel], device=device),
                torch.as_tensor(b["Y"][sel], device=device))

    def loss_of(S: Any, X: Any, K: Any, M: Any, Y: Any) -> Any:
        logp = torch.log_softmax(net(S, X, K, M), -1)
        return -torch.logsumexp(logp.masked_fill(Y <= 0, -1e9), -1).mean()

    va_t = tensors(va, slice(None))
    best, best_state, bad, history = math.inf, None, 0, []
    rng = np.random.default_rng(args.seed)
    started = time.monotonic()
    for epoch in range(args.epochs):
        net.train()
        perm = rng.permutation(len(tr_idx))
        for i in range(0, len(perm), args.batch):
            sel = perm[i:i + args.batch]
            loss = loss_of(*tensors(tr, sel))
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(loss_of(*va_t))
        history.append({"epoch": epoch, "val_nll": vl})
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        logits = net(*va_t[:4]).cpu().numpy()
    report: dict[str, Any] = {"character": character, "decisions": int(n), "train": len(tr_idx),
                              "val": len(va_idx), "train_fights": len(np.unique(data["fight"][tr_idx])),
                              "val_fights": len(np.unique(data["fight"][va_idx])), "keys": len(keys),
                              "epochs": len(history), "best_val_nll": best, "seconds": round(time.monotonic() - started, 1)}
    groups = {"all": np.ones(len(va_idx), bool)}
    for name, code in (("monster", 0), ("elite", 1), ("boss", 2)):
        groups[name] = data["room"][va_idx] == code
    upstream = {"playout_net": json.loads((UPSTREAM / f"rollout_nets/{character.lower()}.json").read_text())}
    if character == "Ironclad":
        upstream["human_prior"] = json.loads((UPSTREAM / "prior_nets/ironclad.json").read_text())
    report["metrics"] = {}
    for name, mask in groups.items():
        if not mask.any():
            continue
        sub = {k: v[mask] for k, v in va.items()}
        heur = np.where(sub["M"], sub["X"][:, :, HEUR_FEATURE], -1e9)
        row = {"n": int(mask.sum()), "cs_prior": scores(logits[mask], sub, rng), "uniform": uniform_scores(sub),
               "heuristic": scores(heur, sub, rng)}
        for label, upstream_net in upstream.items():
            row[label] = scores(json_logits(upstream_net, sub, keys), sub, rng)
        report["metrics"][name] = row
    args.out.mkdir(parents=True, exist_ok=True)
    payload = net.to_json(keys, version, {"trained_on": "CombatSolver routes (NOSL exception: MCTS prior only)",
                                          "data": str(args.data), "val_rule": "seed % 5 == 0"})
    (args.out / f"{character.lower()}.json").write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=release_path('TRAIN_DATA_COMBAT_PRIOR_DATASET_V5', 'data/combat_prior/dataset_v5'))
    parser.add_argument("--out", type=Path, default=release_path('TRAIN_OUTPUTS_COMBAT_PRIOR_V5', 'outputs/combat_prior/v5'))
    parser.add_argument("--characters", default="Ironclad,Silent,Defect,Regent,Necrobinder")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--emb-dim", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--init", choices=("none", "playout"), default="none",
                        help="playout＝从上游该角色推演网络的权重起步微调")
    parser.add_argument("--feature-version", type=int, choices=(1, 5), default=5,
                        help="1＝只用 v5 数据的前 32／24 维（上游先验与推演网络的 v1 特征）")
    args = parser.parse_args(argv)
    reports = [train_character(c, args) for c in args.characters.split(",") if (args.data / f"{c}.npz").exists()]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(reports, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in reports:
        m = r["metrics"]["all"]
        print(r["character"], r["train"], r["val"], {k: (round(v["top1"], 3), round(v["top3"], 3)) for k, v in m.items()
                                                    if isinstance(v, dict)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
