## main.py
"""FedProx experiments restructured to run on top of the APPFL framework.

Local training uses APPFL's VanillaTrainer contract (deep-copy model,
load global weights, train, return state_dict).  Server aggregation
uses APPFL's FedAvgAggregator (weighted average of local state_dicts).

Usage:
    python main.py --experiment all
    python main.py --experiment figure1
    python main.py --experiment figure2
    python main.py --experiment figure3
    python main.py --experiment figure9_10
"""

import argparse, copy, os, sys, string, collections, json
from typing import Any, Dict, List, Optional, Tuple, NamedTuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from omegaconf import DictConfig, OmegaConf

# ── APPFL imports ──────────────────────────────────────────────────────────
_APPFL_SRC = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
if _APPFL_SRC not in sys.path:
    sys.path.insert(0, _APPFL_SRC)

from appfl.algorithm.trainer.base_trainer import BaseTrainer
from appfl.algorithm.aggregator.fedavg_aggregator import FedAvgAggregator

# ── Inline model definitions (from repo/models.py) ────────────────────────
class LogisticRegression(nn.Module):
    def __init__(self, input_dim=784, num_classes=10):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes)
    def forward(self, x):
        return self.linear(x)

class CharLSTM(nn.Module):
    def __init__(self, vocab_size=80, embedding_dim=8, hidden_dim=100,
                 num_classes=80, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)
    def forward(self, x):
        e = self.embedding(x)
        o, _ = self.lstm(e)
        return self.fc(o[:, -1, :])

class SentLSTM(nn.Module):
    def __init__(self, vocab_size=10000, embedding_dim=300, hidden_dim=256,
                 num_classes=2, num_layers=2, pretrained_embeddings=None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)
            self.embedding.weight.requires_grad = False
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)
    def forward(self, x):
        e = self.embedding(x)
        o, _ = self.lstm(e)
        return self.fc(o[:, -1, :])

def _create_model(cfg):
    dn = cfg["dataset_name"]; kw = {}
    if dn.startswith("synthetic"):
        return LogisticRegression(cfg.get("input_dim",60), cfg.get("num_classes",10))
    if dn in ("mnist","femnist"):
        return LogisticRegression(cfg.get("input_dim",784), cfg.get("num_classes",10))
    if dn == "shakespeare":
        return CharLSTM(cfg.get("vocab_size",80), cfg.get("embedding_dim",8),
                        cfg.get("hidden_dim",100), cfg.get("num_classes",80),
                        cfg.get("num_lstm_layers",2))
    if dn == "sent140":
        return SentLSTM(cfg.get("vocab_size",10000), cfg.get("embedding_dim",300),
                        cfg.get("hidden_dim",256), cfg.get("num_classes",2),
                        cfg.get("num_lstm_layers",2))
    raise ValueError(dn)

# ── Inline DeviceData (from repo/config.py) ────────────────────────────────
class DeviceData(NamedTuple):
    train_x: List[Any]; train_y: List[Any]
    test_x: List[Any]; test_y: List[Any]
    num_samples: List[int]; num_devices: int

# ── Inline data generation (from repo/data_utils.py, simplified) ───────────
def _split_tt(x, y, ratio=0.8, seed=0):
    n = len(x)
    if n == 0: return x, y, x[:0], y[:0]
    idx = np.random.RandomState(seed).permutation(n)
    nt = max(1, int(n * ratio))
    if n >= 2 and nt >= n: nt = n - 1
    return x[idx[:nt]], y[idx[:nt]], x[idx[nt:]], y[idx[nt:]]

def generate_synthetic(num_devices=30, alpha=0., beta=0., iid=False, seed=42):
    rng = np.random.RandomState(seed); d, C = 60, 10
    sig = np.sqrt(np.array([(j+1)**-1.2 for j in range(d)]))
    wt = np.array([(k+1)**-1. for k in range(num_devices)])
    np.random.RandomState(seed).shuffle(wt); wt /= wt.sum()
    sc = np.maximum(np.round(wt*6000).astype(int), 10).tolist()
    tx,ty,vx,vy,ns = [],[],[],[],[]
    if iid:
        W = rng.normal(0,1,(C,d)); b = rng.normal(0,1,(C,))
        for k in range(num_devices):
            xk = rng.randn(sc[k], d)*sig
            yk = np.argmax(xk@W.T+b, 1)
            a,b2,c,d2 = _split_tt(torch.FloatTensor(xk), torch.LongTensor(yk), seed=seed+k+200)
            tx.append(a); ty.append(b2); vx.append(c); vy.append(d2); ns.append(len(a))
    else:
        for k in range(num_devices):
            uk = rng.normal(0, alpha) if alpha > 0 else 0.
            Wk = rng.normal(uk, 1, (C,d)); bk = rng.normal(uk, 1, (C,))
            Bk = rng.normal(0, beta) if beta > 0 else 0.
            vk = rng.normal(Bk, 1, (d,))
            xk = rng.randn(sc[k], d)*sig + vk
            yk = np.argmax(xk@Wk.T+bk, 1)
            a,b2,c,d2 = _split_tt(torch.FloatTensor(xk), torch.LongTensor(yk), seed=seed+k+200)
            tx.append(a); ty.append(b2); vx.append(c); vy.append(d2); ns.append(len(a))
    return DeviceData(tx,ty,vx,vy,ns,num_devices)

def _power_law(nd, total, seed, mn=5):
    w = np.array([(k+1)**-1. for k in range(nd)])
    np.random.RandomState(seed).shuffle(w); w /= w.sum()
    c = np.maximum(np.round(w*total).astype(int), mn)
    diff = total - c.sum()
    idx = np.argsort(-c)
    for i in range(abs(diff)):
        if diff > 0: c[idx[i%nd]] += 1
        elif c[idx[i%nd]] > mn: c[idx[i%nd]] -= 1
    return c.tolist()

def _partition_by_class(dx, dy, nd, cpd, tc, seed, tt=None):
    rng = np.random.RandomState(seed)
    ci = {c: np.where(dy.numpy()==c)[0] for c in range(tc)}
    for c in ci: rng.shuffle(ci[c])
    dc = [sorted(rng.choice(tc, cpd, replace=False).tolist()) for _ in range(nd)]
    sc = _power_law(nd, tt or len(dx), seed+1, 2)
    cp = {c:0 for c in range(tc)}
    tx,ty,vx,vy,ns = [],[],[],[],[]
    for k in range(nd):
        nk = sc[k]; ac = dc[k]; na = len(ac)
        pcc = max(1, nk//na); di = []
        for c in ac:
            av = ci[c]; p = cp[c]
            if p >= len(av): rng.shuffle(ci[c]); cp[c] = 0; p = 0
            ep = min(p+pcc, len(av)); di.extend(av[p:ep].tolist()); cp[c] = ep
        while len(di) < nk:
            c = ac[rng.randint(na)]; av = ci[c]; p = cp[c]
            if p >= len(av): rng.shuffle(ci[c]); cp[c] = 0; p = 0
            di.append(av[p]); cp[c] = p+1
        di = di[:nk]
        a,b,c2,d2 = _split_tt(dx[di], dy[di], seed=seed+k+100)
        tx.append(a); ty.append(b); vx.append(c2); vy.append(d2); ns.append(len(a))
    return DeviceData(tx,ty,vx,vy,ns,nd)

def load_mnist(nd=1000, seed=42):
    import torchvision
    tr = torchvision.datasets.MNIST("./data", True, download=True)
    te = torchvision.datasets.MNIST("./data", False, download=True)
    ax = torch.cat([tr.data.float(), te.data.float()]).reshape(-1,784)/255.
    ay = torch.cat([tr.targets, te.targets]).long()
    return _partition_by_class(ax, ay, nd, 2, 10, seed, min(69035,len(ax)))

def load_femnist(nd=200, seed=42):
    import torchvision
    try:
        tr = torchvision.datasets.EMNIST("./data","byclass",True,download=True)
        te = torchvision.datasets.EMNIST("./data","byclass",False,download=True)
    except:
        tr = torchvision.datasets.EMNIST("./data","letters",True,download=True)
        te = torchvision.datasets.EMNIST("./data","letters",False,download=True)
    ax = torch.cat([tr.data.float(), te.data.float()]).reshape(-1,784)/255.
    ay = torch.cat([tr.targets, te.targets])
    ml = ay.max().item()
    tc = list(range(36,46)) if ml>=36 else list(range(1,11))
    m = torch.zeros(len(ay),dtype=torch.bool)
    for c in tc: m |= ay==c
    ax, ay = ax[m], ay[m]
    lm = {o:n for n,o in enumerate(sorted(tc))}
    r = torch.zeros_like(ay)
    for o,n in lm.items(): r[ay==o] = n
    ay = r.long()
    return _partition_by_class(ax, ay, nd, 5, 10, seed, min(18345,len(ax)))

# ── Thin Dataset wrapper for APPFL compatibility ──────────────────────────
class _DS(Dataset):
    def __init__(self, x, y): self.x, self.y = x, y
    def __len__(self): return len(self.x)
    def __getitem__(self, i): return self.x[i], self.y[i]

# ── APPFL-based FedProx trainer (extends BaseTrainer) ─────────────────────
class FedProxTrainer(BaseTrainer):
    """Local trainer following APPFL BaseTrainer contract with FedProx
    proximal term: min F_k(w) + (mu/2)||w - w^t||^2."""

    def __init__(self, model, loss_fn, train_dataset, train_configs, **kw):
        super().__init__(model=model, loss_fn=loss_fn,
                         train_dataset=train_dataset,
                         train_configs=train_configs, **kw)
        self.mu = float(train_configs.get("mu", 0.0))
        self.lr = float(train_configs.get("lr", 0.01))
        self.bs = int(train_configs.get("batch_size", 10))
        self.epochs = int(train_configs.get("num_local_epochs", 20))

    def train(self, **kwargs):
        if "local_steps" in kwargs:
            self.epochs = kwargs["local_steps"]
        gw = {k: v.clone().detach() for k, v in self.model.state_dict().items()}
        self.model.train()
        ds = self.train_dataset
        nk = len(ds)
        if nk == 0:
            self.model_state = copy.deepcopy(self.model.state_dict())
            return
        seed = kwargs.get("seed", 0)
        rng = np.random.RandomState(seed)
        for _ in range(self.epochs):
            idx = rng.permutation(nk)
            nb = max(1, (nk + self.bs - 1) // self.bs)
            for b in range(nb):
                s, e = b * self.bs, min((b + 1) * self.bs, nk)
                if s >= nk: break
                bx, by = [], []
                for j in range(s, e):
                    x, y = ds[idx[j]]
                    bx.append(x.unsqueeze(0)); by.append(torch.tensor(y).unsqueeze(0) if not isinstance(y, torch.Tensor) else y.unsqueeze(0))
                bx = torch.cat(bx); by = torch.cat(by)
                out = self.model(bx)
                loss = self.loss_fn(out, by)
                self.model.zero_grad()
                loss.backward()
                with torch.no_grad():
                    for nm, p in self.model.named_parameters():
                        if p.grad is None: continue
                        g = p.grad
                        if self.mu > 0. and nm in gw:
                            g = g + self.mu * (p.data - gw[nm])
                        p.data.sub_(self.lr * g)
        self.model_state = copy.deepcopy(self.model.state_dict())

    def get_parameters(self):
        if not hasattr(self, "model_state"):
            self.model_state = copy.deepcopy(self.model.state_dict())
        return self.model_state

# ── Evaluator (from repo/evaluation.py, inlined) ──────────────────────────
class Evaluator:
    def __init__(self, model, dd, cfg):
        self.model = model; self.dd = dd
        ts = max(sum(dd.num_samples), 1)
        self.dw = [n/ts for n in dd.num_samples]
        self.loss_fn = nn.CrossEntropyLoss(reduction="mean")

    def compute_global_train_loss(self, w):
        self.model.load_state_dict(w); self.model.eval(); tl = 0.
        with torch.no_grad():
            for k in range(self.dd.num_devices):
                if self.dd.num_samples[k] == 0: continue
                tl += self.dw[k] * self.loss_fn(self.model(self.dd.train_x[k]), self.dd.train_y[k]).item()
        return tl

    def compute_global_test_accuracy(self, w):
        self.model.load_state_dict(w); self.model.eval(); tc, tt = 0, 0
        with torch.no_grad():
            for k in range(self.dd.num_devices):
                yk = self.dd.test_y[k]
                if len(yk)==0: continue
                tc += (self.model(self.dd.test_x[k]).argmax(1)==yk).sum().item()
                tt += len(yk)
        return tc/tt if tt else 0.

    def compute_dissimilarity(self, w):
        grads = []
        for k in range(self.dd.num_devices):
            wc = copy.deepcopy(w); self.model.load_state_dict(wc); self.model.train()
            self.model.zero_grad()
            if self.dd.num_samples[k]==0 or len(self.dd.train_x[k])==0:
                grads.append(torch.zeros(sum(p.numel() for p in self.model.parameters())))
                continue
            self.loss_fn(self.model(self.dd.train_x[k]), self.dd.train_y[k]).backward()
            g = torch.cat([p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p.data).reshape(-1) for p in self.model.parameters()])
            grads.append(g.clone())
        gg = sum(self.dw[k]*grads[k] for k in range(self.dd.num_devices))
        return sum(self.dw[k]*torch.sum((grads[k]-gg)**2).item() for k in range(self.dd.num_devices))

# ── Plotting (minimal inline from repo/plot_utils.py) ─────────────────────
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

def _plot_lines(results, ylabel, title, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(6,4))
    for mk, vals in results.items():
        if vals: ax.plot(range(len(vals)), vals, label=mk, linewidth=1.5)
    ax.set_xlabel("# Rounds"); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.legend(fontsize=8); plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)

# ── Config / constants ─────────────────────────────────────────────────────
_SEED = 42
_LR = {"synthetic_iid":.01,"synthetic_0_0":.01,"synthetic_0.5_0.5":.01,
       "synthetic_1_1":.01,"mnist":.03,"femnist":.003,"shakespeare":.8,"sent140":.3}
_BMU = {"synthetic_iid":0.,"synthetic_0_0":1.,"synthetic_0.5_0.5":1.,
        "synthetic_1_1":1.,"mnist":1.,"femnist":1.,"shakespeare":.001,"sent140":.01}
_SP = {"synthetic_iid":{"alpha":0.,"beta":0.,"iid":True},
       "synthetic_0_0":{"alpha":0.,"beta":0.,"iid":False},
       "synthetic_0.5_0.5":{"alpha":.5,"beta":.5,"iid":False},
       "synthetic_1_1":{"alpha":1.,"beta":1.,"iid":False}}
_DCFG = {
    "synthetic_iid":   {"num_devices":30,"input_dim":60,"num_classes":10,"num_rounds":200,"local_epochs":20},
    "synthetic_0_0":   {"num_devices":30,"input_dim":60,"num_classes":10,"num_rounds":200,"local_epochs":20},
    "synthetic_0.5_0.5":{"num_devices":30,"input_dim":60,"num_classes":10,"num_rounds":200,"local_epochs":20},
    "synthetic_1_1":   {"num_devices":30,"input_dim":60,"num_classes":10,"num_rounds":200,"local_epochs":20},
    "mnist":           {"num_devices":1000,"input_dim":784,"num_classes":10,"num_rounds":200,"local_epochs":20},
    "femnist":         {"num_devices":200,"input_dim":784,"num_classes":10,"num_rounds":200,"local_epochs":20},
}
_F1D = ["synthetic_1_1","mnist","femnist"]
_F2D = ["synthetic_iid","synthetic_0_0","synthetic_0.5_0.5","synthetic_1_1"]
_SFS = [0.0, 0.5, 0.9]
_OUT = "figures"

def _bcfg(dk, method, mu, sf, le=None):
    c = dict(_DCFG.get(dk, {}))
    c["dataset_name"] = dk; c["method"] = method; c["mu"] = mu
    c["straggler_frac"] = sf; c["seed"] = _SEED; c["num_selected"] = 10
    c["batch_size"] = 10
    if dk in _LR: c["learning_rate"] = _LR[dk]
    if dk in _SP: c.update(_SP[dk])
    if le is not None: c["local_epochs"] = le
    return c

def _load_data(c):
    dn = c["dataset_name"]; s = c.get("seed", _SEED)
    if dn.startswith("synthetic"):
        return generate_synthetic(c.get("num_devices",30),
               float(c.get("alpha",0)),float(c.get("beta",0)),bool(c.get("iid",False)),s)
    if dn == "mnist": return load_mnist(c.get("num_devices",1000), s)
    if dn == "femnist": return load_femnist(c.get("num_devices",200), s)
    raise ValueError(dn)

# ── Device selection & straggler helpers ──────────────────────────────────
def _sel(ns, nd, rs):
    return sorted(np.random.RandomState(rs).choice(nd, min(ns,nd), replace=False).tolist())

def _ale(sel, E, sf, rs):
    rng = np.random.RandomState(rs+1000); n = len(sel); ns_ = int(n*sf)
    el, isl = [E]*n, [False]*n
    if ns_ > 0:
        for i in rng.choice(n, ns_, replace=False):
            el[i] = int(rng.randint(1, max(E,2))); isl[i] = True
    return el, isl

# ── Core APPFL-backed experiment runner ───────────────────────────────────
def run_experiment(cfg, dd=None):
    sd = cfg.get("seed", _SEED)
    torch.manual_seed(sd); np.random.seed(sd)
    if dd is None: dd = _load_data(cfg)
    gm = _create_model(cfg)
    ev = Evaluator(gm, dd, cfg)

    # Build per-client APPFL trainers and datasets
    loss_fn = nn.CrossEntropyLoss(reduction="mean")
    client_datasets = [_DS(dd.train_x[k], dd.train_y[k]) for k in range(dd.num_devices)]

    # APPFL FedAvgAggregator for server-side weighted averaging
    agg_cfg = OmegaConf.create({"client_weights_mode": "sample_size", "optimize_memory": False})
    aggregator = FedAvgAggregator(model=copy.deepcopy(gm), aggregator_configs=agg_cfg)

    nr = int(cfg.get("num_rounds", 200))
    ns = int(cfg.get("num_selected", 10))
    le = int(cfg.get("local_epochs", 20))
    lr = float(cfg.get("learning_rate", .01))
    bs = int(cfg.get("batch_size", 10))
    mu = float(cfg.get("mu", 0.))
    mth = cfg.get("method", "fedprox")
    sf = float(cfg.get("straggler_frac", 0.))
    hist = []

    for rt in range(nr):
        sel = _sel(ns, dd.num_devices, sd + rt)
        el, isl = _ale(sel, le, sf, sd + rt)
        gw = copy.deepcopy(gm.state_dict())

        # -- Local training via APPFL FedProxTrainer --
        local_models: Dict[int, Dict] = {}
        sample_sizes: Dict[int, int] = {}
        for i, dk in enumerate(sel):
            if mth == "fedavg" and isl[i]:
                continue
            tcfg = OmegaConf.create({
                "mu": mu if mth == "fedprox" else 0.,
                "lr": lr, "batch_size": bs,
                "num_local_epochs": el[i],
                "mode": "epoch",
            })
            trainer = FedProxTrainer(
                model=copy.deepcopy(gm),
                loss_fn=loss_fn,
                train_dataset=client_datasets[dk],
                train_configs=tcfg,
            )
            trainer.load_parameters(copy.deepcopy(gw))
            trainer.train(seed=sd + rt * (dd.num_devices + 1) + dk)
            local_models[dk] = trainer.get_parameters()
            sample_sizes[dk] = dd.num_samples[dk]

        # -- Server aggregation via APPFL FedAvgAggregator --
        if local_models:
            aggregator.client_sample_size = sample_sizes
            agg_state = aggregator.aggregate(local_models)
            gm.load_state_dict(agg_state)
        else:
            agg_state = gw

        tl = ev.compute_global_train_loss(agg_state)
        ta = ev.compute_global_test_accuracy(agg_state)
        di = ev.compute_dissimilarity(agg_state)
        hist.append({"round": rt, "train_loss": tl, "test_accuracy": ta,
                      "dissimilarity": di, "mu": mu})

        if (rt + 1) % 10 == 0 or rt == 0:
            print(f"Round {rt+1}/{nr} | Loss: {tl:.4f} | Acc: {ta:.4f} | mu: {mu:.4f}")

    m = {"train_loss": [h["train_loss"] for h in hist],
         "test_accuracy": [h["test_accuracy"] for h in hist],
         "dissimilarity": [h["dissimilarity"] for h in hist]}
    return {"history": hist, "metrics": m, "config": cfg}

# ── Figure helpers ─────────────────────────────────────────────────────────
def run_figure1(od=_OUT):
    ms = [("fedavg","fedavg","zero"),("fedprox_mu0","fedprox","zero"),
          ("fedprox_mu_best","fedprox","best")]
    for dk in _F1D:
        dd = _load_data(_bcfg(dk,"fedavg",0,0))
        for sf in _SFS:
            res = {}
            for rk,tm,msc in ms:
                mv = 0. if msc == "zero" else _BMU.get(dk, 0.)
                res[rk] = run_experiment(_bcfg(dk,tm,mv,sf), dd)["metrics"]["train_loss"]
            _plot_lines(res, "Training Loss", f"{dk} sf={sf}", os.path.join(od, f"fig1_{dk}_sf{int(sf*100)}.png"))

def run_figure2(od=_OUT):
    for dk in _F2D:
        dd = _load_data(_bcfg(dk,"fedprox",0,0))
        res = {}
        res["fedavg"] = run_experiment(_bcfg(dk,"fedprox",0,0), dd)["metrics"]["train_loss"]
        res["fedprox"] = run_experiment(_bcfg(dk,"fedprox",1.,0), dd)["metrics"]["train_loss"]
        _plot_lines(res, "Training Loss", dk, os.path.join(od, f"fig2_{dk}.png"))

def run_figure3(od=_OUT):
    for dk in _F2D:
        dd = _load_data(_bcfg(dk,"fedprox",0,0))
        res = {}
        res["fedavg"] = run_experiment(_bcfg(dk,"fedprox",0,0), dd)["metrics"]["train_loss"]
        bm = _BMU.get(dk, 0.)
        res["fedprox_best"] = run_experiment(_bcfg(dk,"fedprox",bm,0), dd)["metrics"]["train_loss"]
        _plot_lines(res, "Training Loss", f"{dk} (adaptive mu)", os.path.join(od, f"fig3_{dk}.png"))

def run_figure9_10(od=_OUT):
    ms = [("fedavg","fedavg","zero"),("fedprox_mu0","fedprox","zero"),
          ("fedprox_mu_best","fedprox","best")]
    for dk in _F1D:
        dd = _load_data(_bcfg(dk,"fedavg",0,0,1))
        for sf in _SFS:
            res = {}
            for rk,tm,msc in ms:
                mv = 0. if msc == "zero" else _BMU.get(dk, 0.)
                res[rk] = run_experiment(_bcfg(dk,tm,mv,sf,1), dd)["metrics"]["train_loss"]
            _plot_lines(res, "Training Loss", f"{dk} E=1 sf={sf}", os.path.join(od, f"fig9_{dk}_sf{int(sf*100)}.png"))

# ── CLI ────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", default="all",
                   choices=["all","figure1","figure2","figure3","figure9_10"])
    p.add_argument("--output_dir", default=_OUT)
    a = p.parse_args(); os.makedirs(a.output_dir, exist_ok=True)
    if a.experiment in ("all","figure1"): run_figure1(a.output_dir)
    if a.experiment in ("all","figure2"): run_figure2(a.output_dir)
    if a.experiment in ("all","figure3"): run_figure3(a.output_dir)
    if a.experiment in ("all","figure9_10"): run_figure9_10(a.output_dir)

if __name__ == "__main__":
    main()
