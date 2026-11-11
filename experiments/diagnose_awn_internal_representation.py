"""
AWN internal-representation diagnostic for the 2026-11-08 real-RF candidates.

Question: with the fixed AWN checkpoint, how are real-RF candidate windows, noise-only control windows
and a RadioML reference subset distributed across AWN's internal representations, and at which stage
does candidate / noise-only separation shrink?

Diagnostic only. No attack, no defense, no retraining / fine-tuning / domain-adaptation training, no
architecture or checkpoint change, no fabricated label, no modulation identity claim. AWN forward() is
not modified: representations are read with PyTorch forward hooks / forward pre-hooks that detach and
clone each tensor to CPU and return None (the tensor seen by the next module is untouched). A
hook / no-hook logit parity gate runs before any analysis.

Inputs (all reused, read-only):
  * real-RF candidate windows: 1436 deterministic segments from the four-attack run's segment_manifest.csv
  * noise-only control: the same 94 fixed-reference windows used by the previous two rounds
  * RadioML 2016.10a: 11 modulations x SNR {-20,-6,6,18} x indices 0..49 (fit = 0..24, held-out = 25..49)
  * preprocessing policy: radioml-native for everything (no rescaling)
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as _dt
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PREV_DIR = REPO_ROOT / "results" / "meeting_20261110" / "iss_awn"
ATTACK_RUN_DIR = REPO_ROOT / "results" / "iss_real_rf_four_attacks_20261110_104429"
DA_RUN_DIR = REPO_ROOT / "results" / "iss_real_rf_domain_alignment_20261110_112958"
SR_RUN_DIR = REPO_ROOT / "results" / "iss_symbol_rate_sps_alignment_20261110_122436"
RADIOML_PATH = REPO_ROOT / "data" / "RML2016.10a_dict.pkl"
EXPECTED_RADIOML_SHA256 = "b29ccc25b00d0718cd3b70ffa9158662ec83f6d9b63ffd845c7bcbe3b3096e8c"
EXPECTED_CHECKPOINT_SHA256 = "8af0458f2570c465b5bb0ebad00817944f8171d888cd7cff1324ecb258820695"
PROTECTED_SCRIPTS = ("run_iss_real_rf_awn.py", "run_iss_real_rf_four_attacks.py",
                     "diagnose_real_rf_awn_domain_alignment.py", "diagnose_iss_symbol_rate_sps_alignment.py")
EXPECTED_SR_SCRIPT_SHA256 = "0d3d92119d696458c243a12bff114910a724ca38f6cccd94d188ddadee4e430c"
SCENARIOS = ("drift_candidate", "burst_candidate")
SC_SHORT = {"drift_candidate": "drift", "burst_candidate": "burst"}
RADIOML_SNRS = (-20, -6, 6, 18)
RADIOML_FIT_IDX = tuple(range(0, 25))
RADIOML_HOLDOUT_IDX = tuple(range(25, 50))
POLICY = "radioml-native"
N_PERM = 199
PERM_SEED = 20261110
PROBE_FOLDS = 5
PROBE_L2 = 1.0
FORBIDDEN_MODULES = ("src.adapters.attack_adapter", "torchattacks", "src.adapters.topk_adapter", "util.defense",
                     "src.adapters.iq_difgsm")

# Representation checkpoints. Module paths come from external/adversarial-rf/models/model.py (pinned source);
# every path is checked against model.named_modules() at run time before any hook is registered.
#   (checkpoint_id, module_path, hook_kind, tuple_index, summary, role, source reference)
CHECKPOINTS = [
    ("L0_input_iq", "conv1", "pre", 0, "flatten",
     "AWN input after x.unsqueeze(1): [N,1,2,128]", "model.py:111-112"),
    ("L1_conv1", "conv1", "out", None, "temporal",
     "early feature: ZeroPad2d + Conv2d(1->64,(2,7)) + BatchNorm2d + LeakyReLU (I/Q integration)", "model.py:68-75,112"),
    ("L2_conv2", "conv2", "out", None, "temporal",
     "Conv1d(64->64,5) + BatchNorm1d + LeakyReLU", "model.py:76-81,114"),
    ("L3_lifting_approx", "levels.level_0.wavelet", "out", 0, "temporal",
     "lifting-scheme approximation c = x_even + U(x_odd)", "model.py:26,119; lifting.py:61-71"),
    ("L4_lifting_details", "levels.level_0.wavelet", "out", 1, "temporal",
     "lifting-scheme details d = x_odd - P(c)", "model.py:26,119; lifting.py:61-71"),
    ("L5_pooled_concat", "SE_attention_score", "pre", 0, "vector",
     "cat(avgpool(details), avgpool(approx)) = SE input (post-pooling, pre-attention)", "model.py:121-127"),
    ("L6_post_se", "fc", "pre", 0, "vector",
     "SE-weighted vector SE(x)*x = fc input (post-attention)", "model.py:127-129"),
    ("L7_pre_classifier", "fc.1", "out", None, "vector",
     "LeakyReLU(Linear 128->320) latent = input of the final Linear (pre-classifier embedding)", "model.py:104-108,129"),
    ("L8_logits", "fc.2", "out", None, "vector", "logits (Linear 320->11)", "model.py:104-108,129"),
]
LAYER_IDS = [c[0] for c in CHECKPOINTS]
EARLY = ["L1_conv1", "L2_conv2"]
MID = ["L3_lifting_approx", "L4_lifting_details", "L5_pooled_concat", "L6_post_se"]
PRE = "L7_pre_classifier"
LOGITS = "L8_logits"

DECISION_RULE = {
    "separation_metric": "energy coefficient H = E/(2E|X-Y|) (Szekely-Rizzo; 0 = identical distributions, scale "
                         "invariant) on the per-layer compact representation, z-scored with the pooled real-RF "
                         "(candidate+noise-only of that comparison) mean/std, i.e. label-free standardization",
    "significance": f"chunk-level group permutation of candidate/noise labels within scenario, {N_PERM} permutations",
    "present": {"H_min": 0.05, "perm_p_max": 0.01},
    "near_zero": {"H_below": 0.02, "or_perm_p_above": 0.05},
    "marked_reduction_ratio": 0.5,
    "primary_comparisons": ["drift", "burst"],
    "early_layers": EARLY, "mid_layers": MID, "pre_classifier_layer": PRE, "logits_layer": LOGITS,
    "prediction_collapse": {"top_share_min": 0.95, "or_prediction_tv_below": 0.2},
    "case_A": "per scenario: no early layer present and no AWN layer present -> input/domain mismatch investigation",
    "case_B": "per scenario: some early/mid layer present AND (H(pre-classifier) <= 0.5 x peak early/mid H OR "
              "H(logits) <= 0.5 x peak early/mid/pre H) -> model / classifier adaptation investigation",
    "phrase_rule": "'separation present before classifier but reduced at the classifier output' only if the "
                   "pre-classifier layer is present AND (logits marked reduction OR prediction collapse)",
    "case_C": "per scenario: candidate AND noise-only both have frac beyond RadioML held-out p99 (distance to the "
              "RadioML fit centroid) >= 0.5 at the pre-classifier layer and at >= half of L1..L8 -> real-RF "
              "domain adaptation requires labelled or controlled real-RF reference data",
    "case_D": "per scenario: at the pre-classifier layer, candidate median distance to nearest RadioML "
              "reference cell centroid <= 0.8 x noise-only -> representation proximity only, no identity",
    "aggregation": "a case is reported as holding when it holds in both scenarios, 'partial' when in one",
    "no_root_cause_claim": "the classifier is never named the only cause",
    "linear_probe": "supplementary diagnostic only; never used by the case rules",
    "standardization_for_radioml_distances": "z-score with RadioML fit subset (indices 0..24) mean/std; std floor = "
                                             "max(std, 0.01 x median std over dims)",
    "pca_fit_population": "RadioML fit subset only (11 mods x 4 SNR x indices 0..24 = 1100 samples)",
}

BANNED_TERMS = ["證明", "證實", "最佳", "優於", "命中", "掌握", "最小擾動", "—", "顯示", "確認", "ASR",
                "攻擊成功率", "数据", "信息", "默认", "软件", "质量", "网络", "调制", "Claude", "Anthropic",
                "OpenAI", "ChatGPT", "AI generated", "Co-authored-by"]
IDENTITY_PHRASES = ("調變為", "調變類型為", "發射機為", "協定為", "predicted true modulation",
                    "inferred modulation identity", "ground-truth candidate class", "真實調變")

_NULL = io.StringIO()
_LOG = None


def log(msg: str) -> None:
    line = f"[{_dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _LOG is not None:
        _LOG.write(line + "\n")
        _LOG.flush()


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(_NULL):
        yield
    _NULL.seek(0)
    _NULL.truncate(0)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def run_cmd(cmd: List[str]) -> str:
    try:
        return subprocess.check_output(cmd, cwd=REPO_ROOT, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:  # noqa: BLE001
        return f"<error: {exc}>"


def protected_state(out_dir: Path) -> dict:
    tree = {}
    for p in sorted((REPO_ROOT / "results").rglob("*")):
        if p.is_file() and out_dir not in p.parents:
            tree[str(p.relative_to(REPO_ROOT))] = sha256_file(p)
    return {
        "git_head": run_cmd(["git", "rev-parse", "HEAD"]),
        "git_branch": run_cmd(["git", "branch", "--show-current"]),
        "git_diff_sha256": hashlib.sha256(subprocess.check_output(["git", "diff"], cwd=REPO_ROOT)).hexdigest(),
        "git_diff_name_only": run_cmd(["git", "diff", "--name-only"]),
        "awn_submodule_head": run_cmd(["git", "-C", "external/AWN", "rev-parse", "HEAD"]),
        "awn_submodule_status": run_cmd(["git", "-C", "external/AWN", "status", "--porcelain"]),
        "adversarial_rf_head": run_cmd(["git", "-C", "external/adversarial-rf", "rev-parse", "HEAD"]),
        "adversarial_rf_status": run_cmd(["git", "-C", "external/adversarial-rf", "status", "--porcelain"]),
        "checkpoint_sha256": sha256_file(REPO_ROOT / "external" / "adversarial-rf" / "2016.10a_AWN.pkl"),
        "existing_script_sha256": {s: sha256_file(REPO_ROOT / "experiments" / s) for s in PROTECTED_SCRIPTS},
        "results_tree": tree,
    }


def write_csv(path: Path, rows: List[dict], fields: Optional[List[str]] = None) -> None:
    if not rows:
        path.write_text(",".join(fields or ["empty"]) + "\n")
        return
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def fnum(v) -> Optional[float]:
    if v is None:
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def py(o):
    """Recursively convert numpy scalars / arrays to plain Python (keeps bools as JSON booleans)."""
    if isinstance(o, dict):
        return {str(k): py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [py(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return py(o.tolist())
    return o


# --------------------------------------------------------------------------- hooks
def _shapes(o):
    if hasattr(o, "shape"):
        return list(o.shape)
    if isinstance(o, (tuple, list)):
        return [_shapes(x) for x in o]
    return type(o).__name__


class Recorder:
    """Forward hooks that copy (detach().clone().cpu()) and summarise tensors; they return None."""

    def __init__(self, torch_mod):
        self.torch = torch_mod
        self.cur: Dict[str, dict] = {}
        self.handles = []
        self.calls: Dict[str, int] = {}

    def _store(self, cid: str, t, summary: str) -> None:
        torch = self.torch
        a = t.detach().clone().cpu().to(torch.float64)[0]          # batch size is 1
        flat = a.reshape(-1)
        amax = float(flat.abs().max()) if flat.numel() else 0.0
        st = {"l2_norm": float(torch.linalg.vector_norm(flat)), "mean": float(flat.mean()), "std": float(flat.std(unbiased=False)),
              "near_zero_fraction": float((flat.abs() <= 0.01 * amax).double().mean()) if amax > 0 else 1.0,
              "negative_fraction": float((flat < 0).double().mean()), "per_sample_effective_rank": float("nan")}
        if summary == "temporal":
            m = a.reshape(a.shape[0], -1)                            # [C, T]
            comp = torch.cat([m.mean(dim=1), m.std(dim=1, unbiased=False)])
            s = torch.linalg.svdvals(m)
            if float(s.sum()) > 0:
                p = s / s.sum()
                p = p[p > 0]
                st["per_sample_effective_rank"] = float(torch.exp(-(p * torch.log(p)).sum()))
        else:
            comp = flat
        self.cur[cid] = {"compact": comp.numpy().copy(), "stats": st}

    def register(self, model) -> None:
        mods = dict(model.named_modules())
        groups: Dict[Tuple[str, str], List[tuple]] = {}
        for cid, path, kind, idx, summ, _, _ in CHECKPOINTS:
            groups.setdefault((path, kind), []).append((cid, idx, summ))
        for (path, kind), specs in groups.items():
            mod = mods[path]
            if kind == "pre":
                def fn(m, inp, _specs=specs, _p=path):
                    self.calls[_p + "|pre"] = self.calls.get(_p + "|pre", 0) + 1
                    for cid, idx, summ in _specs:
                        self._store(cid, inp[idx], summ)
                    return None
                self.handles.append(mod.register_forward_pre_hook(fn))
            else:
                def fn(m, inp, out, _specs=specs, _p=path):
                    self.calls[_p + "|out"] = self.calls.get(_p + "|out", 0) + 1
                    for cid, idx, summ in _specs:
                        self._store(cid, out if idx is None else out[idx], summ)
                    return None
                self.handles.append(mod.register_forward_hook(fn))

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []


def state_hash(model) -> str:
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


INVENTORY_NOTES = {
    "": ("AWN root; forward returns (logit, regu_sum)", False),
    "conv1": ("early feature block output (post LeakyReLU); selected (L1); its forward pre-hook input is the model input (L0)", True),
    "conv1.0": ("zero padding only", False),
    "conv1.1": ("pre-normalisation conv output; covered by the block output", False),
    "conv1.2": ("BatchNorm output is overwritten in place by conv1.3 LeakyReLU(inplace=True); covered by block output", False),
    "conv1.3": ("same tensor as conv1 block output", False),
    "conv2": ("second conv block output; selected (L2)", True),
    "conv2.0": ("pre-normalisation conv output; covered by the block output", False),
    "conv2.1": ("BatchNorm output overwritten in place by conv2.2 LeakyReLU(inplace=True)", False),
    "conv2.2": ("same tensor as conv2 block output", False),
    "levels": ("ModuleList container (not called directly)", False),
    "levels.level_0": ("LevelTWaveNet; returns (approx, details, regu); approx/details read from its wavelet", False),
    "levels.level_0.wavelet": ("LiftingScheme output (c, d); selected (L3 approx, L4 details)", True),
    "levels.level_0.wavelet.split": ("polyphase even/odd split of the conv2 output; no learned transform", False),
    "levels.level_0.wavelet.P": ("predictor operator (internal to lifting step)", False),
    "levels.level_0.wavelet.U": ("updater operator (internal to lifting step)", False),
    "SE_attention_score": ("output = sigmoid gating weights, not a representation; its pre-hook input "
                           "(pooled concat) is selected (L5)", True),
    "avgpool": ("called twice per forward (details, approx); covered by the SE input (L5)", False),
    "fc": ("classifier head; its pre-hook input (post-SE vector) is selected (L6)", True),
    "fc.0": ("pre-activation latent; overwritten in place by fc.1 LeakyReLU(inplace=True)", False),
    "fc.1": ("post-activation latent (320) = input of final Linear; selected (L7 pre-classifier embedding)", True),
    "fc.2": ("final Linear; output = logits; selected (L8)", True),
}


def build_inventory(model, torch, probe_x: np.ndarray) -> dict:
    rec: Dict[str, dict] = {}
    handles = []
    order = [0]
    for name, mod in model.named_modules():
        def pre(m, inp, _n=name):
            r = rec.setdefault(_n, {"calls": 0, "input_shapes": [], "output_shapes": [], "first_call_order": None})
            if r["first_call_order"] is None:
                r["first_call_order"] = order[0]
                order[0] += 1
            r["input_shapes"].append(_shapes(inp))
        def post(m, inp, out, _n=name):
            r = rec[_n]
            r["calls"] += 1
            r["output_shapes"].append(_shapes(out))
        handles.append(mod.register_forward_pre_hook(pre))
        handles.append(mod.register_forward_hook(post))
    with torch.no_grad():
        model(torch.from_numpy(probe_x))
    for h in handles:
        h.remove()
    modules = []
    sel = {}
    for cid, path, kind, idx, summ, role, ref in CHECKPOINTS:
        sel.setdefault(path, []).append({"checkpoint_id": cid, "hook_kind": "forward_pre_hook" if kind == "pre" else "forward_hook",
                                         "tuple_index": idx, "summary": summ, "role": role, "source": ref})
    for name, mod in model.named_modules():
        r = rec.get(name, {})
        note, suit = INVENTORY_NOTES.get(name, ("not described", False))
        modules.append({"module_path": name if name else "<root>", "module_class": type(mod).__name__,
                        "n_params_direct": int(sum(p.numel() for p in mod.parameters(recurse=False))),
                        "first_call_order": r.get("first_call_order"), "calls_per_forward": r.get("calls", 0),
                        "input_shapes_probe": r.get("input_shapes"), "output_shapes_probe": r.get("output_shapes"),
                        "suitable_as_representation_checkpoint": suit, "note": note,
                        "selected_checkpoints": sel.get(name, [])})
    return {"probe_input": "RadioML BPSK SNR18 index 0, radioml-native, shape [1,2,128]", "modules": modules,
            "forward_path_from_source": [
                "input x [N,2,128] -> unsqueeze(1) [N,1,2,128] (model.py:111)",
                "conv1: ZeroPad2d(3,3,0,0) -> Conv2d(1,64,(2,7)) -> BatchNorm2d -> LeakyReLU(inplace) [N,64,1,128] (model.py:68-75,112)",
                "squeeze(2) [N,64,128] (model.py:113)",
                "conv2: Conv1d(64,64,5,pad 2) -> BatchNorm1d -> LeakyReLU(inplace) [N,64,128] (model.py:76-81,114)",
                "levels.level_0 (LevelTWaveNet) -> wavelet (LiftingScheme): split even/odd; c = x_even + U(x_odd); d = x_odd - P(c); "
                "returns approx c [N,64,64], details d [N,64,64], regu (model.py:118-120; lifting.py:61-71)",
                "avgpool(details) and avgpool(approx) -> cat -> view [N,128] (model.py:121-126, not a module output)",
                "SE_attention_score: Linear(128,32) -> Dropout -> ReLU -> Linear(32,128) -> Sigmoid; x = SE(x) * x (model.py:94-100,127)",
                "fc: Linear(128,320) -> LeakyReLU(inplace) -> Linear(320,11) = logits (model.py:104-108,129)",
                "returns (logit, regu_sum) (model.py:131)"],
            "checkpoints": [{"checkpoint_id": c[0], "module_path": c[1], "hook_kind": c[2], "tuple_index": c[3],
                             "compact_summary": ("per-channel mean and std over time (2C dims)" if c[4] == "temporal" else
                                                 "flatten" if c[4] == "flatten" else "vector as is"),
                             "role": c[5], "source": c[6]} for c in CHECKPOINTS]}


# --------------------------------------------------------------------------- statistics
def sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    d = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
    return np.maximum(d, 0.0)


def zscore_fit(X: np.ndarray, floor_rel: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X.mean(0)
    sd = X.std(0)
    keep = sd > 1e-12
    if floor_rel > 0:
        fl = floor_rel * float(np.median(sd[keep])) if keep.any() else 1e-12
        sd = np.maximum(sd, max(fl, 1e-12))
        keep = np.ones_like(keep)
    return mu, np.where(sd > 0, sd, 1.0), keep


class TwoSample:
    """Energy statistic and unbiased RBF MMD^2 with chunk-level group permutation."""

    def __init__(self, Z: np.ndarray, lab: np.ndarray, groups: np.ndarray, strata: np.ndarray):
        self.lab = lab.astype(bool)
        D2 = sqdist(Z, Z)
        np.fill_diagonal(D2, 0.0)
        self.D = np.sqrt(D2)
        off = D2[~np.eye(len(Z), dtype=bool)]
        self.bw = float(np.median(off)) if off.size else 1.0
        self.K = np.exp(-D2 / max(self.bw, 1e-300))
        self.groups = groups
        self.strata = strata
        ug = sorted(set(groups.tolist()))
        self.ug = ug
        self.gidx = np.array([ug.index(g) for g in groups])
        self.glab = np.array([self.lab[groups == g][0] for g in ug])
        self.gstr = np.array([strata[groups == g][0] for g in ug])

    def stats(self, lab: np.ndarray) -> Tuple[float, float, float]:
        x = lab.astype(float)
        y = 1.0 - x
        n1, n0 = x.sum(), y.sum()
        Dx, Dy = self.D @ x, self.D @ y
        exy = float(x @ Dy) / (n1 * n0)
        exx = float(x @ Dx) / (n1 * (n1 - 1))
        eyy = float(y @ Dy) / (n0 * (n0 - 1))
        E = 2 * exy - exx - eyy
        H = E / (2 * exy) if exy > 0 else float("nan")
        Kx, Ky = self.K @ x, self.K @ y
        kxx = (float(x @ Kx) - n1) / (n1 * (n1 - 1))
        kyy = (float(y @ Ky) - n0) / (n0 * (n0 - 1))
        kxy = float(x @ Ky) / (n1 * n0)
        return E, H, kxx + kyy - 2 * kxy

    def permutation(self, n_perm: int, seed: int) -> Tuple[float, float]:
        E0, H0, M0 = self.stats(self.lab)
        rng = np.random.default_rng(seed)
        ge = gm = 0
        for _ in range(n_perm):
            gl = self.glab.copy()
            for s in set(self.gstr.tolist()):
                ix = np.where(self.gstr == s)[0]
                gl[ix] = gl[rng.permutation(ix)]
            lab = gl[self.gidx]
            if lab.sum() < 2 or (~lab).sum() < 2:
                continue
            E, H, M = self.stats(lab)
            ge += E >= E0
            gm += M >= M0
        return (ge + 1) / (n_perm + 1), (gm + 1) / (n_perm + 1)


def eff_rank_matrix(X: np.ndarray) -> Optional[float]:
    Xc = X - X.mean(0)
    s = np.linalg.svd(Xc, compute_uv=False)
    if s.sum() <= 0:
        return None
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def ledoit_wolf(X: np.ndarray) -> Tuple[np.ndarray, float]:
    n, d = X.shape
    Xc = X - X.mean(0)
    S = Xc.T @ Xc / n
    mu = np.trace(S) / d
    delta = float(((S - mu * np.eye(d)) ** 2).sum())
    beta = float(((Xc * Xc).sum(1) ** 2).sum() - n * (S ** 2).sum()) / (n * n)
    beta = min(beta, delta)
    sh = beta / delta if delta > 0 else 1.0
    return (1 - sh) * S + sh * mu * np.eye(d), sh


def auc(y: np.ndarray, s: np.ndarray) -> Optional[float]:
    from scipy.stats import rankdata
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return None
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit_logreg(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    from scipy.optimize import minimize
    from scipy.special import expit
    n1, n0 = y.sum(), (1 - y).sum()
    w = np.where(y == 1, len(y) / (2 * n1), len(y) / (2 * n0))
    s = 2 * y - 1

    def f(th):
        z = X @ th[1:] + th[0]
        m = -s * z
        loss = float(np.sum(w * np.logaddexp(0, m)) + 0.5 * lam * th[1:] @ th[1:])
        gz = -s * expit(m) * w
        return loss, np.concatenate([[gz.sum()], X.T @ gz + lam * th[1:]])
    res = minimize(f, np.zeros(X.shape[1] + 1), jac=True, method="L-BFGS-B", options={"maxiter": 1000})
    return res.x


def contiguous_folds(times: List[float], k: int) -> Dict[float, int]:
    ts = sorted(times)
    return {t: min(k - 1, i * k // len(ts)) for i, t in enumerate(ts)}


# --------------------------------------------------------------------------- SVG helpers
PAL = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
       "#ff7f0e", "#393b79"]


def svg_cat_lines(path: Path, title: str, ylabel: str, cats: List[str], series: List[Tuple[str, List[Optional[float]]]],
                  hline: Optional[float] = None) -> None:
    W, H, ml, mr, mt, mb = 980, 520, 70, 230, 40, 120
    ys = [y for _, Y in series for y in Y if y is not None] + ([hline] if hline is not None else [])
    y0, y1 = min(0.0, min(ys)), max(ys) if ys else 1.0
    y1 = y1 if y1 > y0 else y0 + 1
    sx = lambda i: ml + (i + 0.5) / len(cats) * (W - ml - mr)
    sy = lambda y: H - mb - (y - y0) / (y1 - y0) * (H - mt - mb)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="white"/>', f'<text x="{ml}" y="22" font-size="14">{title}</text>',
         f'<line x1="{ml}" y1="{H-mb}" x2="{W-mr}" y2="{H-mb}" stroke="black"/>',
         f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{H-mb}" stroke="black"/>', f'<text x="8" y="{mt-10}">{ylabel}</text>']
    for t in np.linspace(y0, y1, 6):
        o.append(f'<text x="8" y="{sy(t)+4:.1f}">{t:.3g}</text>')
    for i, c in enumerate(cats):
        o.append(f'<text transform="translate({sx(i):.1f},{H-mb+12}) rotate(40)">{c}</text>')
    if hline is not None:
        o.append(f'<line x1="{ml}" y1="{sy(hline):.1f}" x2="{W-mr}" y2="{sy(hline):.1f}" stroke="#999" stroke-dasharray="4,3"/>')
    for k, (name, Y) in enumerate(series):
        c = PAL[k % len(PAL)]
        pts = [(sx(i), sy(y)) for i, y in enumerate(Y) if y is not None]
        o.append(f'<polyline fill="none" stroke="{c}" stroke-width="2.2" points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts) + '"/>')
        for a, b in pts:
            o.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3" fill="{c}"/>')
        o.append(f'<line x1="{W-mr+10}" y1="{mt+16*k}" x2="{W-mr+30}" y2="{mt+16*k}" stroke="{c}" stroke-width="2.2"/>')
        o.append(f'<text x="{W-mr+35}" y="{mt+16*k+4}">{name}</text>')
    o.append("</svg>")
    path.write_text("\n".join(o))


def svg_pca(path: Path, title: str, ref: List[Tuple[float, float, int]], real: Dict[str, List[Tuple[float, float]]],
            mods: List[str], evr: List[float]) -> None:
    W, H, ml, mr, mt, mb = 900, 640, 60, 240, 40, 50
    allx = [p[0] for p in ref] + [p[0] for v in real.values() for p in v]
    ally = [p[1] for p in ref] + [p[1] for v in real.values() for p in v]
    x0, x1 = np.percentile(allx, [0.5, 99.5])
    y0, y1 = np.percentile(ally, [0.5, 99.5])
    px, py = (x1 - x0) * 0.05 + 1e-9, (y1 - y0) * 0.05 + 1e-9
    x0, x1, y0, y1 = x0 - px, x1 + px, y0 - py, y1 + py
    clipped = [0]

    def tr(x, y):
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            clipped[0] += 1
        x, y = min(max(x, x0), x1), min(max(y, y0), y1)
        return ml + (x - x0) / (x1 - x0) * (W - ml - mr), H - mb - (y - y0) / (y1 - y0) * (H - mt - mb)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="white"/>',
         f'<rect x="{ml}" y="{mt}" width="{W-ml-mr}" height="{H-mt-mb}" fill="none" stroke="black"/>',
         f'<text x="{ml+150}" y="{H-14}">PC1 ({100*evr[0]:.1f}% RadioML-fit variance)</text>',
         f'<text x="6" y="{mt-10}">PC2 ({100*evr[1]:.1f}%)</text>']
    for x, y, m in ref:
        a, b = tr(x, y)
        o.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="1.6" fill="{PAL[m % len(PAL)]}" fill-opacity="0.18"/>')
    sty = {"drift candidate": ("#08306b", "circle"), "drift noise-only": ("#08306b", "cross"),
           "burst candidate": ("#a50f15", "circle"), "burst noise-only": ("#a50f15", "cross")}
    for name, pts in real.items():
        c, shp = sty[name]
        for x, y in pts:
            a, b = tr(x, y)
            if shp == "circle":
                o.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="2.4" fill="{c}" fill-opacity="0.45"/>')
            else:
                o.append(f'<path d="M{a-3:.1f},{b-3:.1f}L{a+3:.1f},{b+3:.1f}M{a-3:.1f},{b+3:.1f}L{a+3:.1f},{b-3:.1f}" stroke="{c}" stroke-width="1.4"/>')
    k = 0
    for name, (c, shp) in sty.items():
        yk = mt + 16 * k
        if shp == "circle":
            o.append(f'<circle cx="{W-mr+18}" cy="{yk}" r="4" fill="{c}" fill-opacity="0.6"/>')
        else:
            o.append(f'<path d="M{W-mr+14},{yk-4}L{W-mr+22},{yk+4}M{W-mr+14},{yk+4}L{W-mr+22},{yk-4}" stroke="{c}" stroke-width="1.5"/>')
        o.append(f'<text x="{W-mr+30}" y="{yk+4}">{name} (n={len(real[name])})</text>')
        k += 1
    o.append(f'<text x="{W-mr+10}" y="{mt+16*k+8}">RadioML reference (faint, by class):</text>')
    for j, m in enumerate(mods):
        yk = mt + 16 * (k + 1 + j) + 8
        o.append(f'<circle cx="{W-mr+18}" cy="{yk}" r="4" fill="{PAL[j % len(PAL)]}" fill-opacity="0.5"/>')
        o.append(f'<text x="{W-mr+30}" y="{yk+4}">{m}</text>')
    o.insert(2, f'<text x="{ml}" y="22" font-size="14">{title} [{clipped[0]} points clipped to frame]</text>')
    o.append("</svg>")
    path.write_text("\n".join(o))


# --------------------------------------------------------------------------- main
def main(argv: Optional[List[str]] = None) -> int:
    global _LOG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--interop-threads", type=int, default=1)
    ap.add_argument("--save-npz", action="store_true", default=True)
    args = ap.parse_args(argv)
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; refusing to reuse")
    out_dir.mkdir(parents=True)
    (out_dir / "figures").mkdir()
    _LOG = open(out_dir / "run.log", "w")
    t_start = time.perf_counter()
    started = _dt.datetime.now().isoformat()
    (out_dir / "manifest.json").write_text(json.dumps({
        "status": "pre-registration (overwritten at end of run)", "decision_rule": DECISION_RULE,
        "checkpoints_planned": [c[:2] for c in CHECKPOINTS], "written_at": started}, indent=2))
    log(f"pre-registration written to {out_dir / 'manifest.json'}")

    import torch
    torch.set_num_interop_threads(args.interop_threads)
    torch.set_num_threads(args.torch_threads)
    import run_iss_real_rf_awn as rf
    import diagnose_real_rf_awn_domain_alignment as da   # reused read-only: features()
    from src.adapters.awn_adapter import AWNModelAdapter
    from src.sensing.normalize import apply_awn_preprocess, to_awn_input
    from src.sensing.radioml_source import RML2016_10A_CLASSES, load_radioml_dict

    checks: Dict[str, object] = {}
    log("protected-state snapshot ...")
    prot0 = protected_state(out_dir)
    checks["symbol_rate_script_hash_matches_previous_round"] = (
        prot0["existing_script_sha256"]["diagnose_iss_symbol_rate_sps_alignment.py"] == EXPECTED_SR_SCRIPT_SHA256)
    prev_man = json.loads((PREV_DIR / "manifest.json").read_text())
    cli = prev_man["cli_args"]
    iq_path = REPO_ROOT / cli["iq_path"]
    iq_stat0 = os.stat(iq_path)
    ckpt = REPO_ROOT / cli["checkpoint"]
    awn = AWNModelAdapter(str(ckpt), device="cpu")
    with quiet():
        awn_info = rf.verify_real_awn(awn, ckpt)
    checks["real_awn_backend_loaded"] = awn.status == "ok" and awn.backend_name == rf._REAL_MODEL_SOURCE
    model = awn.model
    classes = list(rf.CLASS_NAMES)
    state0 = state_hash(model)
    training0 = model.training

    def prep(z: np.ndarray) -> np.ndarray:
        with quiet():
            return to_awn_input(apply_awn_preprocess(z[np.newaxis, :].astype(np.complex64), policy=POLICY), seg_len=128)

    # ---- RadioML reference
    log("RadioML dataset hash + subset ...")
    rml_sha = sha256_file(RADIOML_PATH)
    checks["radioml_dataset_hash_unchanged"] = rml_sha == EXPECTED_RADIOML_SHA256
    with quiet():
        data = load_radioml_dict(str(RADIOML_PATH))
    mods = sorted(RML2016_10A_CLASSES, key=RML2016_10A_CLASSES.get)
    samples: List[dict] = []
    X: List[np.ndarray] = []
    zs: List[np.ndarray] = []
    rml_identity = True
    for mod in mods:
        for snr in RADIOML_SNRS:
            for idx in RADIOML_FIT_IDX + RADIOML_HOLDOUT_IDX:
                smp = data[(mod, snr)][idx].astype(np.float32)
                z = (smp[0] + 1j * smp[1]).astype(np.complex64)
                x = prep(z)
                rml_identity &= bool(np.array_equal(x[0], smp))
                samples.append({"sample_id": f"rml|{mod}|{snr}|{idx}", "population": "radioml_fit" if idx in RADIOML_FIT_IDX else "radioml_holdout",
                                "scenario": "radioml", "group": f"rml|{mod}|{snr}", "radioml_mod": mod, "snr_db": snr,
                                "source_elapsed_sec": None})
                X.append(x)
                zs.append(z)
    del data
    probe_x = X[mods.index("BPSK") * len(RADIOML_SNRS) * 50 + 3 * 50]   # BPSK, SNR 18, index 0
    assert samples[mods.index("BPSK") * len(RADIOML_SNRS) * 50 + 3 * 50]["sample_id"] == "rml|BPSK|18|0"

    # ---- layer inventory (temporary shape hooks, removed before parity)
    log("building model layer inventory ...")
    inv = build_inventory(model, torch, probe_x)
    names = dict(model.named_modules())
    checks["checkpoint_module_paths_exist_in_source_model"] = all(c[1] in names for c in CHECKPOINTS)
    inv["checkpoint_paths_verified_against_named_modules"] = checks["checkpoint_module_paths_exist_in_source_model"]
    (out_dir / "model_layer_inventory.json").write_text(json.dumps(inv, indent=2))
    if not checks["checkpoint_module_paths_exist_in_source_model"]:
        raise RuntimeError("checkpoint module path missing from model")

    # ---- real-RF windows (same deterministic segments and noise-only windows as previous rounds)
    log("reconstructing real-RF windows ...")
    with quiet():
        fe = rf.ChannelFrontEnd(iq_path=iq_path, fs_in=cli["sample_rate_in"], fc_hz=cli["capture_center_hz"],
                                fs_out=cli["sample_rate_out"], passband_hz=cli["passband_hz"], numtaps=cli["fir_numtaps"])
    chunk_tl = list(csv.DictReader(open(PREV_DIR / "chunk_sensing_timeline.csv")))
    preds_prev = list(csv.DictReader(open(PREV_DIR / "awn_predictions.csv")))
    cand_hz = {s.name: s.candidate_hz for s in rf.default_scenarios()}
    noise_units = {sc: {float(r["elapsed_sec"]) for r in chunk_tl if r["scenario"] == sc and int(r["region_count_kept"]) == 0}
                   for sc in SCENARIOS}
    segman = list(csv.DictReader(open(ATTACK_RUN_DIR / "segment_manifest.csv")))
    elig = [{"pop": "candidate", "scenario": r["scenario"], "t": float(r["source_elapsed_sec"]), "start": int(r["segment_start"]),
             "sha": r["input_sha256"], "id": r["stable_segment_id"]} for r in segman]
    noise = [{"pop": "noise_only", "scenario": r["scenario"], "t": float(r["elapsed_sec"]), "start": int(r["segment_start"]),
              "sha": r["input_sha256"], "id": f"{r['scenario']}|t{int(float(r['elapsed_sec'])):04d}|fixed_reference"}
             for r in preds_prev if r["selection_mode"] == "fixed_reference" and r["scenario"] in SCENARIOS
             and float(r["elapsed_sec"]) in noise_units[r["scenario"]]]
    sr_base = {r["source_segment"]: r for r in csv.DictReader(open(SR_RUN_DIR / "sps_alignment_results.csv"))
               if r["condition_id"] == "baseline_1MSps"}
    by_chunk: Dict[Tuple[str, float], List[dict]] = {}
    for e in elig + noise:
        by_chunk.setdefault((e["scenario"], e["t"]), []).append(e)
    sha_ok = True
    real_entries = []
    for (sc, t), es in sorted(by_chunk.items()):
        zc = fe.chunk(t, cand_hz[sc])[0]
        for e in es:
            z = zc[e["start"]:e["start"] + 128].astype(np.complex64)
            x = prep(z)
            sha_ok &= rf.sha256_array(x) == e["sha"]
            real_entries.append((e, x, z))
    real_entries.sort(key=lambda r: (r[0]["pop"] != "candidate", r[0]["scenario"], r[0]["t"], r[0]["id"]))
    for e, x, z in real_entries:
        samples.append({"sample_id": e["id"], "population": e["pop"], "scenario": e["scenario"],
                        "group": f"{e['scenario']}|t{int(e['t']):04d}", "radioml_mod": None, "snr_db": None,
                        "source_elapsed_sec": e["t"]})
        X.append(x)
        zs.append(z)
    n_c = sum(1 for e in elig)
    n_n = len(noise)
    per_sc = {sc: {p: sum(1 for s in samples if s["scenario"] == sc and s["population"] == p) for p in ("candidate", "noise_only")}
              for sc in SCENARIOS}
    checks["deterministic_sample_reconstruction"] = bool(sha_ok and n_c == 1436 and n_n == 94)
    checks["candidate_noise_controls_preserved"] = bool(n_n == 94 and set(sr_base) == {e["id"] for e in elig + noise})
    checks["same_preprocessing_policy"] = bool(rml_identity) and POLICY == "radioml-native"
    log(f"windows: candidate={n_c} noise_only={n_n} per scenario={per_sc} sha_ok={sha_ok}")
    N = len(samples)
    pop = np.array([s["population"] for s in samples])
    scen = np.array([s["scenario"] for s in samples])
    grp = np.array([s["group"] for s in samples])

    # ---- pass 1: no hooks, formal adapter path
    log("pass 1 (no hooks) ...")
    logits0 = np.zeros((N, 11), dtype=np.float32)
    for i, x in enumerate(X):
        with quiet():
            lg, meta = awn.infer(x)
        if meta["awn_status"] != "ok":
            raise RuntimeError(f"AWN fallback {meta}")
        logits0[i] = lg[0]

    # ---- parity gate on a small RadioML set before the full hooked pass
    rec = Recorder(torch)
    rec.register(model)
    gate_idx = [i for i, s in enumerate(samples) if s["population"] == "radioml_fit" and s["sample_id"].endswith("|0")]
    small_ok = True
    small_max = 0.0
    for i in gate_idx:
        with torch.no_grad():
            lg, _ = model(torch.from_numpy(X[i]))
        lg = lg.detach().cpu().numpy().astype(np.float32)[0]
        small_ok &= bool(np.array_equal(lg, logits0[i]))
        small_max = max(small_max, float(np.abs(lg - logits0[i]).max()))
    checks["hook_parity_small_set"] = small_ok
    log(f"hook parity small set: n={len(gate_idx)} bitwise_equal={small_ok} max_abs_diff={small_max}")
    if not small_ok:
        rec.remove()
        (out_dir / "validation.json").write_text(json.dumps({"overall": "FAIL", "failed_checks": ["hook_parity_small_set"],
                                                             "note": "hooks changed logits; analysis stopped"}, indent=2))
        return 2

    # ---- pass 2: hooked
    log("pass 2 (hooked) ...")
    comp: Dict[str, List[np.ndarray]] = {c: [] for c in LAYER_IDS}
    stats: Dict[str, List[dict]] = {c: [] for c in LAYER_IDS}
    logits1 = np.zeros((N, 11), dtype=np.float32)
    for i, x in enumerate(X):
        rec.cur = {}
        with torch.no_grad():
            lg, _ = model(torch.from_numpy(x))
        logits1[i] = lg.detach().cpu().numpy().astype(np.float32)[0]
        for c in LAYER_IDS:
            comp[c].append(rec.cur[c]["compact"])
            stats[c].append(rec.cur[c]["stats"])
        if (i + 1) % 1000 == 0:
            log(f"  hooked {i+1}/{N}")
    calls = dict(rec.calls)
    rec.remove()
    F = {c: np.vstack(comp[c]) for c in LAYER_IDS}
    parity_all = bool(np.array_equal(logits0, logits1))
    hook_logit_close = bool(np.array_equal(F[LOGITS].astype(np.float32), logits1))
    pred0, pred1 = logits0.argmax(1), logits1.argmax(1)
    checks["hooks_do_not_change_logits"] = parity_all and small_ok
    checks["hooks_do_not_change_predictions"] = bool(np.array_equal(pred0, pred1))
    checks["hooked_logits_layer_equals_model_output"] = hook_logit_close
    checks["model_state_unchanged_by_hooks"] = bool(state_hash(model) == state0 and model.training == training0 and not model.training)
    checks["hooks_removed"] = len(rec.handles) == 0 and all(len(m._forward_hooks) == 0 and len(m._forward_pre_hooks) == 0
                                                             for m in model.modules())
    parity = {"small_set_n": len(gate_idx), "small_set_bitwise_equal": small_ok, "small_set_max_abs_diff": small_max,
              "full_set_n": N, "full_set_bitwise_equal": parity_all,
              "full_set_max_abs_diff": float(np.abs(logits0 - logits1).max()),
              "prediction_equal_fraction": float((pred0 == pred1).mean()), "hook_calls": calls,
              "hook_calls_per_forward": {k: v / (N + len(gate_idx)) for k, v in calls.items()},
              "batch_size": 1, "torch_threads": args.torch_threads, "interop_threads": args.interop_threads}
    log(f"hook parity full: {parity}")
    pred_names = [classes[k] for k in pred1]
    prev_match = [pred_names[i] == sr_base[s["sample_id"]]["prediction"] for i, s in enumerate(samples) if s["sample_id"] in sr_base]
    checks["real_rf_predictions_match_previous_round"] = len(prev_match) == 1530 and all(prev_match)
    finite = all(np.isfinite(F[c]).all() for c in LAYER_IDS) and np.isfinite(logits1).all()

    # ---- handcrafted input reference (not an AWN layer)
    hc = [da.features(z) for z in zs]
    hc_names = [f for f in da.FEATURES if all(math.isfinite(h[f]) for h in hc)]
    F_hc = np.array([[h[f] for f in hc_names] for h in hc])
    ALL_LAYERS = ["R0_input_handcrafted"] + LAYER_IDS
    F["R0_input_handcrafted"] = F_hc
    finite &= bool(np.isfinite(F_hc).all())
    checks["no_nan_inf"] = bool(finite)
    probs = np.exp(logits1 - logits1.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)

    m_fit = pop == "radioml_fit"
    m_hold = pop == "radioml_holdout"
    m_rml = m_fit | m_hold
    POPS = {"radioml_fit": m_fit, "radioml_holdout": m_hold}
    for sc in SCENARIOS:
        POPS[f"{SC_SHORT[sc]}_candidate"] = (pop == "candidate") & (scen == sc)
        POPS[f"{SC_SHORT[sc]}_noise_only"] = (pop == "noise_only") & (scen == sc)
    POPS["pooled_candidate"] = pop == "candidate"
    POPS["pooled_noise_only"] = pop == "noise_only"
    COMPS = {"drift": ("drift_candidate", "drift_noise_only"), "burst": ("burst_candidate", "burst_noise_only"),
             "pooled": ("pooled_candidate", "pooled_noise_only")}

    def stride_sub(idx: np.ndarray, k: int) -> np.ndarray:
        return idx if len(idx) <= k else idx[np.linspace(0, len(idx) - 1, k).round().astype(int)]

    # ---- per-layer analysis
    rep_rows, sep_rows, ood_rows, pca_rows, probe_rows = [], [], [], [], []
    sep_index: Dict[Tuple[str, str], dict] = {}
    ood_index: Dict[Tuple[str, str], dict] = {}
    pca_meta = {}
    for li, L in enumerate(ALL_LAYERS):
        A = F[L].astype(np.float64)
        d = A.shape[1]
        log(f"[{L}] dim={d}")
        mu_r, sd_r, _ = zscore_fit(A[m_fit], floor_rel=0.01)
        R = (A - mu_r) / sd_r
        # representation summary
        for pname, m in list(POPS.items()) + [(f"radioml_snr{s}", m_rml & np.array([x["snr_db"] == s for x in samples])) for s in RADIOML_SNRS]:
            idx = np.where(m)[0]
            row = {"layer": L, "population": pname, "n": len(idx), "compact_dim": d}
            if L != "R0_input_handcrafted":
                for k in ("l2_norm", "mean", "std", "near_zero_fraction", "negative_fraction", "per_sample_effective_rank"):
                    v = np.array([stats[L][i][k] for i in idx])
                    row[f"{k}_median"] = float(np.median(v)) if np.isfinite(v).any() else None
            sub = stride_sub(idx, 1000)
            row["population_effective_rank_compact"] = eff_rank_matrix(R[sub])
            sub2 = stride_sub(idx, 400)
            pdist = np.sqrt(sqdist(R[sub2], R[sub2]))[np.triu_indices(len(sub2), 1)]
            row["pairwise_dist_radioml_z_p10"] = float(np.percentile(pdist, 10))
            row["pairwise_dist_radioml_z_median"] = float(np.median(pdist))
            row["pairwise_dist_radioml_z_p90"] = float(np.percentile(pdist, 90))
            rep_rows.append(row)
        # candidate vs noise separation
        for cname, (pc, pn) in COMPS.items():
            ix = np.where(POPS[pc] | POPS[pn])[0]
            mu_p, sd_p, keep = zscore_fit(A[ix])
            Z = ((A[ix] - mu_p) / sd_p)[:, keep]
            lab = POPS[pc][ix]
            ts = TwoSample(Z, lab, grp[ix], scen[ix])
            E, Hc, M = ts.stats(lab)
            pe, pm = ts.permutation(N_PERM, PERM_SEED + 101 * li + len(cname))
            mc, mn = Z[lab].mean(0), Z[~lab].mean(0)
            spread = math.sqrt((Z[lab].var(0).sum() + Z[~lab].var(0).sum()) / 2)
            rc, rn = A[ix][lab].mean(0), A[ix][~lab].mean(0)
            cosd = 1 - float(rc @ rn / (np.linalg.norm(rc) * np.linalg.norm(rn))) if np.linalg.norm(rc) * np.linalg.norm(rn) > 0 else None
            # chunk-split halves (alternate chunks by time within each set)
            halves = []
            for h in (0, 1):
                gsel = set()
                for want in (True, False):
                    gs = sorted({g for g, l in zip(grp[ix], lab) if l == want}, key=lambda g: (g.split("|")[0], int(g.split("|t")[1])))
                    gsel |= set(gs[h::2])
                hm = np.array([g in gsel for g in grp[ix]])
                if lab[hm].sum() >= 2 and (~lab[hm]).sum() >= 2:
                    halves.append(TwoSample(Z[hm], lab[hm], grp[ix][hm], scen[ix][hm]).stats(lab[hm])[1])
                else:
                    halves.append(None)
            pres = Hc >= DECISION_RULE["present"]["H_min"] and pe <= DECISION_RULE["present"]["perm_p_max"]
            near0 = Hc < DECISION_RULE["near_zero"]["H_below"] or pe > DECISION_RULE["near_zero"]["or_perm_p_above"]
            row = {"layer": L, "comparison": cname, "n_candidate": int(lab.sum()), "n_noise_only": int((~lab).sum()),
                   "n_candidate_chunks": len(set(grp[ix][lab])), "n_noise_only_chunks": len(set(grp[ix][~lab])),
                   "dims_used": int(keep.sum()), "energy_distance": E, "energy_coefficient_H": Hc, "energy_perm_p": pe,
                   "mmd2_unbiased_rbf": M, "mmd_bandwidth_median_sqdist": ts.bw, "mmd_perm_p": pm,
                   "centroid_euclidean_z": float(np.linalg.norm(mc - mn)),
                   "standardized_centroid_separation": float(np.linalg.norm(mc - mn) / spread) if spread > 0 else None,
                   "centroid_cosine_distance_raw": cosd, "H_chunk_half_a": halves[0], "H_chunk_half_b": halves[1],
                   "separation_status": "present" if pres else ("near_zero" if near0 else "weak"),
                   "standardization": "pooled real-RF (candidate+noise-only) z-score, label-free",
                   "permutation": f"chunk-level, within scenario, {N_PERM} permutations"}
            sep_rows.append(row)
            sep_index[(L, cname)] = row
        # RadioML OOD by layer
        Rf = R[m_fit]
        cen = Rf.mean(0)
        cells = sorted({(s["radioml_mod"], s["snr_db"]) for s in samples if s["population"] == "radioml_fit"})
        cell_cen = np.vstack([R[m_fit & np.array([(s["radioml_mod"], s["snr_db"]) == c for s in samples])].mean(0) for c in cells])
        d_all = np.sqrt(((R - cen) ** 2).sum(1))
        dcell = np.sqrt(sqdist(R, cell_cen))
        near = dcell.argmin(1)
        dnear = dcell.min(1)
        raw_cen = A[m_fit].mean(0)
        nr = np.linalg.norm(A, axis=1) * np.linalg.norm(raw_cen)
        cos_all = np.where(nr > 0, (A @ raw_cen) / np.where(nr > 0, nr, 1), np.nan)
        cov, shrink = ledoit_wolf(Rf)
        ev = np.linalg.eigvalsh(cov)
        cond = float(ev.max() / ev.min()) if ev.min() > 0 else float("inf")
        mah_ok = math.isfinite(cond) and cond < 1e10
        if mah_ok:
            Lc = np.linalg.cholesky(cov)
            sol = np.linalg.solve(Lc, (R - cen).T)
            mah = np.sqrt((sol ** 2).sum(0))
        hold_d = np.sort(d_all[m_hold])
        hold_p = np.percentile(hold_d, [50, 95, 99])
        if mah_ok:
            hold_m99 = float(np.percentile(mah[m_hold], 99))
        agree_cls = float(np.mean([cells[near[i]][0] == samples[i]["radioml_mod"] for i in np.where(m_hold)[0]]))
        for pname in ("radioml_holdout", "drift_candidate", "drift_noise_only", "burst_candidate", "burst_noise_only",
                      "pooled_candidate", "pooled_noise_only"):
            idx = np.where(POPS[pname])[0]
            cls = [cells[near[i]][0] for i in idx]
            cel = [f"{cells[near[i]][0]} SNR{cells[near[i]][1]}" for i in idx]
            mc_ = max(set(cls), key=lambda c: (cls.count(c), c))
            ml_ = max(set(cel), key=lambda c: (cel.count(c), c))
            row = {"layer": L, "population": pname, "n": len(idx), "compact_dim": d,
                   "dist_to_radioml_centroid_median": float(np.median(d_all[idx])),
                   "radioml_holdout_dist_p50": float(hold_p[0]), "radioml_holdout_dist_p95": float(hold_p[1]),
                   "radioml_holdout_dist_p99": float(hold_p[2]),
                   "percentile_vs_radioml_holdout_median": float(np.median(np.searchsorted(hold_d, d_all[idx], side="right") / len(hold_d) * 100)),
                   "frac_beyond_radioml_holdout_p99": float(np.mean(d_all[idx] > hold_p[2])),
                   "nearest_radioml_reference_class_mode": mc_, "nearest_radioml_reference_class_mode_share": cls.count(mc_) / len(cls),
                   "nearest_radioml_reference_cell_mode": ml_, "nearest_radioml_reference_cell_mode_share": cel.count(ml_) / len(cel),
                   "dist_to_nearest_radioml_cell_centroid_median": float(np.median(dnear[idx])),
                   "radioml_holdout_dist_to_nearest_cell_median": float(np.median(dnear[m_hold])),
                   "cosine_similarity_to_radioml_centroid_raw_median": float(np.nanmedian(cos_all[idx])),
                   "mahalanobis_status": "available (Ledoit-Wolf shrinkage)" if mah_ok else f"unavailable (condition number {cond:.3g})",
                   "ledoit_wolf_shrinkage": shrink, "covariance_condition_number": cond,
                   "mahalanobis_median": float(np.median(mah[idx])) if mah_ok else None,
                   "radioml_holdout_mahalanobis_p99": hold_m99 if mah_ok else None,
                   "frac_beyond_radioml_holdout_mahalanobis_p99": float(np.mean(mah[idx] > hold_m99)) if mah_ok else None,
                   "radioml_holdout_nearest_centroid_descriptive_agreement": agree_cls if pname == "radioml_holdout" else None,
                   "note": ("nearest RadioML reference class / cell = proximity in this layer's representation only; "
                            "not a modulation identity" if pname != "radioml_holdout" else
                            "RadioML held-out calibration (indices 25..49); agreement is descriptive, not modulation accuracy")}
            ood_rows.append(row)
            ood_index[(L, pname)] = row
        # PCA (fit on RadioML fit subset)
        U, S, Vt = np.linalg.svd(Rf - cen, full_matrices=False)
        evr = (S ** 2 / (S ** 2).sum())[:3].tolist()
        P = (R - cen) @ Vt[:3].T
        pca_meta[L] = {"explained_variance_ratio_pc1_3": evr, "fit_population": "radioml_fit", "fit_n": int(m_fit.sum())}
        for i, s in enumerate(samples):
            pca_rows.append({"layer": L, "sample_id": s["sample_id"], "population": s["population"], "scenario": s["scenario"],
                             "radioml_mod_reference_label": s["radioml_mod"], "snr_db": s["snr_db"],
                             "pc1": round(float(P[i, 0]), 6), "pc2": round(float(P[i, 1]), 6), "pc3": round(float(P[i, 2]), 6)})
        svg_pca(out_dir / "figures" / f"pca_{L}.svg", f"{L}: PCA fit on RadioML fit subset",
                [(P[i, 0], P[i, 1], mods.index(samples[i]["radioml_mod"])) for i in np.where(m_rml)[0]],
                {nm: [(P[i, 0], P[i, 1]) for i in np.where(POPS[pk])[0]] for nm, pk in
                 (("drift candidate", "drift_candidate"), ("drift noise-only", "drift_noise_only"),
                  ("burst candidate", "burst_candidate"), ("burst noise-only", "burst_noise_only"))}, mods, evr)
        # optional diagnostic linear probe (candidate vs noise-only only)
        for setting in ("drift_cv", "burst_cv", "drift_to_burst", "burst_to_drift"):
            for control in (False, True):
                rng = np.random.default_rng(PERM_SEED + li)
                def labels_for(sc):
                    ix = np.where(((pop == "candidate") | (pop == "noise_only")) & (scen == sc))[0]
                    y = (pop[ix] == "candidate").astype(float)
                    if control:   # chunk-level label shuffle (fixed seed): reference level for a label-free probe
                        gs = sorted(set(grp[ix]))
                        gl = {g: y[grp[ix] == g][0] for g in gs}
                        perm = rng.permutation(len(gs))
                        gl2 = {g: gl[gs[perm[k]]] for k, g in enumerate(gs)}
                        y = np.array([gl2[g] for g in grp[ix]])
                    return ix, y
                if setting.endswith("_cv"):
                    sc = "drift_candidate" if setting.startswith("drift") else "burst_candidate"
                    ix, y = labels_for(sc)
                    tch = {g: float(g.split("|t")[1]) for g in set(grp[ix])}
                    fold = {}
                    for want in (1.0, 0.0):
                        gs = [g for g in tch if y[grp[ix] == g][0] == want]
                        fm = contiguous_folds([tch[g] for g in gs], PROBE_FOLDS)
                        fold.update({g: fm[tch[g]] for g in gs})
                    f_arr = np.array([fold[g] for g in grp[ix]])
                    score = np.zeros(len(ix))
                    for k in range(PROBE_FOLDS):
                        tr_, te_ = f_arr != k, f_arr == k
                        if te_.sum() == 0 or len(set(y[tr_])) < 2:
                            continue
                        mu_, sd_, kp = zscore_fit(A[ix][tr_])
                        th = fit_logreg(((A[ix][tr_] - mu_) / sd_)[:, kp], y[tr_], PROBE_L2)
                        score[te_] = ((A[ix][te_] - mu_) / sd_)[:, kp] @ th[1:] + th[0]
                    yt, ys = y, score
                    ntr = len(ix)
                else:
                    a_sc = "drift_candidate" if setting.startswith("drift") else "burst_candidate"
                    b_sc = "burst_candidate" if a_sc == "drift_candidate" else "drift_candidate"
                    ia, ya = labels_for(a_sc)
                    ib, yb = labels_for(b_sc)
                    mu_, sd_, kp = zscore_fit(A[ia])
                    th = fit_logreg(((A[ia] - mu_) / sd_)[:, kp], ya, PROBE_L2)
                    yt, ys = yb, ((A[ib] - mu_) / sd_)[:, kp] @ th[1:] + th[0]
                    ntr = len(ia)
                yp = (ys > 0).astype(float)
                bacc = 0.5 * (np.mean(yp[yt == 1] == 1) + np.mean(yp[yt == 0] == 0))
                probe_rows.append({"layer": L, "probe_setting": setting, "label_control": "chunk_shuffled_labels" if control else "real_candidate_noise_labels",
                                   "n_train_or_total": ntr, "n_eval": len(yt), "n_eval_candidate": int(yt.sum()), "n_eval_noise_only": int((1 - yt).sum()),
                                   "balanced_accuracy": float(bacc), "roc_auc": auc(yt, ys),
                                   "cv": (f"{PROBE_FOLDS}-fold, chunk-grouped contiguous-time folds, stratified by candidate/noise-only"
                                          if setting.endswith("_cv") else "train one scenario, evaluate the other (no scenario leakage)"),
                                   "model": f"L2 logistic regression (lambda={PROBE_L2}), class-balanced weights, z-score fit on training part",
                                   "note": "diagnostic probe only; not a detector, not a model result, not modulation classification"})

    # ---- prediction-level comparison
    pred_rows = {}
    for cname, (pc, pn) in COMPS.items():
        ic, inn = np.where(POPS[pc])[0], np.where(POPS[pn])[0]
        cc = {k: int((pred1[ic] == k).sum()) for k in range(11)}
        cn = {k: int((pred1[inn] == k).sum()) for k in range(11)}
        tvd = 0.5 * sum(abs(cc[k] / len(ic) - cn[k] / len(inn)) for k in range(11))
        ms = 0.5 * float(np.abs(probs[ic].mean(0) - probs[inn].mean(0)).sum())
        tc, tn = max(cc, key=cc.get), max(cn, key=cn.get)
        pred_rows[cname] = {"prediction_tv": tvd, "mean_softmax_tv": ms, "candidate_top_class": classes[tc],
                            "candidate_top_share": cc[tc] / len(ic), "noise_top_class": classes[tn], "noise_top_share": cn[tn] / len(inn),
                            "candidate_counts": {classes[k]: v for k, v in cc.items() if v},
                            "noise_counts": {classes[k]: v for k, v in cn.items() if v}}

    # ---- transition summary + pre-registered decision
    trans_rows = []
    pr = DECISION_RULE["present"]
    decision = {"per_scenario": {}}
    for cname in ("drift", "burst", "pooled"):
        Hs = {L: sep_index[(L, cname)]["energy_coefficient_H"] for L in ALL_LAYERS}
        ps = {L: sep_index[(L, cname)]["energy_perm_p"] for L in ALL_LAYERS}
        present = {L: Hs[L] >= pr["H_min"] and ps[L] <= pr["perm_p_max"] for L in ALL_LAYERS}
        H_in = Hs["L0_input_iq"]
        pc, pn = COMPS[cname]
        for order, L in enumerate(ALL_LAYERS):
            prior = [Hs[x] for x in LAYER_IDS[1:LAYER_IDS.index(L)]] if L in LAYER_IDS and LAYER_IDS.index(L) > 1 else []
            row = {"comparison": cname, "stage_order": order, "stage": L, "energy_coefficient_H": Hs[L], "energy_perm_p": ps[L],
                   "separation_status": sep_index[(L, cname)]["separation_status"],
                   "H_ratio_to_max_prior_awn_layers": (Hs[L] / max(prior)) if prior and max(prior) > 0 else None,
                   "H_ratio_to_L0_input": (Hs[L] / H_in) if H_in > 0 else None,
                   "mmd2_unbiased_rbf": sep_index[(L, cname)]["mmd2_unbiased_rbf"], "mmd_perm_p": sep_index[(L, cname)]["mmd_perm_p"],
                   "standardized_centroid_separation": sep_index[(L, cname)]["standardized_centroid_separation"],
                   "candidate_frac_beyond_radioml_p99": ood_index[(L, pc)]["frac_beyond_radioml_holdout_p99"],
                   "noise_frac_beyond_radioml_p99": ood_index[(L, pn)]["frac_beyond_radioml_holdout_p99"],
                   "note": "input reference, not an AWN layer" if L == "R0_input_handcrafted" else ""}
            trans_rows.append(row)
        pdr = pred_rows[cname]
        trans_rows.append({"comparison": cname, "stage_order": len(ALL_LAYERS), "stage": "argmax_prediction",
                           "prediction_tv": pdr["prediction_tv"], "mean_softmax_tv": pdr["mean_softmax_tv"],
                           "candidate_top_class": pdr["candidate_top_class"], "candidate_top_share": pdr["candidate_top_share"],
                           "noise_top_class": pdr["noise_top_class"], "noise_top_share": pdr["noise_top_share"],
                           "note": "prediction distribution; class names are AWN output labels, not identities"})
        em = EARLY + MID
        peak_em = max(Hs[x] for x in em)
        peak_emp = max(Hs[x] for x in em + [PRE])
        r = DECISION_RULE["marked_reduction_ratio"]
        pc_rule = DECISION_RULE["prediction_collapse"]
        collapse = ((pdr["candidate_top_share"] >= pc_rule["top_share_min"] and pdr["noise_top_share"] >= pc_rule["top_share_min"]
                     and pdr["candidate_top_class"] == pdr["noise_top_class"]) or pdr["prediction_tv"] < pc_rule["or_prediction_tv_below"])
        oc = {L: ood_index[(L, pc)]["frac_beyond_radioml_holdout_p99"] for L in LAYER_IDS}
        on = {L: ood_index[(L, pn)]["frac_beyond_radioml_holdout_p99"] for L in LAYER_IDS}
        far_layers = [L for L in LAYER_IDS[1:] if oc[L] >= 0.5 and on[L] >= 0.5]
        dc, dn = ood_index[(PRE, pc)]["dist_to_nearest_radioml_cell_centroid_median"], ood_index[(PRE, pn)]["dist_to_nearest_radioml_cell_centroid_median"]
        decision["per_scenario"][cname] = {
            "H_by_layer": Hs, "present_by_layer": present, "peak_early_mid_H": peak_em,
            "peak_early_mid_layer": max(em, key=lambda x: Hs[x]),
            "pre_classifier_H": Hs[PRE], "logits_H": Hs[LOGITS],
            "pre_classifier_marked_reduction": Hs[PRE] <= r * peak_em,
            "logits_marked_reduction": Hs[LOGITS] <= r * peak_emp, "prediction_collapse": collapse,
            "case_A": (not any(present[x] for x in EARLY)) and not any(present[x] for x in LAYER_IDS),
            "case_B": any(present[x] for x in em) and (Hs[PRE] <= r * peak_em or Hs[LOGITS] <= r * peak_emp),
            "phrase_separation_present_before_classifier_but_reduced_at_output": present[PRE] and (Hs[LOGITS] <= r * peak_emp or collapse),
            "case_C": oc[PRE] >= 0.5 and on[PRE] >= 0.5 and len(far_layers) >= len(LAYER_IDS[1:]) / 2,
            "case_C_far_layers": far_layers,
            "case_D": dc <= 0.8 * dn, "pre_classifier_nearest_cell_dist_candidate": dc, "pre_classifier_nearest_cell_dist_noise": dn}
    agg = {}
    for k in ("case_A", "case_B", "case_C", "case_D", "phrase_separation_present_before_classifier_but_reduced_at_output"):
        v = [decision["per_scenario"][s][k] for s in DECISION_RULE["primary_comparisons"]]
        agg[k] = "holds" if all(v) else ("partial" if any(v) else "does_not_hold")
    decision["aggregate"] = agg
    steps = []
    if agg["case_C"] != "does_not_hold":
        steps.append("controlled labelled real-RF capture")
    if agg["case_B"] != "does_not_hold":
        steps.append("model / classifier adaptation investigation (needs labelled real-RF reference data)")
    if agg["case_A"] != "does_not_hold":
        steps.append("input representation redesign / input-domain mismatch investigation")
    if not steps:
        steps.append("other: no pre-registered case holds")
    decision["next_step_by_rule"] = steps
    log(f"decision: {agg} -> {steps}")

    write_csv(out_dir / "representation_summary.csv", rep_rows)
    write_csv(out_dir / "candidate_noise_layer_separation.csv", sep_rows)
    write_csv(out_dir / "radioml_ood_by_layer.csv", ood_rows)
    write_csv(out_dir / "classifier_transition_summary.csv", trans_rows)
    write_csv(out_dir / "pca_coordinates.csv", pca_rows)
    write_csv(out_dir / "optional_linear_probe.csv", probe_rows)
    if args.save_npz:
        keep_l = ["L5_pooled_concat", "L6_post_se", "L7_pre_classifier", "L8_logits"]
        np.savez_compressed(out_dir / "representations.npz", sample_id=np.array([s["sample_id"] for s in samples]),
                            population=pop, scenario=scen, **{L: F[L].astype(np.float32) for L in keep_l})

    # ---- figures
    cats = ALL_LAYERS
    svg_cat_lines(out_dir / "figures" / "fig_separation_H_by_layer.svg", "candidate vs noise-only energy coefficient H by layer",
                  "H", cats, [(c, [sep_index[(L, c)]["energy_coefficient_H"] for L in cats]) for c in ("drift", "burst", "pooled")],
                  hline=DECISION_RULE["present"]["H_min"])
    svg_cat_lines(out_dir / "figures" / "fig_ood_frac_beyond_p99_by_layer.svg",
                  "fraction beyond RadioML held-out p99 distance (RadioML-fit z space)", "fraction", cats,
                  [(p, [ood_index[(L, p)]["frac_beyond_radioml_holdout_p99"] for L in cats])
                   for p in ("drift_candidate", "drift_noise_only", "burst_candidate", "burst_noise_only", "radioml_holdout")])
    svg_cat_lines(out_dir / "figures" / "fig_probe_auc_by_layer.svg", "diagnostic linear probe ROC-AUC (supplementary)", "ROC-AUC", cats,
                  [(f"{s}{' (shuffled)' if c else ''}", [next(r["roc_auc"] for r in probe_rows if r["layer"] == L and r["probe_setting"] == s
                                                            and (r["label_control"] != "real_candidate_noise_labels") == c) for L in cats])
                   for s in ("drift_cv", "burst_cv", "drift_to_burst", "burst_to_drift") for c in (False, True)], hline=0.5)
    figs = sorted(str(p.relative_to(out_dir)) for p in (out_dir / "figures").glob("*.svg"))

    # ---- validation
    log("streaming SHA-256 of raw IQ ...")
    raw_sha = sha256_file(iq_path)
    iq_stat1 = os.stat(iq_path)
    prot1 = protected_state(out_dir)
    checks["raw_iq_unchanged"] = (raw_sha == prev_man["capture"]["file_sha256_streamed"] and iq_stat0.st_size == iq_stat1.st_size
                                  and iq_stat0.st_mtime_ns == iq_stat1.st_mtime_ns)
    checks["previous_results_unchanged"] = prot0["results_tree"] == prot1["results_tree"] and len(prot0["results_tree"]) > 0
    checks["previous_scripts_unchanged"] = prot0["existing_script_sha256"] == prot1["existing_script_sha256"]
    checks["external_awn_unchanged"] = (prot0["awn_submodule_head"] == prot1["awn_submodule_head"] and prot1["awn_submodule_status"] == "")
    checks["external_adversarial_rf_unchanged"] = (prot0["adversarial_rf_head"] == prot1["adversarial_rf_head"] and prot1["adversarial_rf_status"] == "")
    checks["checkpoint_unchanged"] = prot0["checkpoint_sha256"] == prot1["checkpoint_sha256"] == EXPECTED_CHECKPOINT_SHA256
    checks["tracked_modifications_preserved"] = prot0["git_diff_sha256"] == prot1["git_diff_sha256"]
    checks["no_attack"] = not any(m in sys.modules for m in ("src.adapters.attack_adapter", "torchattacks", "src.adapters.iq_difgsm"))
    checks["no_defense"] = not any(m in sys.modules for m in ("src.adapters.topk_adapter", "util.defense"))
    checks["no_retraining"] = bool(state_hash(model) == state0 and not model.training)   # no optimizer is created anywhere
    checks["no_fabricated_labels"] = all(s["radioml_mod"] is None for s in samples if s["population"] in ("candidate", "noise_only"))
    checks["pca_fit_population_radioml_only"] = all(v["fit_population"] == "radioml_fit" for v in pca_meta.values())
    core = ["raw_iq_unchanged", "previous_results_unchanged", "previous_scripts_unchanged", "external_awn_unchanged",
            "external_adversarial_rf_unchanged", "checkpoint_unchanged", "tracked_modifications_preserved", "real_awn_backend_loaded",
            "hook_parity_small_set", "hooks_do_not_change_logits", "hooks_do_not_change_predictions", "model_state_unchanged_by_hooks",
            "hooks_removed", "deterministic_sample_reconstruction", "radioml_dataset_hash_unchanged", "same_preprocessing_policy",
            "candidate_noise_controls_preserved", "no_attack", "no_defense", "no_retraining", "no_fabricated_labels", "no_nan_inf",
            "checkpoint_module_paths_exist_in_source_model", "real_rf_predictions_match_previous_round",
            "symbol_rate_script_hash_matches_previous_round", "pca_fit_population_radioml_only", "hooked_logits_layer_equals_model_output"]
    failed = [k for k in core if not checks.get(k)]
    checks = py(checks)
    val = {"overall": "PASS" if not failed else "FAIL", "failed_checks": failed, **checks,
           "hook_parity": parity, "raw_iq_sha256_streamed": raw_sha, "n_candidate": n_c, "n_noise_only": n_n,
           "n_radioml": int(m_rml.sum()), "per_scenario_counts": per_sc}
    (out_dir / "validation.json").write_text(json.dumps(val, indent=2, default=str))
    man = {
        "title": "AWN internal representation diagnostic (real-RF candidate / noise-only / RadioML reference)",
        "script": "experiments/diagnose_awn_internal_representation.py", "script_sha256": sha256_file(Path(__file__)),
        "started": started, "finished": _dt.datetime.now().isoformat(), "wall_clock_s": time.perf_counter() - t_start,
        "python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__,
        "awn": awn_info, "checkpoint": cli["checkpoint"], "preprocessing_policy": POLICY,
        "preprocessing": {"real_rf": "previous rounds' ChannelFrontEnd chunk -> 128-sample window at segment_start -> "
                                     "apply_awn_preprocess(radioml-native, no rescaling) -> to_awn_input [1,2,128] float32",
                          "radioml": "data[(mod,snr)][idx] -> complex64 -> apply_awn_preprocess(radioml-native) -> to_awn_input; "
                                     "verified bitwise identical to the stored [2,128] sample"},
        "inference": "batch size 1, torch.no_grad, model.eval(); pass 1 = AWNModelAdapter.infer (no hooks); pass 2 = same model with hooks",
        "decision_rule": DECISION_RULE, "decision": py(decision), "checkpoints": inv["checkpoints"], "pca": pca_meta,
        "prediction_level": py(pred_rows), "handcrafted_input_reference_features": hc_names,
        "radioml_subset": {"mods": mods, "snrs": RADIOML_SNRS, "fit_indices": [0, 24], "holdout_indices": [25, 49]},
        "sources": {"segment_manifest_sha256": sha256_file(ATTACK_RUN_DIR / "segment_manifest.csv"),
                    "awn_predictions_sha256": sha256_file(PREV_DIR / "awn_predictions.csv"),
                    "chunk_sensing_timeline_sha256": sha256_file(PREV_DIR / "chunk_sensing_timeline.csv"),
                    "symbol_rate_sps_alignment_results_sha256": sha256_file(SR_RUN_DIR / "sps_alignment_results.csv"),
                    "radioml_dataset_sha256": rml_sha},
        "protected_state_before": {k: v for k, v in prot0.items() if k != "results_tree"},
        "protected_state_after": {k: v for k, v in prot1.items() if k != "results_tree"},
        "results_files_checked": len(prot0["results_tree"]), "figures": figs,
        "outputs": sorted(p.name for p in out_dir.iterdir() if p.is_file()),
        "not_done": ["no attack", "no Top-K defense", "no retraining / fine-tuning / domain adaptation training",
                     "no architecture or checkpoint change", "no modulation label for real-RF", "no zip / commit / push"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=2, default=str))
    finalize_summary(out_dir)
    log(f"done in {time.perf_counter() - t_start:.1f} s; overall={json.loads((out_dir / 'validation.json').read_text())['overall']}")
    _LOG.close()
    return 0


# --------------------------------------------------------------------------- meeting summary
def _rd(p: Path) -> List[dict]:
    return list(csv.DictReader(open(p)))


def _g(v, nd=3) -> str:
    v = fnum(v) if v not in (None, "") else None
    return "N/A" if v is None else f"{v:.{nd}g}"


def _p(v) -> str:
    v = fnum(v) if v not in (None, "") else None
    return "N/A" if v is None else f"{100 * v:.1f}%"


CASE_ZH = {"holds": "成立（兩個場景）", "partial": "部分成立（僅一個場景）", "does_not_hold": "不成立"}


def build_summary(out_dir: Path) -> str:
    man = json.loads((out_dir / "manifest.json").read_text())
    val = json.loads((out_dir / "validation.json").read_text())
    sep = _rd(out_dir / "candidate_noise_layer_separation.csv")
    ood = _rd(out_dir / "radioml_ood_by_layer.csv")
    probe = _rd(out_dir / "optional_linear_probe.csv")
    dec = man["decision"]
    agg = dec["aggregate"]
    layers = ["R0_input_handcrafted"] + LAYER_IDS
    S = {(r["layer"], r["comparison"]): r for r in sep}
    O = {(r["layer"], r["population"]): r for r in ood}
    pl = man["prediction_level"]
    out: List[str] = []
    a = out.append
    a("# AWN 內部 representation 診斷：real-RF candidate、noise-only 與 RadioML reference")
    a("")
    a(f"結果目錄：`{out_dir.relative_to(REPO_ROOT) if REPO_ROOT in out_dir.parents else out_dir}`；validation：**{val['overall']}**。")
    a("本輪只讀取固定 checkpoint 的中間層輸出，沒有 attack、defense、retraining 或任何模型修改。"
      "real-RF 沒有調變標註；文中的 RadioML 類別名稱只表示「nearest RadioML reference class」，不代表訊號身分。")
    a("")
    a("## 方法摘要")
    a("")
    a(f"- 樣本：candidate {val['n_candidate']} 個、noise-only {val['n_noise_only']} 個（與前兩輪相同，segment SHA-256 全數一致），"
      f"RadioML {val['n_radioml']} 個（11 類 × SNR -20/-6/6/18 × index 0..49；0..24 作 fit，25..49 作 held-out 校準）。全部使用 radioml-native。")
    a(f"- Hook：{len(LAYER_IDS)} 個 checkpoint（L0 輸入到 L8 logits），另加 R0 手工輸入特徵作輸入端參考。hook 前後 logits 逐位元相同："
      f"{val['hooks_do_not_change_logits']}。")
    a("- 分離度量：energy coefficient H（0 代表兩分布相同，與尺度無關），標準化只用 candidate 與 noise-only 合併的平均與標準差；"
      f"顯著性用 chunk 層級 permutation（{N_PERM} 次）。預先登錄：H ≥ {DECISION_RULE['present']['H_min']} 且 p ≤ "
      f"{DECISION_RULE['present']['perm_p_max']} 記為 present。")
    a("")
    a("## 各層分離度（candidate vs noise-only）")
    a("")
    a("| 層 | Drift H | Drift p | Drift 狀態 | Burst H | Burst p | Burst 狀態 | Pooled H |")
    a("|---|---|---|---|---|---|---|---|")
    for L in layers:
        d, b, p = S[(L, "drift")], S[(L, "burst")], S[(L, "pooled")]
        a(f"| {L} | {_g(d['energy_coefficient_H'])} | {_g(d['energy_perm_p'])} | {d['separation_status']} | {_g(b['energy_coefficient_H'])} | "
          f"{_g(b['energy_perm_p'])} | {b['separation_status']} | {_g(p['energy_coefficient_H'])} |")
    a("")
    a("| 場景 | prediction TV | mean-softmax TV | candidate 最多的輸出類別（比例） | noise-only 最多的輸出類別（比例） |")
    a("|---|---|---|---|---|")
    for c in ("drift", "burst", "pooled"):
        r = pl[c]
        a(f"| {c} | {_g(r['prediction_tv'])} | {_g(r['mean_softmax_tv'])} | {r['candidate_top_class']}（{_p(r['candidate_top_share'])}） | "
          f"{r['noise_top_class']}（{_p(r['noise_top_share'])}） |")
    a("")
    a("## 相對 RadioML manifold 的位置")
    a("")
    a("距離在 RadioML fit 子集標準化的空間計算；「超出 p99 比例」= 到 RadioML centroid 的距離大於 RadioML held-out 第 99 百分位的樣本比例"
      "（RadioML held-out 本身約 1%）。")
    a("")
    a("| 層 | Drift cand | Drift noise | Burst cand | Burst noise | Drift cand 最近 reference cell（比例） | Drift noise 最近 reference cell（比例） | Mahalanobis |")
    a("|---|---|---|---|---|---|---|---|")
    for L in layers:
        dc, dn, bc, bn = (O[(L, x)] for x in ("drift_candidate", "drift_noise_only", "burst_candidate", "burst_noise_only"))
        a(f"| {L} | {_p(dc['frac_beyond_radioml_holdout_p99'])} | {_p(dn['frac_beyond_radioml_holdout_p99'])} | "
          f"{_p(bc['frac_beyond_radioml_holdout_p99'])} | {_p(bn['frac_beyond_radioml_holdout_p99'])} | "
          f"{dc['nearest_radioml_reference_cell_mode']}（{_p(dc['nearest_radioml_reference_cell_mode_share'])}） | "
          f"{dn['nearest_radioml_reference_cell_mode']}（{_p(dn['nearest_radioml_reference_cell_mode_share'])}） | "
          f"{dc['mahalanobis_status'].split(' (')[0]} |")
    a("")
    a("## 六個問題")
    a("")
    # Q1
    pres = {c: [L for L in LAYER_IDS if S[(L, c)]["separation_status"] == "present"] for c in ("drift", "burst")}
    a("**1. candidate 與 noise-only 在 AWN 哪些層仍有 representation 差異？**")
    a("")
    for c in ("drift", "burst"):
        a(f"- {c}：達 present 的 AWN 層為 {', '.join(pres[c]) if pres[c] else '無'}；"
          f"輸入端參考 R0 為 {S[('R0_input_handcrafted', c)]['separation_status']}（H = {_g(S[('R0_input_handcrafted', c)]['energy_coefficient_H'])}）。")
    a("")
    # Q2
    a("**2. separation 是在哪個階段下降？**")
    a("")
    for c in ("drift", "burst"):
        ps = dec["per_scenario"][c]
        a(f"- {c}：early/mid 層 H 峰值在 {ps['peak_early_mid_layer']}（{_g(ps['peak_early_mid_H'])}）；"
          f"pre-classifier（L7）H = {_g(ps['pre_classifier_H'])}，logits（L8）H = {_g(ps['logits_H'])}。"
          f"依預先登錄門檻（≤ {DECISION_RULE['marked_reduction_ratio']} × 峰值），L7 明顯下降：{'是' if ps['pre_classifier_marked_reduction'] else '否'}；"
          f"L8 明顯下降：{'是' if ps['logits_marked_reduction'] else '否'}；prediction collapse：{'是' if ps['prediction_collapse'] else '否'}。"
          f"L1 至 L8 的 H 範圍為 {_g(min(ps['H_by_layer'][x] for x in LAYER_IDS[1:]))} 至 {_g(max(ps['H_by_layer'][x] for x in LAYER_IDS[1:]))}。")
    a("")
    # Q3
    a("**3. candidate / noise-only 相對 RadioML manifold 的位置如何？**")
    a("")
    for c in ("drift", "burst"):
        ps = dec["per_scenario"][c]
        oc, on = O[(PRE, f"{c}_candidate")], O[(PRE, f"{c}_noise_only")]
        a(f"- {c}：在 L7，candidate 超出 RadioML p99 的比例 {_p(oc['frac_beyond_radioml_holdout_p99'])}，noise-only {_p(on['frac_beyond_radioml_holdout_p99'])}；"
          f"兩者皆 ≥ 50% 的 AWN 層：{', '.join(ps['case_C_far_layers']) if ps['case_C_far_layers'] else '無'}。"
          f"L7 的 nearest RadioML reference cell：candidate {oc['nearest_radioml_reference_cell_mode']}（{_p(oc['nearest_radioml_reference_cell_mode_share'])}），"
          f"noise-only {on['nearest_radioml_reference_cell_mode']}（{_p(on['nearest_radioml_reference_cell_mode_share'])}）；"
          f"到最近 cell centroid 的中位距離 candidate {_g(ps['pre_classifier_nearest_cell_dist_candidate'])}、noise-only {_g(ps['pre_classifier_nearest_cell_dist_noise'])}"
          f"（RadioML held-out 為 {_g(oc['radioml_holdout_dist_to_nearest_cell_median'])}）。這只是 representation 上的接近程度，不是調變身分。")
    a("")
    # Q4
    a("**4. classifier output collapse 是否已在 pre-classifier 前發生？**")
    a("")
    for c in ("drift", "burst"):
        ps = dec["per_scenario"][c]
        pre_present = ps["present_by_layer"][PRE]
        H7, H8 = _g(ps["H_by_layer"][PRE]), _g(ps["H_by_layer"][LOGITS])
        p7, p8 = _g(S[(PRE, c)]["energy_perm_p"]), _g(S[(LOGITS, c)]["energy_perm_p"])
        mtv = _g(pl[c]["mean_softmax_tv"])
        if not ps["prediction_collapse"]:
            txt = "prediction 未達預先登錄的 collapse 條件。"
        elif not ps["pre_classifier_marked_reduction"] and not ps["logits_marked_reduction"]:
            txt = (f"H 在 L7（{H7}，p = {p7}）與 L8 logits（{H8}，p = {p8}）都沒有明顯低於前面各層，mean-softmax TV 為 {mtv}，"
                   "但 argmax prediction 幾乎全部落在同一類。差異在 logits 仍然存在，collapse 出現在 argmax 決策這一步："
                   "candidate 與 noise-only 的 logits 位移沒有跨過同一個決策邊界。L7 之前沒有發生 collapse。")
            if not pre_present:
                txt += f"（本場景 L7 的 permutation p 未達 {DECISION_RULE['present']['perm_p_max']}，chunk 數少，檢定力有限。）"
        elif ps["pre_classifier_marked_reduction"]:
            txt = f"L7 的 H（{H7}）已低於 early/mid 峰值的一半，差異縮小在最後一層 Linear 之前就已發生。"
        else:
            txt = f"L7 的 H（{H7}）未明顯下降，但 L8 logits（{H8}）明顯下降，差異縮小發生在最後一層 Linear。"
        a(f"- {c}：{txt}")
    a(f"- 預先登錄的描述語句「separation present before classifier but reduced at the classifier output」：{CASE_ZH[agg['phrase_separation_present_before_classifier_but_reduced_at_output']]}。"
      "即使成立，也不代表 classifier 是唯一原因。")
    a("")
    # Q5
    a("**5. 是否有足夠證據支持進入 model/domain adaptation？**")
    a("")
    a(f"- Case A（輸入／domain mismatch）：{CASE_ZH[agg['case_A']]}；Case B（model／classifier adaptation）：{CASE_ZH[agg['case_B']]}；"
      f"Case C（需要有標註或受控的 real-RF reference）：{CASE_ZH[agg['case_C']]}；Case D（只描述 representation proximity）：{CASE_ZH[agg['case_D']]}。")
    if agg["case_B"] != "does_not_hold" and agg["case_C"] != "does_not_hold":
        a("- 數據支持「內部 representation 有可分資訊、但輸出端被壓縮」以及「real-RF 落在 RadioML manifold 之外」兩點，方向上指向 adaptation；"
          "但 adaptation 需要可信標註，本輪沒有任何 real-RF 標註，因此尚不足以直接開始 adaptation 訓練。")
    elif agg["case_B"] != "does_not_hold":
        a("- 數據指向 model／classifier 階段，但 adaptation 需要可信標註的 real-RF 資料，本輪無法提供。")
    elif agg["case_C"] != "does_not_hold":
        a("- real-RF 落在 RadioML manifold 之外，但各層分離沒有呈現預先登錄的「先有後降」型態；直接做 model adaptation 的依據不足。")
    else:
        a("- 預先登錄的條件都沒有成立，尚無足夠依據進入 adaptation。")
    a("")
    # Q6
    a("**6. 下一步需要什麼？（依預先登錄規則產生）**")
    a("")
    zh = {"controlled labelled real-RF capture": "受控、有標註的 real-RF capture（已知發射端與調變的錄波），作為任何 adaptation 的前提",
          "model / classifier adaptation investigation (needs labelled real-RF reference data)": "model／classifier adaptation investigation（需先有上一項的標註資料）",
          "input representation redesign / input-domain mismatch investigation": "input representation redesign／輸入 domain mismatch 調查",
          "other: no pre-registered case holds": "其他：預先登錄條件均不成立，需重新定義問題"}
    for i, s in enumerate(dec["next_step_by_rule"], 1):
        a(f"{i}. {zh.get(s, s)}")
    a("")
    a("## 補充：diagnostic linear probe（不作正式結論）")
    a("")
    a("candidate vs noise-only 的 L2 logistic regression，chunk 分組、依時間連續切 5 fold；跨場景設定為一個場景訓練、另一場景評估。"
      "對照組為 chunk 層級打亂標籤。它只量化 representation 是否含可線性分離的資訊，不是 detector，也不是模型成果；"
      "candidate 與 noise-only 來自不同時間的 chunk，probe 也可能利用錄波時間相關的差異。")
    a("")
    a("| 層 | drift CV AUC | 打亂對照 | burst CV AUC | 打亂對照 | drift→burst AUC | burst→drift AUC |")
    a("|---|---|---|---|---|---|---|")
    P = {(r["layer"], r["probe_setting"], r["label_control"]): r for r in probe}
    for L in layers:
        g = lambda s, c="real_candidate_noise_labels": _g(P[(L, s, c)]["roc_auc"])
        a(f"| {L} | {g('drift_cv')} | {g('drift_cv', 'chunk_shuffled_labels')} | {g('burst_cv')} | {g('burst_cv', 'chunk_shuffled_labels')} | "
          f"{g('drift_to_burst')} | {g('burst_to_drift')} |")
    a("")
    a("## 限制")
    a("")
    a("- candidate 與 noise-only 取自不同 chunk（不同時間），任何層的差異也可能包含錄波時間相關的變化，不只是訊號有無。")
    a("- temporal 層的 compact representation 是每個 channel 在時間軸上的平均與標準差，會損失時間結構；這個摘要與類別無關，所有樣本一致。")
    a("- Drift 的 noise-only 只有 68 個視窗、Burst 只有 26 個，Burst candidate 只有 101 個，統計檢定力有限。")
    a("- 本輪結果不涉及任何調變、發射機或協定身分的判斷。")
    return "\n".join(out) + "\n"


def finalize_summary(out_dir: Path) -> None:
    text = build_summary(out_dir)
    hits = [t for t in BANNED_TERMS if t in text]
    ident = [t for t in IDENTITY_PHRASES if t in text]
    val = json.loads((out_dir / "validation.json").read_text())
    val["meeting_summary_wording_check"] = not hits
    val["meeting_summary_banned_terms_found"] = hits
    val["no_unsupported_modulation_identity"] = not ident
    failed = [k for k in val["failed_checks"] if k not in ("meeting_summary_wording_check", "no_unsupported_modulation_identity")]
    for k in ("meeting_summary_wording_check", "no_unsupported_modulation_identity"):
        if not val[k]:
            failed.append(k)
    val["failed_checks"] = failed
    val["overall"] = "PASS" if not failed else "FAIL"
    hist = val.setdefault("meeting_summary_generation_history", [])
    hist.append({"at": _dt.datetime.now().isoformat(), "script_sha256": sha256_file(Path(__file__)), "banned_terms_found": hits,
                 "identity_phrases_found": ident, "overall_after": val["overall"]})
    (out_dir / "validation.json").write_text(json.dumps(val, indent=2, default=str))
    man = json.loads((out_dir / "manifest.json").read_text())
    man["validation_overall"] = val["overall"]
    man["meeting_summary_generation"] = hist
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=2, default=str))
    (out_dir / "meeting_summary.md").write_text(build_summary(out_dir))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summary-only":
        finalize_summary(Path(sys.argv[2]))
        raise SystemExit(0)
    raise SystemExit(main())
