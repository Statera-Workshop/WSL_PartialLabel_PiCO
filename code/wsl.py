"""wsl.py - weakly supervised learning on Crop36 (anomaly, noisy labels, PU / partial labels), first-pass check (S).

    python p3/wsl.py --model deep_sad   # deep_sad devnet prenet feawad rosas | coteaching dividemix elr
                                        # confident_learning | nnpu pico
All labels are derived from the Crop36 ground truth (registry 14.10); the derivation is fixed (seed 777) and the
same for every model and seed.
- Weakly supervised anomaly detection: normal = Fashion classes. Unlabelled training set = Fashion train crops +
  2 % letter crops (contamination); 10 labelled anomalies (letter crops). Metric: test AUROC (letters anomalous).
  Pass: training loss decreased and AUROC >= 0.6 (Phase 1 anomaly rule).
- Noisy labels: Crop36 train labels with 40 % symmetric noise. Metric: clean test top-1. Reference: plain cross
  entropy on the noisy labels, same network and steps, trained in this job. Pass: loss decreased and above it.
- PU (nnPU): positive class = the most frequent class; half of its train crops labelled, the rest of the train set
  unlabelled; class prior from the unlabelled set. Metric: test F1 of the positive class. Reference: the same
  network treating unlabelled as negative (biased PN). Pass: loss decreased and F1 above it.
- Partial labels (PiCO): every train crop gets a candidate set {true label + 2 random others}. Metric: test top-1.
  Reference: the classifier-consistent loss -log sum_{candidates} p (Feng et al. 2020), same budget.
  Pass: loss decreased and above it.
Network: 4-block CNN (as in semisl.py). Compact Workshop implementations; deviations in NOTES / result.json.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import auroc, common, finish, loss_decreased, make_run, seed  # noqa: E402
from semisl import ClsNet, acc_of, strong_img, weak_img  # noqa: E402

NOTES = {
    "deep_sad": "Deep SAD (Ruff et al. 2020): bias-free CNN, centre = initial mean, unlabelled ||phi - c||^2, "
                "labelled anomalies eta / ||phi - c||^2 (eta 1)",
    "devnet": "DevNet (Pang et al. 2019): score network, deviation loss against N(0, 1) reference scores (5000), "
              "margin 5, balanced batches (labelled anomalies oversampled)",
    "prenet": "PReNet (Pang et al. 2023): pairwise relation network on concatenated features, targets 8 (a, a), "
              "4 (a, u), 0 (u, u); score = mean relation to 10 anomalies and 10 unlabelled crops",
    "feawad": "FEAWAD (Zhou et al. 2021): autoencoder pre-training, then an MLP on [latent, reconstruction error, "
              "normalised residual] trained with the deviation loss jointly with the reconstruction",
    "rosas": "RoSAS (Xu et al. 2023): mixed-contamination augmentation (mixtures of anomalies and unlabelled crops "
             "with continuous targets) + a consistency term; MSE on scores. Workshop: input-space mixing",
    "coteaching": "Co-teaching (Han et al. 2018): two networks exchange their small-loss samples; forget rate "
                  "ramps to the noise rate 0.4 over the first 10 % of steps",
    "dividemix": "DivideMix (Li et al. 2020) reduced: two networks, 2-component GMM on per-sample loss every 500 "
                 "steps (co-divide), label co-refinement on the clean part, co-guessing on the noisy part, MixUp "
                 "(alpha 4); 300-step CE warm-up",
    "elr": "ELR (Liu et al. 2020): cross entropy + lambda log(1 - <p, t>), t = EMA of predictions (beta 0.7, "
           "lambda 3)",
    "confident_learning": "Confident Learning (Northcutt et al. 2021): 4-fold out-of-sample probabilities (each "
                          "fold 1/5 of the budget), per-class thresholds, prune by noise rate, retrain on the rest "
                          "(logged loss = the final retraining)",
    "nnpu": "nnPU (Kiryo et al. 2017): non-negative PU risk with sigmoid loss, prior from the unlabelled set, "
            "gradient ascent on the negative part when it goes below zero (beta 0, gamma 1)",
    "pico": "PiCO (Wang et al. 2022): contrastive prototypes (embedding 64, momentum 0.99) + label disambiguation "
            "(pseudo-targets move towards the prototype class, phi 0.99) on candidate sets; Workshop: in-batch "
            "contrast (no queue)",
}
ANOM = ("deep_sad", "devnet", "prenet", "feawad", "rosas")
NOISY = ("coteaching", "dividemix", "elr", "confident_learning")


def batch_idx(rng, n, k, dev):
    return torch.from_numpy(rng.choice(n, k)).to(dev)


def deviation(s, y, margin=5.0):
    r = torch.randn(5000, device=s.device)
    dev = (s - r.mean()) / r.std()
    return ((1 - y) * dev.abs() + y * F.relu(margin - dev)).mean()


class Enc(nn.Module):
    def __init__(self, out=64, bias=True):
        super().__init__()
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 5, padding=2, bias=bias), nn.LeakyReLU(0.1),  # noqa: E731
                                       nn.MaxPool2d(2))
        self.f = nn.Sequential(c(1, 32), c(32, 64), c(64, 128), nn.Flatten(), nn.Linear(128 * 8 * 8, out, bias=bias))

    def forward(self, x):
        return self.f(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--max-min", type=float, default=120)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, meta = common.load_crops(dev)
    xtr, ytr = data["train"]
    xte, yte = data["test"]
    m = a.model
    run = make_run(f"wsl_{m}", "WSL_A", "S-train", a.max_min)
    fix = np.random.default_rng(777)                                       # fixed label derivation
    notes = NOTES[m]
    step = 0

    # ============================================================== weakly supervised anomaly detection
    if m in ANOM:
        normal = torch.tensor([meta["classes"].index(c) for c in meta["normal_classes"]], device=dev)
        is_n = torch.isin(ytr, normal).cpu().numpy()
        an_idx = np.where(~is_n)[0]
        lab_a = fix.choice(an_idx, 10, replace=False)
        rest = np.setdiff1d(an_idx, lab_a)
        cont = fix.choice(rest, int(0.02 * is_n.sum()), replace=False)
        xu = xtr[np.concatenate([np.where(is_n)[0], cont])]
        xa = xtr[lab_a]
        lab = (~torch.isin(yte, normal)).long().cpu().numpy()
        notes += f"; unlabelled {len(xu)} ({len(cont)} contaminating letters), 10 labelled anomalies"

        if m == "deep_sad":
            net = Enc(bias=False).to(dev)
            with torch.no_grad():
                c = torch.cat([net(xu[i:i + 1024]) for i in range(0, len(xu), 1024)]).mean(0)
                c[(c.abs() < 0.1)] = 0.1
            params = net.parameters()
        elif m in ("devnet", "rosas"):
            net = nn.Sequential(Enc(64), nn.ReLU(), nn.Linear(64, 1)).to(dev)
            params = net.parameters()
        elif m == "prenet":
            enc = Enc(64).to(dev)
            rel = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1)).to(dev)
            params = list(enc.parameters()) + list(rel.parameters())
        else:                                                              # feawad
            enc = Enc(16).to(dev)
            dec = nn.Sequential(nn.Linear(16, 128 * 8 * 8), nn.ReLU(), nn.Unflatten(1, (128, 8, 8)),
                                nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(64, 32, 4, 2, 1),
                                nn.ReLU(), nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Tanh()).to(dev)
            head = nn.Sequential(nn.Linear(16 + 1 + 16, 64), nn.ReLU(), nn.Linear(64, 1)).to(dev)
            params = list(enc.parameters()) + list(dec.parameters()) + list(head.parameters())
        opt = torch.optim.Adam(params, 1e-3, weight_decay=1e-6)
        half = a.bs // 2

        def feawad_score(x):
            z = enc(x)
            r = dec(z)
            e = (r - x).flatten(1)
            en = e.norm(dim=1, keepdim=True)
            return head(torch.cat([z, en, F.adaptive_avg_pool1d((e / en.clamp_min(1e-6))[:, None], 16)[:, 0]], 1))[:, 0], \
                F.mse_loss(r, x)

        pre = a.steps // 4 if m == "feawad" else 0
        for step in range(a.steps):
            u = xu[batch_idx(rng, len(xu), a.bs if m == "deep_sad" else half, dev)]
            an = xa[batch_idx(rng, len(xa), 8 if m == "deep_sad" else half, dev)]
            u, an = weak_img(u), weak_img(an)
            if m == "deep_sad":
                du = ((net(u) - c) ** 2).sum(1)
                da = ((net(an) - c) ** 2).sum(1)
                loss = du.mean() + (1.0 / (da + 1e-6)).mean()
            elif m == "devnet":
                sc = net(torch.cat([u, an]))[:, 0]
                y = torch.cat([torch.zeros(len(u)), torch.ones(len(an))]).to(dev)
                loss = deviation(sc, y)
            elif m == "rosas":
                lam = torch.rand(len(u), 1, 1, 1, device=dev)
                mix = lam * an + (1 - lam) * u
                x = torch.cat([u, an, mix])
                t = torch.cat([torch.zeros(len(u), device=dev), torch.ones(len(an), device=dev), lam.flatten()])
                sc = torch.sigmoid(net(x)[:, 0])
                cons = F.mse_loss(torch.sigmoid(net(weak_img(mix))[:, 0]), sc[-len(mix):].detach())
                loss = F.mse_loss(sc, t) + cons
            elif m == "prenet":
                eu, ea = enc(u), enc(an)
                k = len(eu) // 2
                pairs = torch.cat([torch.cat([ea, ea.roll(1, 0)], 1), torch.cat([ea[:k], eu[:k]], 1),
                                   torch.cat([eu[:k], eu[k:2 * k]], 1)])
                t = torch.cat([torch.full((len(ea),), 8.0), torch.full((k,), 4.0), torch.zeros(k)]).to(dev)
                loss = F.smooth_l1_loss(rel(pairs)[:, 0], t)
            else:
                if step < pre:
                    loss = F.mse_loss(dec(enc(u)), u)
                else:
                    sc, rec = feawad_score(torch.cat([u, an]))
                    y = torch.cat([torch.zeros(len(u)), torch.ones(len(an))]).to(dev)
                    loss = deviation(sc, y) + rec
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 25 == 0:
                run.log(step, **({"loss_pre": loss.item()} if step < pre else {"loss": loss.item()}))
            if run.out_of_time():
                break
        with torch.no_grad():
            if m == "deep_sad":
                net.eval()
                sc = torch.cat([((net(xte[i:i + 512]) - c) ** 2).sum(1) for i in range(0, len(xte), 512)])
            elif m in ("devnet", "rosas"):
                net.eval()
                sc = torch.cat([net(xte[i:i + 512])[:, 0] for i in range(0, len(xte), 512)])
            elif m == "prenet":
                enc.eval()
                ra = enc(xa)
                ru = enc(xu[torch.from_numpy(fix.choice(len(xu), 10, replace=False)).to(dev)])
                out = []
                for i in range(0, len(xte), 256):
                    e = enc(xte[i:i + 256])
                    s1 = rel(torch.cat([e[:, None].expand(-1, 10, -1), ra[None].expand(len(e), -1, -1)], 2))
                    s2 = rel(torch.cat([e[:, None].expand(-1, 10, -1), ru[None].expand(len(e), -1, -1)], 2))
                    out.append(torch.cat([s1, s2], 1).mean((1, 2)))
                sc = torch.cat(out)
            else:
                enc.eval()
                sc = torch.cat([feawad_score(xte[i:i + 512])[0] for i in range(0, len(xte), 512)])
        val = auroc(sc.float().cpu().numpy(), lab)
        conv = loss_decreased(run)
        ok = conv and val >= 0.6
        reason = "converged, AUROC above 0.6" if ok else ("no loss decrease" if not conv else "AUROC below 0.6")
        return finish(run, "pass" if ok else "fail", reason, "AUROC", val, 0.5, notes + f"; {step + 1} steps")

    # ============================================================== noisy labels
    if m in NOISY:
        flip = fix.random(len(ytr)) < 0.4
        noisy = ytr.cpu().numpy().copy()
        noisy[flip] = fix.integers(0, 36, flip.sum())                    # symmetric (may keep the true label)
        yn = torch.from_numpy(noisy).to(dev)
        rate = float((yn != ytr).float().mean())
        notes += f"; actual label noise {rate:.3f}"

        def new():
            n_ = ClsNet(36).to(dev)
            return n_, torch.optim.SGD(n_.parameters(), 0.02, momentum=0.9, weight_decay=5e-4)

        ref_net, ropt = new()
        g = np.random.default_rng(s + 1)
        for _ in range(a.steps):
            i = batch_idx(g, len(xtr), a.bs, dev)
            loss = F.cross_entropy(ref_net(weak_img(xtr[i]))[0], yn[i])
            ropt.zero_grad()
            loss.backward()
            ropt.step()
        ref = acc_of(ref_net, xte, yte)
        del ref_net
        if m == "coteaching":
            (n1, o1), (n2, o2) = new(), new()
            for step in range(a.steps):
                fr = 0.4 * min(1.0, step / (0.1 * a.steps))
                i = batch_idx(rng, len(xtr), a.bs, dev)
                x = weak_img(xtr[i])
                l1 = F.cross_entropy(n1(x)[0], yn[i], reduction="none")
                l2 = F.cross_entropy(n2(x)[0], yn[i], reduction="none")
                k = int((1 - fr) * len(i))
                s1, s2 = l1.argsort()[:k], l2.argsort()[:k]
                loss = l1[s2].mean() + l2[s1].mean()
                o1.zero_grad()
                o2.zero_grad()
                loss.backward()
                o1.step()
                o2.step()
                if step % 25 == 0:
                    run.log(step, loss=loss.item())
                if run.out_of_time():
                    break
            net = n1
        elif m == "elr":
            net, opt = new()
            tgt = torch.zeros(len(xtr), 36, device=dev)
            for step in range(a.steps):
                i = batch_idx(rng, len(xtr), a.bs, dev)
                out = net(weak_img(xtr[i]))[0]
                p = F.softmax(out, 1).clamp(1e-4, 1 - 1e-4)
                with torch.no_grad():
                    tgt[i] = 0.7 * tgt[i] + 0.3 * (p / p.sum(1, keepdim=True))
                loss = F.cross_entropy(out, yn[i]) + 3.0 * torch.log(1 - (tgt[i] * p).sum(1)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                if step % 25 == 0:
                    run.log(step, loss=loss.item())
                if run.out_of_time():
                    break
        elif m == "confident_learning":
            folds = fix.permutation(len(xtr)) % 4
            probs = torch.zeros(len(xtr), 36, device=dev)
            for f in range(4):
                n_, o_ = new()
                tr_i = np.where(folds != f)[0]
                for _ in range(a.steps // 5):
                    i = torch.from_numpy(rng.choice(tr_i, a.bs)).to(dev)
                    loss = F.cross_entropy(n_(weak_img(xtr[i]))[0], yn[i])
                    o_.zero_grad()
                    loss.backward()
                    o_.step()
                te_i = torch.from_numpy(np.where(folds == f)[0]).to(dev)
                n_.eval()
                with torch.no_grad():
                    probs[te_i] = torch.cat([F.softmax(n_(xtr[te_i[j:j + 1024]])[0], 1)
                                             for j in range(0, len(te_i), 1024)])
            thr = torch.stack([probs[yn == c, c].mean() if (yn == c).any() else torch.tensor(1.0, device=dev)
                               for c in range(36)])
            above = probs >= thr[None]
            guess = torch.where(above.any(1), (probs * above).argmax(1), yn)
            n_issue = int((guess != yn).sum())
            keep = guess == yn
            order = torch.where(~keep)[0]                                  # prune by noise rate: all off-diagonal
            clean = torch.where(keep)[0]
            notes += f"; pruned {n_issue} of {len(yn)} (true noisy among pruned " \
                     f"{float((yn[order] != ytr[order]).float().mean()) if len(order) else 0:.3f})"
            net, opt = new()
            for step in range(a.steps):
                i = clean[torch.from_numpy(rng.choice(len(clean), a.bs)).to(dev)]
                loss = F.cross_entropy(net(weak_img(xtr[i]))[0], yn[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
                if step % 25 == 0:
                    run.log(step, loss=loss.item())
                if run.out_of_time():
                    break
        else:                                                               # dividemix
            from sklearn.mixture import GaussianMixture
            nets = [new(), new()]
            p_clean = [torch.ones(len(xtr), device=dev) for _ in range(2)]
            for step in range(a.steps):
                if step < 300:
                    i = batch_idx(rng, len(xtr), a.bs, dev)
                    loss = sum(F.cross_entropy(n_(weak_img(xtr[i]))[0], yn[i]) for n_, _ in nets)
                    for _, o_ in nets:
                        o_.zero_grad()
                    loss.backward()
                    for _, o_ in nets:
                        o_.step()
                else:
                    if (step - 300) % 500 == 0:                                 # co-divide
                        for k, (n_, _) in enumerate(nets):
                            n_.eval()
                            with torch.no_grad():
                                ls = torch.cat([F.cross_entropy(n_(xtr[j:j + 1024])[0], yn[j:j + 1024],
                                                                reduction="none") for j in range(0, len(xtr), 1024)])
                            n_.train()
                            ls = ((ls - ls.min()) / (ls.max() - ls.min() + 1e-8)).cpu().numpy()[:, None]
                            gm = GaussianMixture(2, max_iter=20, reg_covar=5e-4, tol=1e-2, random_state=0).fit(ls)
                            pr = gm.predict_proba(ls)[:, gm.means_.argmin()]
                            p_clean[1 - k] = torch.from_numpy(pr).float().to(dev)    # used by the other net
                    loss = 0
                    for k, (n_, o_) in enumerate(nets):
                        other = nets[1 - k][0]
                        cl = torch.where(p_clean[k] > 0.5)[0]
                        nl = torch.where(p_clean[k] <= 0.5)[0]
                        if len(cl) < a.bs or len(nl) < a.bs:
                            cl = nl = torch.arange(len(xtr), device=dev)
                        il = cl[torch.from_numpy(rng.choice(len(cl), a.bs)).to(dev)]
                        iu = nl[torch.from_numpy(rng.choice(len(nl), a.bs)).to(dev)]
                        with torch.no_grad():
                            xl1, xl2, xu1, xu2 = (weak_img(xtr[il]), weak_img(xtr[il]), weak_img(xtr[iu]),
                                                  weak_img(xtr[iu]))
                            w = p_clean[k][il][:, None]
                            pl = (F.softmax(n_(xl1)[0], 1) + F.softmax(n_(xl2)[0], 1)) / 2
                            tl = w * F.one_hot(yn[il], 36) + (1 - w) * pl                  # co-refinement
                            tl = tl ** 2
                            tl = tl / tl.sum(1, keepdim=True)
                            pu = (F.softmax(n_(xu1)[0], 1) + F.softmax(n_(xu2)[0], 1) + F.softmax(other(xu1)[0], 1)
                                  + F.softmax(other(xu2)[0], 1)) / 4                      # co-guessing
                            tu = pu ** 2
                            tu = tu / tu.sum(1, keepdim=True)
                        xa_ = torch.cat([xl1, xu1])
                        ta = torch.cat([tl, tu])
                        lam = float(np.random.default_rng(step).beta(4, 4))
                        lam = max(lam, 1 - lam)
                        perm = torch.randperm(len(xa_), device=dev)
                        out = n_(lam * xa_ + (1 - lam) * xa_[perm])[0]
                        tm = lam * ta + (1 - lam) * ta[perm]
                        lx = -(tm[:a.bs] * F.log_softmax(out[:a.bs], 1)).sum(1).mean()
                        lu = ((F.softmax(out[a.bs:], 1) - tm[a.bs:]) ** 2).mean()
                        prior = torch.ones(36, device=dev) / 36
                        pm = F.softmax(out, 1).mean(0)
                        loss = loss + lx + 25 * lu + (prior * torch.log(prior / pm)).sum()
                    for _, o_ in nets:
                        o_.zero_grad()
                    loss.backward()
                    for _, o_ in nets:
                        o_.step()
                if step % 25 == 0:
                    run.log(step, **({"loss_warmup": loss.item()} if step < 300 else {"loss": loss.item()}))
                if run.out_of_time():
                    break
            net = nets[0][0]
        val = acc_of(net, xte, yte)
        conv = loss_decreased(run)
        ok = conv and val > ref
        reason = "converged, above cross entropy on the noisy labels" if ok else \
            ("no loss decrease" if not conv else "not above cross entropy on the noisy labels")
        return finish(run, "pass" if ok else "fail", reason, "clean test top-1 (36 classes)", val, ref,
                      notes + f"; {step + 1} steps")

    # ============================================================== PU
    if m == "nnpu":
        pos_c = int(torch.bincount(ytr).argmax())
        pidx = np.where(ytr.cpu().numpy() == pos_c)[0]
        lp = fix.choice(pidx, len(pidx) // 2, replace=False)
        ul = np.setdiff1d(np.arange(len(xtr)), lp)
        xp, xun = xtr[lp], xtr[ul]
        prior = float((ytr[ul] == pos_c).float().mean())
        yb = (yte == pos_c).long()

        def f1(net_):
            net_.eval()
            with torch.no_grad():
                p = torch.cat([net_(xte[i:i + 1024])[0][:, 0] for i in range(0, len(xte), 1024)]) > 0
            net_.train()
            tp = (p & (yb == 1)).sum().item()
            return 2 * tp / max(1, p.sum().item() + (yb == 1).sum().item())

        sig = lambda z, t: torch.sigmoid(-t * z)                         # noqa: E731  sigmoid loss
        ref_net = ClsNet(1).to(dev)
        ro = torch.optim.Adam(ref_net.parameters(), 1e-3)
        g = np.random.default_rng(s + 1)
        for _ in range(a.steps):
            zp = ref_net(weak_img(xp[batch_idx(g, len(xp), a.bs // 4, dev)]))[0][:, 0]
            zu = ref_net(weak_img(xun[batch_idx(g, len(xun), a.bs, dev)]))[0][:, 0]
            loss = sig(zp, 1).mean() + sig(zu, -1).mean()
            ro.zero_grad()
            loss.backward()
            ro.step()
        ref = f1(ref_net)
        net = ClsNet(1).to(dev)
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        for step in range(a.steps):
            zp = net(weak_img(xp[batch_idx(rng, len(xp), a.bs // 4, dev)]))[0][:, 0]
            zu = net(weak_img(xun[batch_idx(rng, len(xun), a.bs, dev)]))[0][:, 0]
            rp = prior * sig(zp, 1).mean()
            rn = sig(zu, -1).mean() - prior * sig(zp, -1).mean()
            loss = rp + rn if rn.item() >= 0 else -rn                     # gamma 1 gradient ascent, beta 0
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 25 == 0:
                run.log(step, loss=(rp + rn.clamp_min(0)).item())
            if run.out_of_time():
                break
        val = f1(net)
        conv = loss_decreased(run)
        ok = conv and val > ref
        reason = "converged, F1 above the biased PN classifier" if ok else \
            ("no loss decrease" if not conv else "F1 not above the biased PN classifier")
        return finish(run, "pass" if ok else "fail", reason, "test F1 (positive class)", val, ref,
                      notes + f"; positive class {meta['classes'][pos_c]}, prior {prior:.3f}, {step + 1} steps")

    # ============================================================== partial labels (PiCO)
    cand = F.one_hot(ytr, 36).float()
    for _ in range(2):
        cand[torch.arange(len(ytr), device=dev), torch.from_numpy(fix.integers(0, 36, len(ytr))).to(dev)] = 1
    ref_net = ClsNet(36).to(dev)
    ro = torch.optim.SGD(ref_net.parameters(), 0.02, momentum=0.9, weight_decay=5e-4)
    g = np.random.default_rng(s + 1)
    for _ in range(a.steps):
        i = batch_idx(g, len(xtr), a.bs, dev)
        p = F.softmax(ref_net(weak_img(xtr[i]))[0], 1)
        loss = -torch.log((p * cand[i]).sum(1) + 1e-8).mean()
        ro.zero_grad()
        loss.backward()
        ro.step()
    ref = acc_of(ref_net, xte, yte)
    net = ClsNet(36).to(dev)
    knet = ClsNet(36).to(dev)
    knet.load_state_dict(net.state_dict())
    opt = torch.optim.SGD(net.parameters(), 0.02, momentum=0.9, weight_decay=5e-4)
    conf = cand / cand.sum(1, keepdim=True)
    protos = torch.zeros(36, 64, device=dev)
    for step in range(a.steps):
        i = batch_idx(rng, len(xtr), a.bs, dev)
        xq, xk = weak_img(xtr[i]), strong_img(xtr[i])
        out, q, _ = net(xq)
        with torch.no_grad():
            _, k_, _ = knet(xk)
        lc = -(conf[i] * F.log_softmax(out, 1)).sum(1).mean()
        pl = (F.softmax(out, 1) * cand[i]).argmax(1).detach()
        sim = q @ torch.cat([k_, q.detach()]).T / 0.07
        same = (pl[:, None] == torch.cat([pl, pl])[None]).float()
        same[:, len(i):].fill_diagonal_(0)
        mask_self = torch.ones_like(sim)
        mask_self[:, len(i):].fill_diagonal_(0)
        logp = sim - torch.logsumexp(sim.masked_fill(mask_self == 0, -1e9), 1, keepdim=True)
        lcont = -((same * logp).sum(1) / same.sum(1).clamp_min(1)).mean()
        loss = lc + 0.5 * lcont
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for pk, pn in zip(knet.parameters(), net.parameters()):
                pk.mul_(0.999).add_(pn, alpha=0.001)
            for c in pl.unique():
                protos[c] = F.normalize(0.99 * protos[c] + 0.01 * q[pl == c].mean(0), dim=0)
            pc = ((q @ protos.T) * cand[i] - (1 - cand[i]) * 1e9).argmax(1)       # prototype class in candidates
            conf[i] = 0.99 * conf[i] + 0.01 * F.one_hot(pc, 36).float()
        if step % 25 == 0:
            run.log(step, loss=loss.item())
        if run.out_of_time():
            break
    val = acc_of(net, xte, yte)
    conv = loss_decreased(run)
    ok = conv and val > ref
    reason = "converged, above the classifier-consistent loss" if ok else \
        ("no loss decrease" if not conv else "not above the classifier-consistent loss")
    finish(run, "pass" if ok else "fail", reason, "test top-1 (36 classes)", val, ref,
           notes + f"; mean candidate set size {cand.sum(1).mean():.2f}, {step + 1} steps")


if __name__ == "__main__":
    main()
