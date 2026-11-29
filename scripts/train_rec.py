"""Train/evaluate a plate recognizer on rectified crops.
  python scripts/train_rec.py --model struct --data data/ccpd_prep/rec,data/crpd_prep/rec --epochs 10 --name struct_main
Each epoch reports per-subset exact-match accuracy on val. Best checkpoint -> outputs/rec/<family>/<name>/best.pt,
per-epoch history -> history.json, final test results (GT-corner crops) -> test.json, console copy -> train.log.
"""
import argparse, os, sys, time, json
from collections import defaultdict, Counter
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler, ConcatDataset
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lpr.data import RecDataset, collate
from lpr.models import StructLPR, LPRNetCTC, CTC_KINDS, build_recognizer
from lpr import paths

LOG = None


def P(*args):
    s = " ".join(str(x) for x in args)
    print(s, flush=True)
    if LOG:
        LOG.write(s + "\n"); LOG.flush()


def build(name):
    return build_recognizer(name)


@torch.no_grad()
def evaluate(model, loader, kind, dev):
    model.eval()
    ok, n = defaultdict(int), defaultdict(int)
    for x, tgt, ln, texts, subs in loader:
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            out = model(x.to(dev))
        pred = StructLPR.decode(out[0].float()) if kind not in CTC_KINDS else LPRNetCTC.decode(out.float())
        for p, t, s in zip(pred, texts, subs):
            for k in (s, "ALL"):
                n[k] += 1; ok[k] += int(p == t)
    return {k: ok[k] / n[k] for k in n}, dict(n)


def fmt_time(s):
    return f"{int(s // 3600)}h{int(s % 3600 // 60):02d}m"


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="struct")
    ap.add_argument("--data", default="data/ccpd_prep/rec")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="max train samples per dataset")
    ap.add_argument("--val-limit", type=int, default=5000, help="max val samples per dataset")
    ap.add_argument("--test-data", default="", help="comma-separated roots to test on (default: --data roots)")
    ap.add_argument("--balance", type=int, default=1)
    ap.add_argument("--name", default="rec")
    ap.add_argument("--init", default="")
    ap.add_argument("--clean", type=int, default=0, help="1 = clean protocol splits, dev-only selection, no test")
    ap.add_argument("--aug", default="base", choices=["base", "strong"], help="training augmentation recipe")
    ap.add_argument("--balance-pow", type=float, default=0.5,
                    help="province sampling weight = 1/count^pow (0.5 = original; 0 = no rebalancing)")
    ap.add_argument("--dev-degrade", type=int, default=0,
                    help="clean only: also validate on a fixed-seed degraded copy of dev; selection uses both")
    ap.add_argument("--min-len", type=int, default=7, help="min text length kept (3 for HK / Macau plates)")
    ap.add_argument("--seed", type=int, default=-1, help=">=0: seed python/numpy/torch (sampler, augmentation)")
    a = ap.parse_args()
    import lpr.data
    lpr.data.MIN_LEN = a.min_len
    if a.dev_degrade and not a.clean:
        sys.exit("--dev-degrade is defined only for the clean protocol (degraded copy of clean dev)")
    if a.seed >= 0:
        import random, numpy as np
        random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if a.clean and a.test_data:
        sys.exit("--clean forbids --test-data: test is never evaluated during development")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = paths.new_run_dir("rec", paths.REC_FAMILY[a.model], a.name)
    paths.write_manifest(out_dir, task="rec", family=paths.REC_FAMILY[a.model], name=a.name, args=vars(a),
                         status="running", started=paths.now(), finished=None)
    LOG = open(os.path.join(out_dir, "train.log"), "a", encoding="utf-8")
    P("=" * 70); P("RUN", a.name, json.dumps(vars(a), ensure_ascii=False))

    roots = [r for r in a.data.split(",") if r]
    if a.clean:
        # clean protocol (docs/clean_protocol.md): train_core / dev from data/clean, checkpoint chosen on dev,
        # no test split is ever loaded.
        trs, vas = [], []
        for r in roots:
            if "cblprd" in r:  # extra training-only source: no test/dev split; 0 plates shared with any test/dev
                trs.append(RecDataset(r, "train", train=True, limit=a.limit, aug=a.aug))
                P(f"  clean cblprd: train {len(trs[-1])} crops (training only, no dev)")
                continue
            if "ccpd_prep" in r:
                ds = "ccpd"
            elif "crpd_prep" in r:
                ds = "crpd"
            else:
                sys.exit(f"--clean: no clean split defined for {r}")
            nm = lambda s: {l.strip() for l in open(f"data/clean/{ds}/{s}.names", encoding="utf-8") if l.strip()}
            trs.append(RecDataset(r, "train", train=True, limit=a.limit, names=nm("train_core"), aug=a.aug))
            dev_split = "val" if ds == "ccpd" else "train"
            vas.append(RecDataset(r, dev_split, names=nm("dev")))
            P(f"  clean {ds}: train_core {len(trs[-1])} crops, dev {len(vas[-1])} crops")
            if a.dev_degrade:  # same dev images, fixed-seed strong_degrade (seed differs per dataset)
                vas.append(RecDataset(r, dev_split, names=nm("dev"), degrade_seed=20261121 + len(vas)))
                P(f"  clean {ds}: + degraded dev copy {len(vas[-1])} crops (seed {20261121 + len(vas) - 1})")
    else:
        trs = [RecDataset(r, "train", train=True, limit=a.limit, aug=a.aug) for r in roots]
        vas = [RecDataset(r, "val", limit=a.val_limit) for r in roots]
    tr, va = ConcatDataset(trs), ConcatDataset(vas)
    for r, d in zip(roots, trs):
        P(f"  train {r}: {len(d)}")
    if a.balance:
        rows = [row for d in trs for row in d.rows]
        c = Counter(r[1][0] for r in rows)
        sampler = WeightedRandomSampler([1.0 / c[r[1][0]] ** a.balance_pow for r in rows], len(rows))
    else:
        sampler = None
    tl = DataLoader(tr, a.bs, sampler=sampler, shuffle=sampler is None, num_workers=a.workers, collate_fn=collate,
                    drop_last=True, persistent_workers=a.workers > 0, timeout=600 if a.workers > 0 else 0)
    # Windows spawns a full Python+torch per worker (~1-1.7 GB commit each): keep worker counts small and
    # persistent, otherwise long runs can exhaust the commit limit (error 1455 in shared-memory transfer).
    vl = DataLoader(va, 256, num_workers=min(2, a.workers), collate_fn=collate, persistent_workers=a.workers > 0)
    model = build(a.model).to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev)["model"])
    P(a.model, "params(M): %.3f" % (sum(p.numel() for p in model.parameters()) / 1e6), "train", len(tr), "val", len(va))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(tl), pct_start=0.1) if a.epochs else None
    best, hist = 0.0, []
    t_start = time.time(); steps_total = a.epochs * len(tl); step = 0
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tot = 0
        for it, (x, tgt, ln, texts, subs) in enumerate(tl):
            x, tgt = x.to(dev, non_blocking=True), tgt.to(dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                out = model(x)
            if a.model in CTC_KINDS:
                flat = torch.cat([t[:l] for t, l in zip(tgt, ln)])
                loss = LPRNetCTC.loss(out.float(), flat, ln.to(dev))
            else:
                loss = model.loss((out[0].float(), out[1].float()), tgt, (ln == 8).long().to(dev))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); sched.step()
            tot += loss.item(); step += 1
            if it % 200 == 0:
                el = time.time() - t_start
                eta = el / step * (steps_total - step)
                print(f"[{a.name}] epoch {ep+1}/{a.epochs} iter {it}/{len(tl)} loss {loss.item():.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} | elapsed {fmt_time(el)} ETA {fmt_time(eta)}", flush=True)
        acc, n = evaluate(model, vl, a.model, dev)
        P(f"== [{a.name}] epoch {ep+1}/{a.epochs} loss {tot/len(tl):.4f} | VAL ACC {acc['ALL']*100:.2f}% "
          f"(best {max(best, acc['ALL'])*100:.2f}%) | {time.time()-t0:.0f}s")
        P("   per-subset:", "  ".join(f"{k}={v*100:.2f}" for k, v in sorted(acc.items()) if k != "ALL"))
        hist.append(dict(epoch=ep + 1, loss=tot / len(tl), acc=acc, n=n, time=time.time() - t0))
        if acc["ALL"] >= best:
            best = acc["ALL"]; torch.save({"model": model.state_dict(), "args": vars(a)}, os.path.join(out_dir, "best.pt"))
        json.dump(hist, open(os.path.join(out_dir, "history.json"), "w"), ensure_ascii=False)

    # final: evaluate best checkpoint on each dataset's test split (GT-corner crops)
    if a.epochs:
        model.load_state_dict(torch.load(os.path.join(out_dir, "best.pt"), map_location=dev)["model"])
    test = {}
    for r in ([] if a.clean else (a.test_data.split(",") if a.test_data else roots)):
        if os.path.exists(os.path.join(r, "test.tsv")):
            tl_ = DataLoader(RecDataset(r, "test"), 256, num_workers=min(2, a.workers), collate_fn=collate)
            acc, n = evaluate(model, tl_, a.model, dev)
            test[r] = {k: dict(acc=acc[k], n=n[k]) for k in acc}
            P(f"TEST [{a.name}] {r}: ALL {acc['ALL']*100:.2f}%  ",
              "  ".join(f"{k}={v*100:.2f}" for k, v in sorted(acc.items()) if k != "ALL"))
    json.dump(test, open(os.path.join(out_dir, "test.json"), "w"), ensure_ascii=False, indent=1)
    paths.write_manifest(out_dir, status="done", finished=paths.now(), best_val_acc=best,
                         test_acc={r: v["ALL"]["acc"] for r, v in test.items()})
    P(f"DONE [{a.name}] total {fmt_time(time.time()-t_start)}")


if __name__ == "__main__":
    main()
