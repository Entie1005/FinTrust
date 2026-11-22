# -*- coding: utf-8 -*-
"""Kiem dinh t cap doi (paired) qua 10 seed: ACC/MCC cua bo goc so voi TB bon bo bien doi (nhu Bang 2 cua bai bao).
Doc tools/models_{xgb,html,mdrm,event}.json (tao boi run_models.py --json). Chay: python kiem_dinh_t.py [thu_muc_json]"""
import json, sys, pathlib
import numpy as np
from scipy import stats

D = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).parent
SETS = ["add", "neg", "sym", "tra"]
HZ = ["3", "7", "15", "30"]
for m in ["xgb", "html", "mdrm", "event"]:
    f = D / f"models_{m}.json"
    if not f.exists():
        print(m.upper(), "- thieu", f.name); continue
    J = json.load(open(f)); J = J[list(J)[0]]
    print(f"\n{m.upper()}")
    O, F, OM, FM = [], [], [], []
    for h in HZ:
        o = np.array(J[h]["orig"]["acc"]); ft = np.mean([J[h][k]["acc"] for k in SETS], axis=0)
        p = stats.ttest_rel(o, ft)[1]
        print(f"  {h:>2} ngay  ACC {o.mean():.3f} -> {ft.mean():.3f}  (hieu {ft.mean() - o.mean():+.3f}, p = {p:.3f})")
        O.append(o); F.append(ft)
        OM.append(J[h]["orig"]["mcc"]); FM.append(np.mean([J[h][k]["mcc"] for k in SETS], axis=0))
    o, ft = np.mean(O, axis=0), np.mean(F, axis=0)
    om, fm = np.mean(OM, axis=0), np.mean(FM, axis=0)
    print(f"  TB 4 ky han  ACC {o.mean():.3f} -> {ft.mean():.3f}  p = {stats.ttest_rel(o, ft)[1]:.4f}")
    print(f"  TB 4 ky han  MCC {om.mean():.3f} -> {fm.mean():.3f}  p = {stats.ttest_rel(om, fm)[1]:.4f}")
