"""Kiem tra 97 luat Negation cua tac gia: dem so dong bi moi luat thay va phan loai luat (danh gia cua nguoi viet bao cao, khong phai nhan doc lap).
Chay tu goc repo FinTrust:  python tools/kiem_tra_luat_negation.py
"""
import re, collections
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / "Code/generate_neg_consis.py").read_text(encoding="utf-8")
pairs = re.findall(r'(?:if|elif)\s+"\s*([^"]+?)\s*"\s+in sent:\s*\n\s*return sent\.replace\(\s*"\s*([^"]+?)\s*"\s*,\s*"\s*([^"]*?)\s*"', src)
# Nhom 1: luat gan nhu chac chan hong (sai tu loai, khong phai trai nghia, hoac khong phai tu thuc)
BROKEN = {'with','within','sales','sale','buy','earnings','cost','margin','income','benefits','change','opportunity','opportunities','no','like','full','add'}
# Nhom 2: luat dang ngo (doi nghia khong dung huong tai chinh, phu thuoc ngu canh)
QUESTION = {'revenue','expense','over','below','right','well','end','start','back','forward','focus','expect','remain','slightly','completely','believe','dismiss'}
data = np.load(ROOT / "Data/earnings_call_3days.npy", allow_pickle=True)
tot = ch = b1 = b2 = 0
for x in data:
    for line in str(x[3]).split("\n"):
        tot += 1; s = line.lower()
        for c, f, t in pairs:
            if f" {c} " in s:
                ch += 1
                if f in BROKEN: b1 += 1
                elif f in QUESTION: b2 += 1
                break
print(f"So luat: {len(pairs)}; tong dong: {tot}")
print(f"Dong bi thay tu: {ch} ({ch/tot:.1%})")
print(f"  luat gan nhu hong: {b1} ({b1/tot:.1%} tong dong; {b1/ch:.1%} dong bi thay)")
print(f"  luat dang ngo   : {b2} ({b2/tot:.1%} tong dong; {b2/ch:.1%} dong bi thay)")
