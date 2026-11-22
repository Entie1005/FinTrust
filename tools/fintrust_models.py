"""
Cac mo hinh du doan trong bai bao FinTrust (Setup 2), dung lai de chay tren cung 5 bo test:
  - HTML  : Yang et al. 2020 (WWW) - encoder cau (RoBERTa/BERT) + Transformer cap cau
            (kien truc SelfAttention/TransformerBlock/RTransformer lay tu repo tac gia HTML, chuyen sang phan loai)
  - MDRM  : Qin & Yang 2019 (ACL)  - BiLSTM + attention phan cap (tu -> cau -> cuoc goi), CHI PHAN VAN BAN
            (phan audio khong the bien doi nen khong dung)
  - Event : Ding et al. 2015 (IJCAI) - rut su kien (chu ngu, dong tu, tan ngu) -> Neural Tensor Network -> CNN
  - XGB   : TF-IDF + XGBoost (giu nguyen nhu run_horizons.py)

Luu y trung thuc: tac gia FinTrust khong cong bo code huan luyen cho 4 mo hinh nay. Ba mo hinh dau o day la
BAN DUNG LAI theo bai goc, khong phai code cua tac gia; sieu tham so chon nho, khong tinh chinh.
"""
import re, math, pickle, pathlib, hashlib
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

SETS = ["orig", "add", "neg", "sym", "tra"]
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------- tien ich van ban
def split_sentences(text, max_sents):
    lines = [l.strip() for l in str(text).split("\n") if l.strip()]
    return lines[:max_sents]


_TOK = re.compile(r"[a-z0-9$%']+")


def tokenize(s):
    return _TOK.findall(s.lower())


# ----------------------------------------------------------------------------- huan luyen chung
def _collate_pad(arrs, dtype):
    """arrs: list mang numpy co chieu dau (so cau/su kien) khac nhau -> (B, T, ...) + mask (B, T)."""
    T = max(a.shape[0] for a in arrs)
    out = np.zeros((len(arrs), T) + arrs[0].shape[1:], dtype=dtype)
    mask = np.zeros((len(arrs), T), dtype=bool)
    for i, a in enumerate(arrs):
        out[i, : a.shape[0]] = a
        mask[i, : a.shape[0]] = True
    return torch.from_numpy(out), torch.from_numpy(mask)


class NeuralDocClassifier:
    """Khung chung: featurize (cache) -> huan luyen Adam + early stopping theo val loss -> predict."""
    name = "base"
    lr, epochs, batch, patience = 1e-3, 30, 16, 6
    degen_penalty = 0.0   # >0: checkpoint doan gan nhu mot lop tren val (ty le tang <0,1 hoac >0,9) bi cong phat
    balanced = False      # True: loss co trong so lop (pos_weight = so mau giam / so mau tang)

    def __init__(self):
        self.net = None
        self._cache = {}

    # --- lop con ghi de
    def featurize(self, text):
        raise NotImplementedError

    def collate(self, feats):
        raise NotImplementedError

    def build(self, feats_train, seed):
        raise NotImplementedError

    # --- chung
    def feats(self, texts):
        out = []
        for t in texts:
            k = hashlib.md5(t.encode("utf-8", "ignore")).hexdigest()
            if k not in self._cache:
                self._cache[k] = self.featurize(t)
            out.append(self._cache[k])
        return out

    def _logits(self, feats):
        self.net.eval()
        res = []
        with torch.no_grad():
            for i in range(0, len(feats), 32):
                b = self.collate(feats[i:i + 32])
                res.append(self.net(*[x.to(DEV) for x in b]).cpu())
        return torch.cat(res)

    def fit(self, tr_texts, ytr, va_texts, yva, seed):
        torch.manual_seed(seed); np.random.seed(seed)
        ftr, fva = self.feats(tr_texts), self.feats(va_texts)
        self.net = self.build(ftr, seed).to(DEV)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        ytr_t = torch.tensor(ytr, dtype=torch.float32)
        yva_t = torch.tensor(yva, dtype=torch.float32)
        pw = None
        if self.balanced:
            pw = torch.tensor(max((np.asarray(ytr) == 0).sum(), 1) / max((np.asarray(ytr) == 1).sum(), 1),
                              dtype=torch.float32, device=DEV)
        # chon checkpoint theo (balanced accuracy val cao nhat, roi val loss thap nhat). Dung ACC thuong thi val 49 van ban
        # lech lop se chon mo hinh doan toan mot lop (Event da bi nhu vay); val loss don thuan hay chon epoch dau
        best, best_state, bad = None, None, 0
        rng = np.random.RandomState(seed)
        for ep in range(self.epochs):
            self.net.train()
            order = rng.permutation(len(ftr))
            for i in range(0, len(order), self.batch):
                idx = order[i:i + self.batch]
                b = self.collate([ftr[j] for j in idx])
                logit = self.net(*[x.to(DEV) for x in b])
                loss = F.binary_cross_entropy_with_logits(logit, ytr_t[idx].to(DEV), pos_weight=pw)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            lv = self._logits(fva)
            vl = F.binary_cross_entropy_with_logits(lv, yva_t).item()
            pr = (lv > 0).float()
            tpr = ((pr == 1) & (yva_t == 1)).sum().item() / max((yva_t == 1).sum().item(), 1)
            tnr = ((pr == 0) & (yva_t == 0)).sum().item() / max((yva_t == 0).sum().item(), 1)
            up = pr.mean().item()
            pen = self.degen_penalty if (up < 0.1 or up > 0.9) else 0.0
            crit = (-(tpr + tnr) / 2 + pen, vl)     # balanced accuracy: mo hinh doan hang so chi dat 0,5
            if best is None or crit < best:
                best, bad = crit, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def predict(self, texts):
        return (self._logits(self.feats(texts)) > 0).numpy().astype(int)


# ============================================================================= HTML
class SentenceEncoder:
    """Mean-pool hidden state cuoi cua mo hinh HuggingFace; cache theo cau, luu dia de khong tinh lai."""

    def __init__(self, name="roberta-base", cache_dir=None, max_len=64, batch=64):
        self.name, self.max_len, self.batch = name, max_len, batch
        self.cache_path = None
        if cache_dir:
            pathlib.Path(cache_dir).mkdir(parents=True, exist_ok=True)
            self.cache_path = pathlib.Path(cache_dir) / f"emb_{name.replace('/', '_')}.pkl"
        self.cache = pickle.load(open(self.cache_path, "rb")) if self.cache_path and self.cache_path.exists() else {}
        self.dim = None
        self._tok = self._mod = self._hash = None

    def _load(self):
        if self.name == "hash":                      # chi de chay thu khi khong tai duoc mo hinh
            from sklearn.feature_extraction.text import HashingVectorizer
            self._hash = HashingVectorizer(n_features=128, norm="l2", alternate_sign=True)
            self.dim = 128
            return
        from transformers import AutoTokenizer, AutoModel
        self._tok = AutoTokenizer.from_pretrained(self.name)
        self._mod = AutoModel.from_pretrained(self.name).to(DEV).eval()
        self.dim = self._mod.config.hidden_size

    def encode(self, sents):
        todo = [s for s in dict.fromkeys(sents) if s not in self.cache]
        if todo:
            if self.dim is None:
                self._load()
            for i in range(0, len(todo), self.batch):
                chunk = todo[i:i + self.batch]
                if self._hash is not None:
                    v = self._hash.transform(chunk).toarray()
                else:
                    t = self._tok(chunk, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt").to(DEV)
                    with torch.no_grad():
                        h = self._mod(**t).last_hidden_state
                    m = t["attention_mask"].unsqueeze(-1).float()
                    v = ((h * m).sum(1) / m.sum(1)).cpu().numpy()
                for s, e in zip(chunk, v):
                    self.cache[s] = e.astype(np.float16)
                if len(todo) > self.batch and (i // self.batch) % 50 == 0:
                    print(f"    encoder: {min(i + self.batch, len(todo))}/{len(todo)} cau moi", flush=True)
            if self.cache_path:
                pickle.dump(self.cache, open(self.cache_path, "wb"))
        if self.dim is None and self.cache:
            self.dim = len(next(iter(self.cache.values())))
        return np.stack([self.cache[s] for s in sents]) if sents else np.zeros((0, self.dim or 1), np.float16)


class _SelfAttention(nn.Module):          # lay tu repo HTML cua tac gia, them mask cho phan dem
    def __init__(self, emb, heads):
        super().__init__()
        self.emb, self.heads = emb, heads
        self.tokeys = nn.Linear(emb, emb * heads, bias=False)
        self.toqueries = nn.Linear(emb, emb * heads, bias=False)
        self.tovalues = nn.Linear(emb, emb * heads, bias=False)
        self.unifyheads = nn.Linear(heads * emb, emb)

    def forward(self, x, mask):
        b, t, e = x.size(); h = self.heads
        k = self.tokeys(x).view(b, t, h, e).transpose(1, 2).reshape(b * h, t, e) / e ** 0.25
        q = self.toqueries(x).view(b, t, h, e).transpose(1, 2).reshape(b * h, t, e) / e ** 0.25
        v = self.tovalues(x).view(b, t, h, e).transpose(1, 2).reshape(b * h, t, e)
        dot = torch.bmm(q, k.transpose(1, 2))
        km = mask.repeat_interleave(h, dim=0).unsqueeze(1)          # (b*h, 1, t)
        dot = dot.masked_fill(~km, float("-inf"))
        out = torch.bmm(F.softmax(dot, dim=2), v).view(b, h, t, e).transpose(1, 2).reshape(b, t, h * e)
        return self.unifyheads(out)


class _Block(nn.Module):
    def __init__(self, emb, heads, ff_mult=4, dropout=0.1):
        super().__init__()
        self.att = _SelfAttention(emb, heads)
        self.n1, self.n2 = nn.LayerNorm(emb), nn.LayerNorm(emb)
        self.ff = nn.Sequential(nn.Linear(emb, ff_mult * emb), nn.ReLU(), nn.Linear(ff_mult * emb, emb))
        self.do = nn.Dropout(dropout)

    def forward(self, x, mask):
        x = self.do(self.n1(self.att(x, mask) + x))
        return self.do(self.n2(self.ff(x) + x))


class HTMLNet(nn.Module):
    """RTransformer cua tac gia: embedding vi tri + cac TransformerBlock + max-pool, dau ra 1 logit."""

    def __init__(self, in_dim, d_model, heads, depth, max_sents, dropout):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.pos = nn.Embedding(max_sents, d_model)
        self.blocks = nn.ModuleList([_Block(d_model, heads, dropout=dropout) for _ in range(depth)])
        self.out = nn.Linear(d_model, 1)
        self.do = nn.Dropout(dropout)

    def forward(self, x, mask):
        b, t, _ = x.shape
        x = self.do(self.proj(x) + self.pos(torch.arange(t, device=x.device))[None])
        for blk in self.blocks:
            x = blk(x, mask)
        x = x.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(dim=1)[0]
        return self.out(x).squeeze(-1)


class HTMLModel(NeuralDocClassifier):
    name = "HTML"
    lr, epochs = 3e-4, 40

    def __init__(self, encoder, max_sents=200, d_model=128, heads=4, depth=2, dropout=0.1):
        super().__init__()
        self.enc, self.max_sents = encoder, max_sents
        self.d_model, self.heads, self.depth, self.dropout = d_model, heads, depth, dropout

    def featurize(self, text):
        return self.enc.encode(split_sentences(text, self.max_sents) or [""]).astype(np.float32)

    def collate(self, feats):
        x, m = _collate_pad(feats, np.float32)
        return x, m

    def build(self, ftr, seed):
        return HTMLNet(ftr[0].shape[1], self.d_model, self.heads, self.depth, self.max_sents, self.dropout)


# ============================================================================= MDRM (chi van ban)
class _Attn(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Linear(d, d); self.u = nn.Linear(d, 1, bias=False)

    def forward(self, h, mask):                     # h: (B, T, d)
        s = self.u(torch.tanh(self.w(h))).squeeze(-1).masked_fill(~mask, float("-inf"))
        a = F.softmax(s, dim=1).unsqueeze(-1)
        return (a * h).sum(1)


class MDRMNet(nn.Module):
    def __init__(self, vocab, emb=100, hid=64, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.word_rnn = nn.LSTM(emb, hid, batch_first=True, bidirectional=True)
        self.word_att = _Attn(2 * hid)
        self.sent_rnn = nn.LSTM(2 * hid, hid, batch_first=True, bidirectional=True)
        self.sent_att = _Attn(2 * hid)
        self.do = nn.Dropout(dropout)
        self.fc = nn.Sequential(nn.Linear(2 * hid, hid), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hid, 1))

    def forward(self, ids, smask):                  # ids: (B, S, W) ; smask: (B, S)
        B, S, W = ids.shape
        flat = ids.view(B * S, W)
        wmask = flat > 0
        wmask[:, 0] = True                          # tranh softmax toan -inf o cau rong
        h, _ = self.word_rnn(self.do(self.emb(flat)))
        sv = self.word_att(h, wmask).view(B, S, -1)
        h2, _ = self.sent_rnn(self.do(sv))
        return self.fc(self.do(self.sent_att(h2, smask))).squeeze(-1)


class MDRMModel(NeuralDocClassifier):
    name = "MRDM"
    lr, epochs = 1e-3, 25

    def __init__(self, max_sents=120, max_words=40, min_freq=3, glove=None):
        super().__init__()
        self.max_sents, self.max_words, self.min_freq, self.glove = max_sents, max_words, min_freq, glove
        self.vocab = None

    def _build_vocab(self, texts):
        from collections import Counter
        c = Counter(w for t in texts for s in split_sentences(t, self.max_sents) for w in tokenize(s))
        words = [w for w, n in c.items() if n >= self.min_freq]
        self.vocab = {w: i + 2 for i, w in enumerate(sorted(words))}      # 0=pad, 1=unk

    def featurize(self, text):
        sents = split_sentences(text, self.max_sents) or [""]
        out = np.zeros((len(sents), self.max_words), dtype=np.int64)
        for i, s in enumerate(sents):
            ids = [self.vocab.get(w, 1) for w in tokenize(s)][: self.max_words]
            out[i, : len(ids)] = ids
        return out

    def collate(self, feats):
        return _collate_pad(feats, np.int64)

    def fit(self, tr_texts, ytr, va_texts, yva, seed):
        if self.vocab is None:                       # vocab chi tu train, cache dung duoc cho cac seed
            self._build_vocab(tr_texts)
        return super().fit(tr_texts, ytr, va_texts, yva, seed)

    def build(self, ftr, seed):
        net = MDRMNet(len(self.vocab) + 2)
        if self.glove:                               # tuy chon: nap GloVe 100d neu co file
            vec = {}
            for line in open(self.glove, encoding="utf-8"):
                p = line.rstrip().split(" ")
                if p[0] in self.vocab and len(p) == 101:
                    vec[p[0]] = np.asarray(p[1:], dtype=np.float32)
            for w, i in self.vocab.items():
                if w in vec:
                    net.emb.weight.data[i] = torch.from_numpy(vec[w])
        return net


# ============================================================================= Event (Ding et al. 2015)
class EventExtractor:
    """(chu ngu, dong tu, tan ngu) moi cau. Uu tien spaCy; khong co thi dung heuristic tho (chi de chay thu)."""
    AUX = {"is", "are", "was", "were", "be", "been", "has", "have", "had", "will", "would", "can", "could",
           "do", "does", "did", "continue", "continued", "expect", "expected", "see", "saw", "grew", "grow"}

    def __init__(self, cache_path=None):
        self.nlp = None
        try:
            import spacy
            self.nlp = spacy.load("en_core_web_sm", disable=["ner", "textcat"])
            self.mode = "spacy"
        except Exception:
            self.mode = "heuristic"
        # cache theo che do, de bo heuristic khong lan voi ket qua spaCy
        self.cache_path = (pathlib.Path(cache_path).with_name(f"events_{self.mode}.pkl") if cache_path else None)
        self.cache = pickle.load(open(self.cache_path, "rb")) if self.cache_path and self.cache_path.exists() else {}

    def _spacy(self, sents):
        out = []
        for doc in self.nlp.pipe(sents, batch_size=256):
            ev = ("none", "none", "none")
            for t in doc:
                if t.dep_ == "ROOT" and t.pos_ in ("VERB", "AUX"):
                    subj = [c for c in t.children if c.dep_ in ("nsubj", "nsubjpass")]
                    obj = [c for c in t.children if c.dep_ in ("dobj", "attr", "dative", "acomp", "prep", "xcomp")]
                    ev = (subj[0].lemma_.lower() if subj else "none", t.lemma_.lower(),
                          obj[0].lemma_.lower() if obj else "none")
                    break
            out.append(ev)
        return out

    def _heur(self, sents):
        out = []
        for s in sents:
            w = tokenize(s)
            if len(w) < 3:
                out.append(("none", "none", "none")); continue
            vi = next((i for i, x in enumerate(w[1:], 1) if x in self.AUX or x.endswith("ed")), len(w) // 2)
            out.append((w[max(vi - 1, 0)], w[vi], w[min(vi + 1, len(w) - 1)]))
        return out

    def extract(self, sents):
        todo = [s for s in dict.fromkeys(sents) if s not in self.cache]
        if todo:
            ev = self._spacy(todo) if self.nlp is not None else self._heur(todo)
            for s, e in zip(todo, ev):
                self.cache[s] = e
            if self.cache_path:
                pickle.dump(self.cache, open(self.cache_path, "wb"))
        return [self.cache[s] for s in sents]


class _NTN(nn.Module):
    """Neural Tensor Network: f(a^T T^[1:k] b + W[a;b] + bias)."""
    def __init__(self, d_in, k):
        super().__init__()
        self.bil = nn.Bilinear(d_in, d_in, k)
        self.lin = nn.Linear(2 * d_in, k, bias=False)

    def forward(self, a, b):
        return torch.tanh(self.bil(a, b) + self.lin(torch.cat([a, b], -1)))


class EventNet(nn.Module):
    def __init__(self, vocab, d=64, k=64, filters=64, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab, d, padding_idx=0)
        self.n1, self.n2, self.n3 = _NTN(d, k), _NTN(d, k), _NTN(k, k)
        self.convs = nn.ModuleList([nn.Conv1d(k, filters, ks, padding=ks // 2) for ks in (1, 2, 3)])
        self.do = nn.Dropout(dropout)
        self.out = nn.Linear(3 * filters, 1)

    def forward(self, ev, mask):                     # ev: (B, K, 3) id ; mask: (B, K)
        e = self.emb(ev)                              # (B, K, 3, d)
        o1, p, o2 = e[:, :, 0], e[:, :, 1], e[:, :, 2]
        U = self.n3(self.n1(o1, p), self.n2(p, o2))   # (B, K, k) vector su kien
        x = (U * mask.unsqueeze(-1)).transpose(1, 2)  # (B, k, K)
        feats = [F.relu(c(x))[:, :, : x.size(2)].masked_fill(~mask.unsqueeze(1), -1e9).max(2)[0] for c in self.convs]
        return self.out(self.do(torch.cat(feats, 1))).squeeze(-1)


class EventModel(NeuralDocClassifier):
    name = "Event"
    lr, epochs = 1e-3, 30
    degen_penalty = 0.1
    balanced = True       # ban dau Event doan gan nhu toan mot lop, loss co trong so lop de tranh viec do

    def __init__(self, extractor, max_events=150, min_freq=3, glove=None):
        super().__init__()
        self.ex, self.max_events, self.min_freq, self.glove = extractor, max_events, min_freq, glove
        self.vocab = None

    def _sents(self, text):
        return split_sentences(text, self.max_events)

    def fit(self, tr_texts, ytr, va_texts, yva, seed):
        if self.vocab is None:
            from collections import Counter
            c = Counter(w for t in tr_texts for e in self.ex.extract(self._sents(t)) for w in e)
            self.vocab = {w: i + 2 for i, w in enumerate(sorted(w for w, n in c.items() if n >= self.min_freq))}
        return super().fit(tr_texts, ytr, va_texts, yva, seed)

    def featurize(self, text):
        evs = self.ex.extract(self._sents(text)) or [("none", "none", "none")]
        return np.array([[self.vocab.get(w, 1) for w in e] for e in evs], dtype=np.int64)

    def collate(self, feats):
        return _collate_pad(feats, np.int64)

    def build(self, ftr, seed):
        d = 100 if self.glove else 64
        net = EventNet(len(self.vocab) + 2, d=d)
        if self.glove:                               # tuy chon: nap GloVe 100d (dong y tuong embedding tu huan luyen truoc cua Ding 2015)
            vec = {}
            for line in open(self.glove, encoding="utf-8"):
                p = line.rstrip().split(" ")
                if p[0] in self.vocab and len(p) == 101:
                    vec[p[0]] = np.asarray(p[1:], dtype=np.float32)
            for w, i in self.vocab.items():
                if w in vec:
                    net.emb.weight.data[i] = torch.from_numpy(vec[w])
        return net


# ============================================================================= XGBoost (giong run_horizons.py)
class XGBModel:
    name = "XGB"

    def __init__(self):
        self.best = None

    def fit(self, tr_texts, ytr, va_texts, yva, seed):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from xgboost import XGBClassifier
        self.vec = TfidfVectorizer(max_features=5000, min_df=2, sublinear_tf=True, stop_words="english")
        Xtr = self.vec.fit_transform(tr_texts); Xva = self.vec.transform(va_texts)
        mk = lambda d, t, s: XGBClassifier(n_estimators=t, max_depth=d, learning_rate=0.05, subsample=0.8,
                                           colsample_bytree=0.5, random_state=s, eval_metric="logloss")
        if self.best is None:
            best = None
            for d in (2, 3, 4):
                for t in (100, 300):
                    a = np.mean([(mk(d, t, s).fit(Xtr, ytr).predict(Xva) == yva).mean() for s in range(3)])
                    if best is None or a > best[0]:
                        best = (a, d, t)
            self.best = best[1:]
        self.clf = mk(self.best[0], self.best[1], seed).fit(Xtr, ytr)
        return self

    def predict(self, texts):
        return self.clf.predict(self.vec.transform(texts))