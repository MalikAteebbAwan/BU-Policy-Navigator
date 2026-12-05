"""
PolicyQuery-RAG  |  Bahria University NLP Semester Project
Offline, transparent policy QA: preprocessing -> edit-distance spell check -> intent
classifier (NB / LR / linear SVM) -> TF-IDF + cosine + n-gram + keyword ranking ->
extractive, rule-guided answer synthesis with source citations and abstention.
No LLM / transformer / external API is used.

Run:   pip install flask scikit-learn numpy pypdf nltk
       (optional: pymupdf for faster PDF extraction)
       Put official policy PDFs / .txt files into ./policies, then:  python app.py
Open:  http://127.0.0.1:5000        Evaluate: python app.py eval   (needs benchmark.csv)
"""
import os, re, sys, csv, math, time, io, tempfile
from collections import Counter, defaultdict
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import cross_val_score
from sklearn.metrics import f1_score, accuracy_score
from sklearn.metrics.pairwise import cosine_similarity

try:
    from nltk.stem import PorterStemmer
    stem = PorterStemmer().stem
except Exception:  # minimal fallback if NLTK is missing
    def stem(w):
        for s in ("ing", "ed", "es", "s"):
            if w.endswith(s) and len(w) - len(s) >= 3:
                return w[:-len(s)]
        return w

BASE = os.path.dirname(os.path.abspath(__file__))
POLICY_DIR = os.path.join(BASE, "policies")
ALPHA, BETA, GAMMA = 0.70, 0.20, 0.10      # S = a*cosine + b*ngram + g*keyword
MIN_SCORE, MIN_COVERAGE = 0.12, 0.34       # abstention thresholds (tune on validation)
VERSION = "r11-cloud"           # shown in the app sidebar so you can confirm the new file is running
FULL_CLAUSE = 160                          # clauses up to this many words are quoted in full (keeps tables/penalties intact)
MIN_WORDS, MAX_WORDS = 40, 300             # one clause per chunk; tiny clauses are merged
TOP_K = 5

CATEGORIES = {
    "Exams and Grading": "exam examination grade gpa cgpa marks probation recheck result assessment quiz midterm final transcript",
    "Attendance": "attendance absent absence leave shortage present lecture condonation",
    "Admissions and Registration": "admission register registration enrol enroll add drop withdraw withdrawal freeze semester course eligibility criteria",
    "Fees and Financial Aid": "fee fees scholarship refund tuition dues fine financial aid stipend installment payment challan",
    "Disciplinary Rules and Campus Conduct": "discipline disciplinary conduct misconduct plagiarism cheating violation harassment dress code ragging penalty suspension",
}
STOP = set("a an the of to in on at for and or is are was were be been being by with as from that this these those it "
           "its i me my we our you your can could do does did how what when where which who whom will would should "
           "shall there their than then so about into over under any have has had get".split())
KEEP = {"not", "no", "unless", "minimum", "maximum", "only", "must", "may", "least", "more", "less", "than",
        "before", "after", "within", "if", "except", "cannot", "at", "shall"}
STOP -= KEEP
STOP |= {"happen", "happens", "happened", "isn", "don", "doesn", "didn", "won", "wasn", "aren", "t", "s", "ll", "ve", "re", "whats", "also", "get", "criteria", "policy", "policies", "regarding"}
IRREG = {"repaid": "repay", "paid": "pay", "stolen": "steal", "lost": "lose", "taken": "take", "given": "give", "held": "hold", "payment": "pay", "payments": "pay"}
TOKEN = re.compile(r"\d+(?:\.\d+)?%?|[a-z]+")
CONDITION = re.compile(r"\b(unless|except|provided that|subject to|however|if|in case|exempt\w*)\b", re.I)
RULEWORD = re.compile(r"\d|\b(must|shall|not|minimum|maximum|required|eligible|allowed|deadline|may)\b", re.I)
LISTITEM = re.compile(r"^\s*(?:[a-z]|[ivx]+)[.)]\s|^\s*\([a-z0-9]+\)\s")
CLAUSE = re.compile(r"^\s*((?:\d+\.)+\d*|\d+[.)]|\([a-z0-9]+\)|(?:Section|Article|Rule|Clause)\s+[\w.]+)\s", re.I)


# ----------------------------------------------------------------- NLP primitives
def tokens(text):
    return TOKEN.findall(text.lower())

def norm(text):
    """lowercase -> tokenise -> domain-aware stop-word removal -> Porter stemming."""
    return [stem(IRREG.get(t, t)) if t.isalpha() else t for t in tokens(text) if t not in STOP]

def grams(toks, n):
    return [" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)]

def sentences(text):
    text = re.sub(r"\b(e\.g|i\.e|etc|vs|no|dr|prof|rs)\.", lambda m: m.group(0).replace(".", "<d>"), text, flags=re.I)
    parts = re.split(r"(?<=[.!?;])\s+(?=[A-Z0-9(])", text)
    return [p.replace("<d>", ".").strip() for p in parts if len(p.strip()) > 3]

def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# ----------------------------------------------------------------- ingestion
def read_file(path):
    ext = path.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        from pypdf import PdfReader
        raw = open(path, "rb").read()
        k = raw.rfind(b"%%EOF")
        if k > 0:
            raw = raw[:k + 5] + b"\n"                       # drop junk appended after the PDF
        return [(i + 1, p.extract_text() or "") for i, p in enumerate(PdfReader(io.BytesIO(raw), strict=False).pages)]
    return [(1, open(path, encoding="utf-8", errors="ignore").read())]

def clean(txt):
    txt = re.sub(r"-\n(?=[a-z])", "", txt)                         # hyphenation
    txt = re.sub(r"(?m)^\s*(page\s*)?\d+(\s*of\s*\d+)?\s*$", "", txt, flags=re.I)  # page numbers
    return re.sub(r"\n(?=\s*(?:\d+(?:\.\d+)+|\d+[.)]|Section|Article)\s)", "\n\n", txt)

def is_heading(line):
    w = line.split()
    if re.match(r"^\d+(\.\d+)?\s+[A-Z][^.]{2,90}$", line) and len(w) <= 12:
        return True                                         # numbered heading, e.g. "1.27 Class Attendance"
    if CLAUSE.match(line + " ") and len(w) > 8:
        return False
    return (line.isupper() and len(line) > 4) or (len(w) <= 7 and not line.endswith((".", ",", ";")) and line[0].isupper() and not CLAUSE.match(line + " "))

def pieces(line):
    if len(line.split()) <= MAX_WORDS:
        return [line]
    out, cur = [], []
    for s in sentences(line):
        cur.append(s)
        if sum(len(x.split()) for x in cur) >= MAX_WORDS * 0.7:
            out.append(" ".join(cur)); cur = []
    return out + ([" ".join(cur)] if cur else [])

def chunk_doc(doc, pages):
    chunks, buf, words, sec, meta = [], [], 0, "", {}
    def flush():
        nonlocal buf, words
        if buf:
            chunks.append(dict(doc=doc, section=meta["sec"], clause=meta["clause"], page=meta["page"], text=" ".join(buf)))
        buf, words = [], 0
    for page, txt in pages:
        for para in re.split(r"\n\s*\n", clean(txt)):
            lines = [l.strip() for l in para.split("\n") if l.strip()]
            if not lines:
                continue
            line = " ".join(lines)
            if len(lines) == 1 and is_heading(line):
                flush(); sec = line.title() if line.isupper() else line
                continue
            for piece in pieces(line):
                w = len(piece.split())
                if buf and words >= MIN_WORDS and not LISTITEM.match(piece):
                    flush()                                   # lettered items stay with their lead-in sentence
                if buf and words + w > MAX_WORDS:
                    flush()
                if buf and re.match(r"^\s*(?:\d+\.){1,}\d+\s", piece):
                    flush()                                   # every numbered clause is its own chunk
                if not buf:
                    m = CLAUSE.match(piece + " ")
                    meta = dict(sec=sec, page=page, clause=m.group(1).strip(".)(") if m else "")
                buf.append(piece); words += w
    flush()
    return chunks

def keyword_category(text):
    toks = Counter(tokens(text))
    scores = {c: sum(toks[k] for k in kw.split()) for c, kw in CATEGORIES.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else None

# Student wording -> handbook wording (query expansion; affects the cosine score only)
EXPAND = {stem(k): [stem(x) for x in v] for k, v in {
    "gpa": ["cgpa"], "drop": ["withdraw"], "absent": ["attendance"], "absence": ["attendance"],
    "bunk": ["attendance"], "exam": ["examination"], "warning": ["probation"], "dues": ["fee"],
    "refund": ["fee", "adjusted"], "requirement": ["mandatory", "least"], "criteria": ["mandatory", "least"], "eligibility": ["eligible", "least"], "fail": ["repeat", "grade"], "leave": ["absence"]}.items()}

DEMO = """DEMO SAMPLE ONLY - replace with official Bahria University documents

ATTENDANCE
1.1 A student must maintain at least 75% attendance in each course to be eligible to appear in the final examination.
1.2 A student with shortage of attendance shall not be allowed to sit in the final examination unless the Dean approves condonation on documented medical grounds.

EXAMINATION RULES
2.1 A student who obtains a CGPA below 2.00 in a semester shall be placed on academic probation.
2.2 An application for rechecking of a result must be submitted within 7 days of the result announcement.

REGISTRATION
3.1 A student may withdraw from a course before the end of the eighth week of the semester.
3.2 Course add and drop is allowed only during the first week of the semester.

FEES AND SCHOLARSHIPS
4.1 Semester fee must be paid before the due date printed on the fee challan. A late fee fine is charged after the due date.
4.2 A scholarship is cancelled if the student's CGPA falls below the minimum required for that scholarship.

CAMPUS CONDUCT
5.1 Cheating or plagiarism in any assessment is a serious disciplinary offence and may lead to suspension.
"""


# ----------------------------------------------------------------- engine
def cite(c):
    return ", ".join(x for x in [c["doc"], c["section"], ("Clause " + c["clause"]) if c["clause"] else "",
                                 f"p. {c['page']}"] if x)


SPLIT = re.compile(r"(?<=\?)\s+|,\s*(?:and\s+)?(?=(?:what|when|where|how|who|which|why|is|are|can|will|do|does)\b)|(?<=\.)\s+(?=(?:what|when|where|how|who|which|why)\b)", re.I)
QSTART = re.compile(r"(what|when|where|how|who|which|why|can|is|are|do|does|will|should)\b", re.I)

def split_question(q):
    parts = [p.strip(" ,") for p in SPLIT.split(q) if p and len(tokens(p)) >= 3]
    if len(parts) < 2:
        return [q], ""
    qs = [p for p in parts if p.endswith("?") or QSTART.match(p)]
    ctx = " ".join(p for p in parts if p not in qs)          # scenario sentences become context only
    return (qs or [q]), ctx


class Engine:
    def __init__(self):
        self.build()

    def build(self):
        os.makedirs(POLICY_DIR, exist_ok=True)
        files = sorted(f for f in os.listdir(POLICY_DIR) if f.lower().endswith((".pdf", ".txt", ".md")))
        files = [f for f in files if not f.startswith("SAMPLE")] or files   # ignore the demo file once real documents exist
        if not files:
            open(os.path.join(POLICY_DIR, "SAMPLE_demo_policies.txt"), "w").write(DEMO)
            files = ["SAMPLE_demo_policies.txt"]
        self.demo = all(f.startswith("SAMPLE") for f in files)
        self.docs, chunks = files, []
        for f in files:
            try:
                ch = chunk_doc(f, read_file(os.path.join(POLICY_DIR, f)))
            except Exception as e:
                print("Could not read", f, e); continue
            dcat = keyword_category(f.replace("_", " ") * 5 + " ".join(c["text"] for c in ch))
            for c in ch:
                c["category"] = keyword_category(c["text"]) or dcat or "Exams and Grading"
            chunks += ch
        self.chunks = chunks
        byc = {(c["doc"], c["clause"]): c["text"] for c in chunks if c["clause"]}
        def parent_text(c):                                  # sub-clauses inherit the words of their parent clause
            cl = c["clause"]
            while "." in cl:
                cl = cl.rsplit(".", 1)[0]
                if (c["doc"], cl) in byc:
                    return " ".join(byc[(c["doc"], cl)].split()[:60])
            return ""
        self.cn = [norm(c["section"] + " " + parent_text(c) + " " + c["text"]) for c in chunks]
        self.cs = [set(t) for t in self.cn]
        self.sn = [set(norm(c["section"])) for c in chunks]
        self.isdef = np.array([1.0 if re.search(r"\b(shall mean|means|is defined|refers to)\b", c["text"][:250], re.I) else 0.0 for c in chunks])
        self.vec = TfidfVectorizer(analyzer=lambda x: x, sublinear_tf=True)
        self.X = self.vec.fit_transform(self.cn)
        self.idf = dict(zip(self.vec.get_feature_names_out(), self.vec.idf_))
        self.max_idf = float(self.vec.idf_.max())
        self.ng = [set(grams(t, 2)) | set(grams(t, 3)) for t in self.cn]
        N, df = len(chunks), Counter(g for s in self.ng for g in s)
        self.gidf = lambda g: math.log((N + 1) / (df.get(g, 0) + 1)) + 1
        self.cats = np.array([c["category"] for c in chunks])
        self.vocab = Counter(t for c in chunks for t in tokens(c["text"]) if t.isalpha())
        self.by_len = defaultdict(list)
        for w in self.vocab:
            self.by_len[len(w)].append(w)
        self.train_classifier()

    # ---- intent classification (NB vs LR vs linear SVM, best by CV macro-F1)
    def train_classifier(self):
        X, y = [], []
        for c, ch in zip(self.cn, self.chunks):
            X.append(" ".join(c)); y.append(ch["category"])
            for s in sentences(ch["text"]):
                X.append(" ".join(norm(s))); y.append(ch["category"])
        qpath = os.path.join(BASE, "queries.csv")          # optional: question,category
        if os.path.exists(qpath):
            for r in csv.DictReader(open(qpath, encoding="utf-8")):
                for _ in range(3):
                    X.append(" ".join(norm(r["question"]))); y.append(r["category"])
        self.cv, self.clf, self.clf_name = {}, None, "none"
        if len(set(y)) < 2:
            return
        self.cvec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        M = self.cvec.fit_transform(X)
        models = {"Naive Bayes": MultinomialNB(alpha=0.5),
                  "Logistic Regression": LogisticRegression(max_iter=1000, C=5),
                  "Linear SVM": LinearSVC(C=1)}
        folds = min(5, min(Counter(y).values()))
        for name, m in models.items():
            try:
                self.cv[name] = round(float(cross_val_score(m, M, y, cv=folds, scoring="f1_macro").mean()), 3) if folds >= 2 else 0.0
            except Exception:
                self.cv[name] = 0.0
        self.clf_name = max(self.cv, key=self.cv.get)
        self.clf = models[self.clf_name].fit(M, y)

    def classify(self, qt):
        if not self.clf or not qt:
            return None, 0.0
        v = self.cvec.transform([" ".join(qt)])
        if hasattr(self.clf, "predict_proba"):
            p = self.clf.predict_proba(v)[0]
        else:
            d = self.clf.decision_function(v)[0]; e = np.exp(d - d.max()); p = e / e.sum()
        return str(self.clf.classes_[p.argmax()]), float(p.max())

    # ---- conservative Levenshtein spell correction
    def correct(self, q):
        changes = []
        def fix(m):
            w = m.group(0); lw = w.lower()
            if lw in self.vocab or lw in STOP or lw in KEEP:
                return w
            md = 1 if len(lw) <= 7 else 2
            cands = sorted((levenshtein(lw, v), -self.vocab[v], v)
                           for L in range(len(lw) - md, len(lw) + md + 1) for v in self.by_len.get(L, []))
            cands = [c for c in cands if c[0] <= md and -c[1] >= 2]
            if not cands or cands[0][2] in STOP or cands[0][2] in KEEP:
                return w                                     # e.g. 'whats' -> 'what' is not a real typo
            if len(cands) > 1 and cands[1][0] == cands[0][0] and -cands[1][1] * 2 > -cands[0][1]:
                return w                                     # ambiguous -> suppress
            changes.append({"from": w, "to": cands[0][2]})
            return cands[0][2]
        return re.sub(r"[A-Za-z]{4,}", fix, q), changes

    # ---- retrieval
    def score(self, qt, extra=(), cov=None):
        cov = cov or qt                                  # coverage/phrase signals use only the question's own words
        qv = self.vec.transform([qt + list(extra)])
        C = cosine_similarity(qv, self.X).ravel()
        qs = set(cov)
        w = {t: self.idf.get(t, self.max_idf) for t in qs}
        tot = sum(w.values()) or 1
        K = np.array([sum(w[t] for t in qs if t in cs) / tot for cs in self.cs])
        qg = {2: set(grams(cov, 2)), 3: set(grams(cov, 3))}
        lam = {2: 1.0, 3: 1.5}
        den = sum(lam[n] * self.gidf(g) for n in qg for g in qg[n])
        G = np.array([sum(lam[n] * self.gidf(g) for n in qg for g in qg[n] if g in ng) / den if den else 0
                      for ng in self.ng])
        return C, G, K

    def weak_terms(self, cov, i):
        m, t = len(set(cov) & self.cs[i]), len(set(cov))
        return (t == 2 and m < 2) or m / t < 0.3           # one matching word out of several is not evidence

    def ask(self, question, raw=False, context=""):
        t0 = time.time()
        corrected, changes = (question, []) if raw else self.correct(question)
        qt = norm(corrected)
        cov = [t for t in qt if t not in KEEP] or list(qt)   # words like 'if'/'not' are not evidence of a match
        if context and len(qt) <= 4:
            qt = norm(context) + qt * 3                   # reuse the previous topic; the question's own words count more
        extra = [e for t in dict.fromkeys(stem(x) for x in tokens(corrected)) for e in EXPAND.get(t, [])]
        cat, conf = self.classify(qt)
        out = dict(question=question, corrected=corrected if changes else "", changes=changes, category=cat,
                   confidence=round(conf, 3), classifier=self.clf_name, abstained=True, sources=[],
                   terms=[{"term": t, "weight": round(self.idf.get(t, self.max_idf), 2)} for t in dict.fromkeys(cov)][:10])
        if not qt or not self.chunks:
            out["message"] = "Please ask a question about university policies."
            return out
        C, G, K = self.score(qt, extra, cov)
        S = ALPHA * C + BETA * G + GAMMA * K
        S = S + 0.25 * np.array([len(set(qt) & sn) / len(set(qt)) for sn in self.sn])   # section-title match
        if cat and conf >= 0.5:
            S = S * np.where(self.cats == cat, 1.1, 1.0)       # category-assisted ranking
        order = np.argsort(-S)[:TOP_K]
        for i in order:
            c = self.chunks[i]
            out["sources"].append(dict(doc=c["doc"], section=c["section"], clause=c["clause"], page=c["page"],
                                       category=c["category"], text=c["text"], score=round(float(S[i]), 3),
                                       cosine=round(float(C[i]), 3), ngram=round(float(G[i]), 3), keyword=round(float(K[i]), 3)))
        best = order[0]
        out["latency_ms"] = int((time.time() - t0) * 1000)
        if S[best] < MIN_SCORE or K[best] < MIN_COVERAGE or self.weak_terms(cov, best):
            out["message"] = "No sufficiently supported answer was found in the indexed policy documents."
            return out
        # ---- extractive, rule-guided answer synthesis
        qv, qg = self.vec.transform([qt + extra]), set(grams(qt, 2))
        cand = []
        for rank, i in enumerate(order[:3]):
            sents = sentences(self.chunks[i]["text"])
            for j, s in enumerate(sents):
                st = norm(s)
                if not st:
                    continue
                cs = float(cosine_similarity(qv, self.vec.transform([st]))[0, 0])
                ng = len(qg & set(grams(st, 2))) / (len(qg) or 1)
                sc = cs + 0.2 * ng + (0.05 if RULEWORD.search(s) else 0) + 0.15 * float(S[i]) - 0.02 * rank
                cand.append((sc, rank, j, s, sents))
        sc, rank, j, rule, sents = max(cand, key=lambda x: x[0])
        if LISTITEM.match(rule) and sents and not LISTITEM.match(sents[0]):
            rule = sents[0] + " " + rule                 # keep the lead-in ('Cheating shall mean ... For example:')
        conds = [s for k, s in enumerate(sents) if k != j and abs(k - j) <= 2 and CONDITION.search(s)][:2]
        src = self.chunks[order[rank]]
        if len(src["text"].split()) <= FULL_CLAUSE:
            rule, conds = src["text"], []                      # short clause: quote it whole
        elif len(set(qt) & self.sn[order[rank]]) / len(set(qt)) >= 0.3:
            rule, conds = sents[0], []                         # section-level question: lead sentence defines the topic
        ref = cite(src)
        related, seen = [], {rule}
        for c in sorted(cand, key=lambda x: -x[0]):          # other clauses that also answer the question
            if c[1] != rank and c[0] >= 0.6 * sc and c[3] not in seen and len(related) < 2:
                seen.add(c[3]); ch = self.chunks[order[c[1]]]; related.append(dict(text=ch["text"] if len(ch["text"].split()) <= FULL_CLAUSE else c[3], citation=cite(ch)))
        rule = re.sub(r"\s+(?=(?:1st|2nd|3rd|\d+th)\s+(?:occasion|offen|time))", "\n", rule)   # table rows on their own line
        out.update(abstained=False, rule=rule, conditions=conds, citation=ref, related=related, evidence_index=int(rank),
                   level="high" if S[best] >= 0.35 else "medium")
        out["sources"] = out["sources"][:]                       # top-K as-is; evidence chunk flagged below
        out["sources"][rank]["evidence"] = rule
        return out

    def ask_multi(self, q, raw=False, context=""):
        """Multi-part questions are split and each part is answered (and cited) separately."""
        parts, ctx = split_question(q)
        if len(parts) == 1 and not ctx:
            return self.ask(q, raw, context)
        outs = [self.ask(p, raw, context=ctx or context) for p in parts]
        if len(outs) == 1:
            return outs[0]
        d = dict(next((o for o in outs if not o["abstained"]), outs[0]))
        d.update(question=q, parts=outs)
        return d

    def check_text(self, text, limit=6):
        """Match sentences of an uploaded notice/document against the handbook."""
        seen, res = set(), []
        for s in sentences(re.sub(r"\s*\n\s*", " ", text))[:40]:
            if len(s.split()) < 6:
                continue
            o = self.ask(s[:300], raw=True)
            if o["abstained"] or o["citation"] in seen:
                continue
            seen.add(o["citation"])
            res.append(dict(excerpt=s, rule=o["rule"], conditions=o["conditions"], citation=o["citation"],
                            score=o["sources"][0]["score"]))
        return sorted(res, key=lambda r: -r["score"])[:limit]

    def stats(self):
        return dict(version=VERSION, documents=len(self.docs), chunks=len(self.chunks), vocabulary=len(self.vocab), demo=self.demo,
                    classifier=self.clf_name, cv_macro_f1=self.cv, files=self.docs)


# ----------------------------------------------------------------- web app
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024        # reject uploads over 10 MB
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "")            # set this to enable /api/upload for administrators
RATE_PER_MIN = int(os.environ.get("RATE_PER_MIN", "30"))   # max POST requests per visitor per minute
HITS = defaultdict(list)

@app.before_request
def rate_limit():
    if request.method == "POST" and request.path.startswith("/api/"):
        ip = (request.headers.get("X-Forwarded-For") or request.remote_addr or "?").split(",")[0].strip()
        now = time.time()
        HITS[ip] = [t for t in HITS[ip] if now - t < 60]
        if len(HITS[ip]) >= RATE_PER_MIN:
            return jsonify(error="Too many requests. Please wait a minute and try again."), 429
        HITS[ip].append(now)

@app.get("/healthz")
def healthz():
    return jsonify(status="ok", chunks=len(engine.chunks)) if "engine" in globals() else ("starting", 503)
engine = Engine()

@app.get("/")
def home():
    return send_from_directory(BASE, "index.html")

@app.post("/api/ask")
def api_ask():
    d = request.get_json(force=True)
    q = (d.get("question") or "").strip()[:500]
    return jsonify(engine.ask_multi(q, raw=bool(d.get("raw")), context=(d.get("context") or "")[:500])) if q else (jsonify(error="Empty question"), 400)

@app.get("/api/stats")
def api_stats():
    return jsonify(engine.stats())

def extract_text(path, name):
    ext = name.lower().rsplit(".", 1)[-1]
    if ext in ("png", "jpg", "jpeg", "webp", "bmp", "gif"):
        import pytesseract
        from PIL import Image
        return pytesseract.image_to_string(Image.open(path))      # local OCR, needs the Tesseract program
    if ext in ("pdf", "txt", "md"):
        return "\n".join(t for _, t in read_file(path))
    raise RuntimeError("Upload an image, PDF or TXT file.")

@app.post("/api/analyze")
def api_analyze():
    """Student upload: read a photo/notice/document, show what it says and the handbook clauses that apply.
    Nothing is stored and the policy index is not changed."""
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify(error="No file received."), 400
    ext = f.filename.rsplit(".", 1)[-1].lower()
    with tempfile.NamedTemporaryFile(suffix="." + ext, delete=False) as t:
        f.save(t)
        p = t.name
    try:
        text = extract_text(p, f.filename)
    except ImportError:
        return jsonify(error="Image reading needs: pip install pytesseract pillow, and the Tesseract OCR program."), 400
    except Exception as e:
        return jsonify(error=f"Could not read this file: {e}"), 400
    finally:
        os.remove(p)
    text = re.sub(r"[ \t]+", " ", text).strip()
    if len(text.split()) < 3:
        return jsonify(error="No readable text found. Try a clearer, well-lit image or a text-based PDF."), 400
    return jsonify(text=text[:6000], words=len(text.split()), matches=engine.check_text(text))

@app.post("/api/upload")
def api_upload():
    if not ADMIN_TOKEN or request.headers.get("X-Admin-Token") != ADMIN_TOKEN:
        return jsonify(error="Not allowed."), 403             # public visitors can never change the policy index
    f = request.files.get("file")
    if not f or not f.filename.lower().endswith((".pdf", ".txt", ".md")):
        return jsonify(error="Upload a PDF, TXT or MD file."), 400
    f.save(os.path.join(POLICY_DIR, os.path.basename(f.filename)))
    for s in [x for x in os.listdir(POLICY_DIR) if x.startswith("SAMPLE")]:
        os.remove(os.path.join(POLICY_DIR, s))
    engine.build()
    return jsonify(engine.stats())


# ----------------------------------------------------------------- evaluation
def evaluate(path="benchmark.csv"):
    """benchmark.csv columns: question, category, gold  (gold = text snippet inside the relevant chunk;
    leave empty for unanswerable questions to test abstention)."""
    rows = list(csv.DictReader(open(os.path.join(BASE, path), encoding="utf-8")))
    yt, yp, rr, hits, ab_ok, ab_n = [], [], [], Counter(), 0, 0
    for r in rows:
        o = engine.ask(r["question"])
        yt.append(r["category"]); yp.append(o["category"])
        gold = (r.get("gold") or "").lower().strip()
        if not gold:
            ab_n += 1; ab_ok += o["abstained"]; continue
        rank = next((k + 1 for k, s in enumerate(o["sources"]) if gold in s["text"].lower()), 0)
        rr.append(1 / rank if rank else 0)
        for k in (1, 3, 5):
            hits[k] += 0 < rank <= k
    n = max(len(rr), 1)
    print(f"Classifier ({engine.clf_name}): acc={accuracy_score(yt, yp):.3f} macroF1={f1_score(yt, yp, average='macro'):.3f}")
    print(f"Retrieval: P@1={hits[1]/n:.3f} P@3={hits[3]/n:.3f} P@5={hits[5]/n:.3f} MRR={sum(rr)/n:.3f}")
    if ab_n:
        print(f"Abstention on unanswerable: {ab_ok}/{ab_n}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        evaluate()
    else:
        print("PolicyQuery-RAG:", engine.stats())
        app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "5000")), debug=False)