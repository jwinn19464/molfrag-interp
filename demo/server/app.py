"""Backend for the fragment-explanation demo.

Everything here reuses the project's own modules, so the numbers the demo shows are
the numbers the pipeline produces: `fragment_graphs.fragment_graph` builds the graph,
the trained fragment-GIN makes the prediction, and `faithfulness.analyse_molecule`
computes exact fragment Shapley values.

What this backend does NOT do is run GSPELL. GSPELL feeds the projector's soft prompts
into the LLM through `inputs_embeds`, and no hosted LLM API accepts embeddings. The
Claude endpoints below are therefore:

  /api/explain?mode=baseline   the project's TEXT-ONLY baseline, same system prompt and
                               same user prompt as `build_user_prompt(..., with_soft=False)`,
                               so it is directly comparable to the `llm_*` columns.
  /api/explain?mode=narrate    plain-language narration of the exact Shapley values.
                               Faithfulness comes from Shapley; Claude only writes it up.

Run:
    export ANTHROPIC_API_KEY=sk-ant-...
    export MOLFRAG_REPO=/path/to/molfrag-interp        # default: two levels up from this file
    export MOLFRAG_MODELS=/path/to/demo_model          # default: $MOLFRAG_REPO/demo_model
    uvicorn app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from collections import OrderedDict, deque

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("MOLFRAG_REPO", os.path.dirname(os.path.dirname(HERE)))
MODELS = os.environ.get("MOLFRAG_MODELS", os.path.join(REPO, "demo_model"))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

import cam_mol
import faithfulness
import fragment_graphs as fg
from frag_gin import load_checkpoint
from gspell_mol import (SYSTEM_PROMPT, TASK_TEXT, ModelSpec, build_user_prompt,
                        fidelity, gnnexplainer_mask, parse_support, predict, top_k)

DEVICE = torch.device("cpu")
SEED = int(os.environ.get("MOLFRAG_SEED", "0"))
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-4-5")
MAX_FRAGMENTS = fg.MAX_FRAGMENTS_FOR_EXACT_SHAPLEY          # exact Shapley is 2**n subsets
RATE_PER_MIN = int(os.environ.get("RATE_PER_MIN", "20"))    # requests per IP per minute
LLM_PER_MIN = int(os.environ.get("LLM_PER_MIN", "5"))       # Claude calls per IP per minute
ALLOW_ORIGINS = [o for o in os.environ.get("ALLOW_ORIGINS", "*").split(",") if o]

app = FastAPI(title="Fragment explanation demo")
app.add_middleware(CORSMiddleware, allow_origins=ALLOW_ORIGINS,
                   allow_methods=["GET", "POST"], allow_headers=["*"])

# --------------------------------------------------------------------------- manifest

def _load_manifest() -> dict:
    path = os.path.join(MODELS, "manifest.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    # No manifest: fall back to whatever checkpoints are sitting in MODELS.
    found = {}
    for f in sorted(os.listdir(MODELS)) if os.path.isdir(MODELS) else []:
        m = re.fullmatch(rf"(\w+)_gin_seed{SEED}\.pt", f)
        if m and m.group(1) in fg.DATASETS:
            name = m.group(1)
            found[name] = {"task": fg.DATASETS[name][1], "threshold": 0.5}
    return {"datasets": found, "seed": SEED, "mode": "covalent only"}


MANIFEST = _load_manifest()
_specs: dict[str, ModelSpec] = {}
_spec_lock = threading.Lock()


def get_spec(dataset: str) -> ModelSpec:
    """Trained GIN plus the threshold that turns its output into a class.

    The threshold is read from the manifest so that regression datasets do not need
    their training graphs shipped alongside the checkpoint.
    """
    if dataset not in MANIFEST["datasets"]:
        raise HTTPException(404, f"unknown dataset {dataset!r}")
    with _spec_lock:
        if dataset not in _specs:
            ck = os.path.join(MODELS, f"{dataset}_gin_seed{SEED}.pt")
            if not os.path.exists(ck):
                raise HTTPException(503, f"no checkpoint for {dataset} in {MODELS}")
            gin, c = load_checkpoint(ck, DEVICE)
            info = MANIFEST["datasets"][dataset]
            _specs[dataset] = ModelSpec(gin, info.get("task", fg.DATASETS[dataset][1]),
                                        c.get("mu", info.get("mu", 0.0)),
                                        c.get("sd", info.get("sd", 1.0)),
                                        float(info.get("threshold", 0.5)))
    return _specs[dataset]


# ----------------------------------------------------------------------- housekeeping

class LRU(OrderedDict):
    def __init__(self, cap=512):
        super().__init__()
        self.cap = cap
        self.lock = threading.Lock()

    def get_(self, k):
        with self.lock:
            if k in self:
                self.move_to_end(k)
                return self[k]
        return None

    def put_(self, k, v):
        with self.lock:
            self[k] = v
            self.move_to_end(k)
            while len(self) > self.cap:
                self.popitem(last=False)


ANALYSIS_CACHE, LLM_CACHE = LRU(512), LRU(512)
_hits: dict[tuple, deque] = {}
_hits_lock = threading.Lock()


def rate_limit(request: Request, bucket: str, per_min: int):
    ip = (request.headers.get("x-forwarded-for", "").split(",")[0].strip()
          or (request.client.host if request.client else "?"))
    now = time.time()
    with _hits_lock:
        q = _hits.setdefault((ip, bucket), deque())
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= per_min:
            raise HTTPException(429, "Too many requests — try again in a minute.")
        q.append(now)


# --------------------------------------------------------------------------- analysis

def build_graph(smiles: str, dataset: str):
    smiles = (smiles or "").strip()
    if not smiles:
        raise HTTPException(400, "Give a SMILES string.")
    if len(smiles) > 400:
        raise HTTPException(400, "That SMILES is too long for this demo.")
    g = fg.fragment_graph(smiles, False)
    if g is None:
        raise HTTPException(400, "RDKit could not parse that as a molecule.")
    data = fg.to_pyg(g, 0.0, fg.DATASETS[dataset][1])
    return data


def analyse(smiles: str, dataset: str) -> dict:
    key = (dataset, smiles.strip())
    cached = ANALYSIS_CACHE.get_(key)
    if cached is not None:
        return cached

    spec = get_spec(dataset)
    data = build_graph(smiles, dataset)
    n = int(data.num_nodes)
    score = predict(spec, data, DEVICE)
    positive = score >= spec.threshold
    pos_text, neg_text = TASK_TEXT[dataset]

    k = max(1, round(n / 2))
    methods: dict[str, dict] = {}

    def add(name, scores):
        scores = torch.as_tensor(np.asarray(scores, dtype=np.float32)).view(-1)
        keep = sorted(top_k(scores, k))
        methods[name] = {"scores": [round(float(v), 4) for v in scores.tolist()],
                         "keep": keep,
                         "fidelity": bool(fidelity(spec, data, keep, score, DEVICE))}

    add("attention", cam_mol.attention(spec, data, DEVICE))
    add("frag_gradcam", cam_mol.frag_gradcam(spec, data, DEVICE))
    add("gnnexplainer", gnnexplainer_mask(spec, data, DEVICE))

    shapley = None
    if n <= MAX_FRAGMENTS:
        f = faithfulness.analyse_molecule(spec, data, DEVICE)
        shapley = {"scores": [round(float(v), 4) for v in f["shapley_scores"]],
                   "removal_flips": list(f["removal_flips"]),
                   "efficiency_error": round(float(f["efficiency_error"]), 6)}
        add("shapley", f["shapley_scores"])

    out = {
        "smiles": data.smiles,
        "input_smiles": smiles.strip(),
        "dataset": dataset,
        "task": spec.task,
        "n_fragments": n,
        "fragments": list(data.fragment_text),
        "atom_groups": [list(map(int, g)) for g in data.atom_groups],
        "counterion": [bool(v) for v in data.counterion.tolist()],
        "score": round(float(score), 4),
        "threshold": round(float(spec.threshold), 4),
        "positive": bool(positive),
        "label_text": pos_text if positive else neg_text,
        "k": k,
        "methods": methods,
        "shapley": shapley,
        "shapley_skipped": None if n <= MAX_FRAGMENTS else
            f"{n} fragments: exact Shapley enumerates 2^n subsets and is capped at {MAX_FRAGMENTS}.",
    }
    ANALYSIS_CACHE.put_(key, out)
    return out


# ----------------------------------------------------------------------------- Claude

NARRATE_SYSTEM = (
    "You are a medicinal chemist. You are given a graph neural network's prediction for a "
    "molecule and the EXACT Shapley value of each of its fragments, computed by enumerating "
    "every subset of fragments. The Shapley values are ground truth about the model: a "
    "positive value means the fragment pushes the model toward its prediction, a negative "
    "value means it pushes against. Explain what the model is keying on in plain language. "
    "Do not dispute the numbers and do not invent values that were not given. Name the "
    "chemistry of the important fragments and say plainly when an attribution looks "
    "chemically odd."
)


def claude_client():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise HTTPException(503, "The rationale service is not configured (no API key).")
    try:
        import anthropic
    except ImportError:
        raise HTTPException(503, "anthropic package is not installed on the server.")
    return anthropic.Anthropic()


def call_claude(system: str, user: str, max_tokens: int = 800) -> str:
    client = claude_client()
    try:
        msg = client.messages.create(model=CLAUDE_MODEL, max_tokens=max_tokens,
                                     system=system, messages=[{"role": "user", "content": user}])
    except Exception as e:                                    # noqa: BLE001 - surfaced to the page
        raise HTTPException(502, f"The rationale service failed: {type(e).__name__}")
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


def explain_baseline(a: dict) -> dict:
    """The project's text-only baseline, with Claude in place of Llama.

    Uses `build_user_prompt(..., with_soft=False)` and SYSTEM_PROMPT unchanged, so the
    output is parsed by the same `parse_support` and is comparable to the `llm_*` columns.
    """
    class _D:                                                 # build_user_prompt only reads this
        fragment_text = a["fragments"]
    prompt = build_user_prompt(_D(), a["label_text"], with_soft=False)
    text = call_claude(SYSTEM_PROMPT, prompt)
    support, hallucinated = parse_support(text, a["n_fragments"])
    keep = sorted(i for i, v in support.items() if v)

    spec = get_spec(a["dataset"])
    data = build_graph(a["input_smiles"], a["dataset"])
    score = predict(spec, data, DEVICE)      # recomputed, not the rounded value in `a`
    fid = bool(fidelity(spec, data, keep, score, DEVICE)) if keep else False
    return {"mode": "baseline", "model": CLAUDE_MODEL, "text": text, "keep": keep,
            "hallucinated": hallucinated, "fidelity": fid,
            "note": "Text-only baseline: no soft prompts, so this is not GSPELL."}


def explain_narrate(a: dict) -> dict:
    if not a.get("shapley"):
        raise HTTPException(400, "No Shapley values for this molecule, so there is nothing to narrate.")
    lines = [f"Molecule: {a['smiles']}",
             f"Model prediction: the molecule {a['label_text']} (score {a['score']}, "
             f"threshold {a['threshold']}).",
             "Fragments, with their exact Shapley contribution to that prediction:"]
    for i, (t, v) in enumerate(zip(a["fragments"], a["shapley"]["scores"])):
        flip = " — removing this fragment alone flips the prediction" \
            if a["shapley"]["removal_flips"][i] else ""
        lines.append(f"Fragment {i + 1}: {t} — Shapley {v:+.3f}{flip}")
    lines += ["", "Write two short paragraphs: first what the model is relying on, then "
                  "whether that is chemically sensible for this endpoint."]
    text = call_claude(NARRATE_SYSTEM, "\n".join(lines))
    return {"mode": "narrate", "model": CLAUDE_MODEL, "text": text,
            "note": "Claude is describing exact Shapley values; it did not compute them."}


# -------------------------------------------------------------------------- endpoints

class Req(BaseModel):
    smiles: str = Field(max_length=400)
    dataset: str = Field(max_length=40)
    mode: str = "baseline"


@app.get("/api/health")
def health():
    return {"ok": True, "datasets": sorted(MANIFEST["datasets"]),
            "llm": bool(os.environ.get("ANTHROPIC_API_KEY")), "model": CLAUDE_MODEL}


@app.get("/api/datasets")
def datasets():
    out = []
    for name, info in MANIFEST["datasets"].items():
        pos, neg = TASK_TEXT.get(name, ("positive", "negative"))
        out.append({"name": name, "task": info.get("task"), "metric": info.get("metric"),
                    "label": info.get("label"), "positive_means": pos, "negative_means": neg})
    return {"datasets": out, "mode": MANIFEST.get("mode"), "max_fragments": MAX_FRAGMENTS}


@app.post("/api/analyze")
def api_analyze(req: Req, request: Request):
    rate_limit(request, "analyze", RATE_PER_MIN)
    return analyse(req.smiles, req.dataset)


@app.post("/api/explain")
def api_explain(req: Req, request: Request):
    rate_limit(request, "llm", LLM_PER_MIN)
    mode = req.mode if req.mode in ("baseline", "narrate") else "baseline"
    key = (req.dataset, req.smiles.strip(), mode, CLAUDE_MODEL)
    cached = LLM_CACHE.get_(key)
    if cached is not None:
        return cached
    a = analyse(req.smiles, req.dataset)
    out = explain_baseline(a) if mode == "baseline" else explain_narrate(a)
    LLM_CACHE.put_(key, out)
    return out


@app.get("/api/draw")
def api_draw(smiles: str, highlight: str = "", dataset: str = ""):
    """SVG of the molecule with the atoms of the highlighted fragments coloured."""
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D

    a = analyse(smiles, dataset) if dataset else None
    mol = Chem.MolFromSmiles(a["smiles"] if a else smiles)
    if mol is None:
        raise HTTPException(400, "RDKit could not parse that as a molecule.")
    want = {int(i) for i in re.findall(r"\d+", highlight)}
    palette = [(0.059, 0.463, 0.431), (0.761, 0.255, 0.047), (0.216, 0.376, 0.580),
               (0.573, 0.251, 0.055), (0.086, 0.396, 0.204), (0.439, 0.208, 0.549),
               (0.631, 0.384, 0.027), (0.078, 0.325, 0.373), (0.533, 0.075, 0.216),
               (0.247, 0.384, 0.071), (0.471, 0.208, 0.059), (0.118, 0.251, 0.486)]
    atoms, colors = [], {}
    for f, group in enumerate(a["atom_groups"] if a else []):
        if f not in want:
            continue
        for at in group:
            if at < mol.GetNumAtoms():
                atoms.append(at)
                colors[at] = palette[f % len(palette)]
    d = rdMolDraw2D.MolDraw2DSVG(440, 320)
    d.drawOptions().addStereoAnnotation = False
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol, highlightAtoms=atoms, highlightAtomColors=colors)
    d.FinishDrawing()
    return Response(d.GetDrawingText(), media_type="image/svg+xml",
                    headers={"Cache-Control": "public, max-age=86400"})


# Serve the static page too, when it sits next to the server.
_site = os.path.join(os.path.dirname(HERE), "site")
if os.path.isdir(_site):
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=_site, html=True), name="site")
