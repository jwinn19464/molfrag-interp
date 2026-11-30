# Demo: live fragment explanations

Two pages and one small backend.

| File | What it is |
|---|---|
| `site/index.html` | **Live demo.** Type any SMILES, get the fragment graph, the GIN prediction, exact Shapley values, Grad-CAM, GNNExplainer, attention, and a Claude-written rationale. |
| `site/gallery.html` | **Precomputed gallery.** Browses `demo_data.json` from the Colab run, including the real GSPELL rationales. Works as a static file with no backend. |
| `server/app.py` | FastAPI backend. Imports the project's own modules, so the numbers match the pipeline. CPU only. |

## What the demo can and cannot show

Everything except the rationale is the real pipeline: `fragment_graphs.fragment_graph` builds
the graph, the trained fragment-GIN predicts, and `faithfulness.analyse_molecule` enumerates
all 2^n fragment subsets for exact Shapley values.

**The live demo does not run GSPELL.** GSPELL injects the projector's soft prompts through
`inputs_embeds`, and no hosted LLM API — Claude's included — accepts embeddings. So the two
Claude buttons are:

- **"Explain from text alone"** — the project's own text-only baseline. It uses
  `build_user_prompt(..., with_soft=False)` and `SYSTEM_PROMPT` unchanged and is parsed by
  the same `parse_support`, so it is directly comparable to the `llm_*` columns in the
  results tables. It is *not* GSPELL and the page says so.
- **"Narrate the Shapley values"** — Claude is handed the exact Shapley numbers and writes
  them up in plain language. Faithfulness comes from Shapley; Claude only does the prose.
  This is the TAGExplainer / GraphXAIN pattern cited in the related work.

Real GSPELL output lives in the gallery, where it was produced on a GPU.

## Setup

```bash
cd demo/server
pip install -r requirements.txt

export ANTHROPIC_API_KEY=sk-ant-...      # omit to run with no rationale buttons
export MOLFRAG_REPO=/path/to/molfrag-interp
export MOLFRAG_MODELS=$MOLFRAG_REPO/demo_model
uvicorn app:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/` — the server also serves `site/` when it sits one level up,
so the page and the API share an origin and need no CORS setup.

`demo_model/` comes from the last cell of `notebooks/run_all.ipynb`: it writes
`manifest.json` plus a copy of each `{DATASET}_gin_seed0.pt` checkpoint. The thresholds live
in the manifest so regression datasets do not need their training graphs shipped too.

To host the page somewhere else (GitHub Pages, your portfolio), set the API base before the
page's script runs:

```html
<script>window.MOLFRAG_API = "https://your-backend.example.com";</script>
```

and set `ALLOW_ORIGINS=https://your-site.example.com` on the server.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Enables the rationale endpoints. Without it they return 503 and the page still works. |
| `CLAUDE_MODEL` | `claude-haiku-4-5` | Any Claude model. Haiku is plenty for this and keeps the cost near zero. |
| `MOLFRAG_REPO` | two levels up | Where the project modules live. |
| `MOLFRAG_MODELS` | `$MOLFRAG_REPO/demo_model` | Checkpoints and `manifest.json`. |
| `MOLFRAG_SEED` | `0` | Which seed's checkpoint to serve. |
| `RATE_PER_MIN` | `20` | Analyses per IP per minute. |
| `LLM_PER_MIN` | `5` | Claude calls per IP per minute. |
| `ALLOW_ORIGINS` | `*` | Comma-separated CORS origins. Narrow this in production. |

## Deploying

Any CPU host works — there is no GPU in this path.

- **Hugging Face Space (Docker, free CPU)** is the simplest. Add a `Dockerfile` that installs
  `requirements.txt` and runs `uvicorn app:app --host 0.0.0.0 --port 7860`, and put the key in
  the Space's secrets. Free Spaces sleep after inactivity, so the first request takes ~30 s.
- **Render / Fly.io / Railway** work the same way. Torch CPU is a large wheel, so expect a
  slow first build and pick an instance with at least 2 GB of RAM.
- **Modal** if you want scale-to-zero with fast cold starts.

### Before it is public

1. **Set a spend cap** on the Anthropic account. An open endpoint is how people get surprise bills.
2. Keep the rate limits on, and lower them if the demo gets attention. They are per-process
   and in-memory, so a multi-worker deployment gets a limit per worker — run one worker, or
   move the limiter to Redis.
3. Both the analysis and the LLM response are cached by canonical SMILES, so repeat visitors
   asking for aspirin cost nothing.
4. The API key stays on the server. Nothing in `site/` ever sees it.

## Cost

A request is roughly 600–900 input tokens and 300–500 output. On Haiku that is a fraction of
a cent, so $100 of credit is in the tens of thousands of requests. Sonnet writes noticeably
better chemistry prose at roughly ten times the price, which is still thousands of requests.

## Endpoints

| Route | Purpose |
|---|---|
| `GET /api/health` | Liveness, which datasets are loaded, whether the LLM is configured. |
| `GET /api/datasets` | Dataset list with what a positive prediction means for each. |
| `POST /api/analyze` | `{smiles, dataset}` → fragments, prediction, Shapley, Grad-CAM, GNNExplainer, attention. |
| `POST /api/explain` | `{smiles, dataset, mode}` with `mode` of `baseline` or `narrate`. |
| `GET /api/draw` | SVG of the molecule with the given fragments highlighted. |

Exact Shapley is capped at `MAX_FRAGMENTS_FOR_EXACT_SHAPLEY` (12) fragments. Larger molecules
still get a prediction and the gradient-based explainers; the page says why Shapley is absent.
