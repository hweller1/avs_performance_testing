# Gen 2 benchmark harness

The code that produced every gen 2 number. [METHODOLOGY.md](../METHODOLOGY.md) explains what is
measured and why; this file explains how to run it.

## Layout

| Path | What it is |
|---|---|
| `config.py` | Single source of truth: corpus, fields, index definitions, filters, gates |
| `bench/run_*.py` | Runners, one per test (sweep, throughput, filters, exact search, multidim, quality) |
| `bench/core.py` | Timing, recall, network-floor measurement and provenance shared by every runner |
| `bench/probe_build.py` | Reads the mongot build and feature-flag state from a `$vectorSearch` explain |
| `bench/verify.py` | Gates every results CSV before it can be published |
| `bench/figspec/export.py`, `bench/render/` | Turn pinned CSVs into `points.csv` and the published figures |
| `scripts/stage_run3_*.sh` | Load the corpus, derive the multi-dimension copy and the collection-size series, build indexes |
| `scripts/chain_run3_*.sh` | Run each cluster's full test sequence; resumable, gated, checkpointed |
| `query_set_real_voyage-3.5_2048.*`, `queries_run2.txt` | The 950 query phrases and their `voyage-3.5` embeddings |
| `*_query_embeddings_voyage-3.5.csv` | The same queries at 256, 512, 1024 and 2048 dimensions |

## Environment

- **Clusters:** MongoDB Atlas, AWS `us-east-1`, M50 with 2× `S80_HIGHCPU_NVME` Search Nodes, one
  cluster per role (`binscalar`, `unquant`, `exact`, `sharded`). See METHODOLOGY.md.
- **Client:** an `m6i.4xlarge` in the same region. Every run measures its own network floor and
  refuses to publish above p50 3 ms.
- **Python 3.12:** `python -m venv .venv && .venv/bin/pip install -r requirements.txt`.

Create `.env` in this directory (it is gitignored):

```bash
AVS_V3_URI_BINSCALAR=mongodb+srv://<user>:<password>@<binscalar-host>/
AVS_V3_URI_UNQUANT=mongodb+srv://<user>:<password>@<unquant-host>/
AVS_V3_URI_EXACT=mongodb+srv://<user>:<password>@<exact-host>/
AVS_V3_URI_SHARDED=mongodb+srv://<user>:<password>@<sharded-host>/
AVS_CORPUS_ARCHIVE=/path/to/text-embedding-amazon-voyage-129GB.archive.gz
VOYAGE_API_KEY=<only needed to rebuild the query set or the BEIR corpus>
```

## Running it

1. **Stage** (hours; mostly server-side index builds):
   `bash scripts/stage_run3_main.sh`, `bash scripts/stage_run3_exact.sh`, `bash scripts/stage_run3_sharded.sh`.
2. **Wait** until every index is `READY` and Search CPU is idle: `python -m bench.verify --live`.
3. **Probe the build** on every cluster: `python -m bench.probe_build --label <role> --index <index>`,
   then `python -m bench.probe_build --compare binscalar,unquant,exact,sharded`.
4. **Run the chains**, one per cluster, with the probed build pinned:
   `EXPECT_MONGOT=<version> RUN3_LABELS=<role> bash scripts/chain_run3_<role>.sh`.
   Each chain aborts rather than record a number it can't stand behind: wrong build, network
   floor above the bar, or queries that silently took a different execution path.
5. **Verify and export:** `python -m bench.verify <csv>` per file, then
   `python -m bench.dashboard all`. The export reads `AVS_RESULTS` (default `results/2026_08_runs`) and writes
   `points.csv`, `manifest.json`, the figures and `index.html` to `AVS_DASH_OUT`.

To regenerate the published figures from the published data without a cluster:

```bash
AVS_RESULTS=../results/run3/raw AVS_DASH_OUT=/tmp/run3 python -m bench.dashboard all
```

This reproduces `../results/run3/points.csv` and the 20 PNGs in `../figures/run3/` exactly.

Exact-search ground truth (ENN) is built once per corpus, field and representation with
`python -m bench.run_sweep --enn-only`, never next to a timed run.
