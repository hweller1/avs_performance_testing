#!/usr/bin/env bash
# Wednesday staging for the sharding test: load + index BOTH sharded collections on <prefix>-sharded.
# Same sequence as run 2's chain_run2g_shard_load.sh (recovered from the session transcript, which only
# ever existed on the client host). Serial restores, ~25 min each; search indexes after. Resumable.
#   setsid nohup bash scripts/stage_run3_sharded.sh > logs/stage_run3_sharded.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.." && source .venv/bin/activate && set -a && . ./.env && set +a
export PYTHONUNBUFFERED=1 AVS_BENCH_URI="$AVS_V3_URI_SHARDED"
ARCH=${AVS_CORPUS_ARCHIVE:-text-embedding-amazon-voyage-129GB.archive.gz}
SRC=sample_vectors.amazon_ecommerce_voyage_latest_2048_binData
STATE=.stage_state_sharded; touch "$STATE"
step() { local name="$1"; shift
  if grep -qxF "$name" "$STATE"; then echo "[$(date -u +%H:%M:%S)] SKIP  $name"; return 0; fi
  echo "[$(date -u +%H:%M:%S)] START $name"; "$@"; local rc=$?; echo "[$(date -u +%H:%M:%S)] END   $name rc=$rc"
  [ $rc = 0 ] && echo "$name" >> "$STATE"; return $rc; }
[ -f "$ARCH" ] || { echo "archive missing: $ARCH"; exit 1; }

step setup python -m bench.shard_setup_two || exit 1
step restore_hashed mongorestore --uri "$AVS_V3_URI_SHARDED" --archive="$ARCH" --gzip --nsInclude "$SRC" \
     --numInsertionWorkersPerCollection=8 --noIndexRestore || exit 1
step restore_range mongorestore --uri "$AVS_V3_URI_SHARDED" --archive="$ARCH" --gzip --nsInclude "$SRC" \
     --nsFrom "$SRC" --nsTo sample_vectors.amazon_ecommerce_voyage_range \
     --numInsertionWorkersPerCollection=8 --noIndexRestore || exit 1
step verify python - <<"PY" || exit 1
import os, pymongo, config
c = pymongo.MongoClient(os.environ["AVS_BENCH_URI"], serverSelectionTimeoutMS=60000)
ok = True
for name in ("amazon_ecommerce_voyage_latest_2048_binData", "amazon_ecommerce_voyage_range"):
    coll = c[config.DB_NAME][name]
    n = coll.count_documents({})
    per = {d["shard"]: d["storageStats"]["count"] for d in coll.aggregate([{"$collStats": {"storageStats": {}}}])}
    print(f"[verify] {name}: {n:,} docs; per shard {per}")
    ok &= (n == 15313970)
raise SystemExit(0 if ok else 1)
PY
step highcard_hashed python - <<"PY"
import os, pymongo, config
h = pymongo.MongoClient(os.environ["AVS_BENCH_URI"], serverSelectionTimeoutMS=60000)[config.DB_NAME]["amazon_ecommerce_voyage_latest_2048_binData"]
if "idx_highcard" not in h.index_information():
    h.create_index([("highCardinalityCategoryInt", 1)], name="idx_highcard"); print("[index] idx_highcard created on hashed collection")
PY
step search_indexes python - <<"PY"
import os, time, pymongo, config
from bench.rebuild_indexes import definition
c = pymongo.MongoClient(os.environ["AVS_BENCH_URI"], serverSelectionTimeoutMS=60000)
names = ("amazon_ecommerce_voyage_latest_2048_binData", "amazon_ecommerce_voyage_range")
for n in names:
    coll = c[config.DB_NAME][n]
    if not list(coll.list_search_indexes()):
        for attempt in range(20):
            try:
                coll.create_search_index({"name": "binary-quantized", "type": "vectorSearch",
                                          "definition": definition("binary", "hnsw", "cosine")})
                print(f"[index] {n}: create issued"); break
            except Exception as e:
                print(f"[index] {n}: {type(e).__name__} {str(e)[:100]} (retry)"); time.sleep(120)
while True:
    st = {n: [(i.get("status"), i.get("queryable")) for i in c[config.DB_NAME][n].list_search_indexes()] for n in names}
    print("[index]", st, flush=True)
    if all(s and all(a == "READY" and b for a, b in s) for s in st.values()): break
    time.sleep(300)
PY
echo "[$(date -u +%H:%M:%S)] SHARD STAGING COMPLETE"
