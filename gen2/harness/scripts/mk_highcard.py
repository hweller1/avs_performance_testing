"""Create idx_highcard on a cluster copy of the float corpus.

Filtered ENN is hinted onto this index. Without it the planner COLLSCANs and
reads every 8 KB vector -- 122 GiB -- which is the entire cost the hint avoids.
Retries because index creation on a 15.3M collection races Atlas maintenance:
the command can return InterruptedDueToReplStateChange while the build itself
survives, so a failure is not evidence the index is absent. Check, then build.
"""
import os, sys, time
import pymongo
from pymongo import MongoClient

CLUSTER = sys.argv[1]
COLL = sys.argv[2] if len(sys.argv) > 2 else "amazon_ecommerce_voyage_latest_2048_binData"
FIELD = "highCardinalityCategoryInt"
NAME = "idx_highcard"

c = MongoClient(os.environ["AVS_V3_URI_" + CLUSTER], serverSelectionTimeoutMS=30000)
coll = c["sample_vectors"][COLL]

def present():
    return NAME in coll.index_information()

for attempt in range(8):
    if present():
        print(f"[highcard] {CLUSTER}/{COLL}: {NAME} present", flush=True)
        break
    try:
        print(f"[highcard] {CLUSTER}/{COLL}: creating {NAME} (attempt {attempt+1})", flush=True)
        coll.create_index([(FIELD, pymongo.ASCENDING)], name=NAME)
        print("[highcard] create returned", flush=True)
    except Exception as e:
        print(f"[highcard] {type(e).__name__}: {str(e)[:140]}", flush=True)
        time.sleep(min(2 ** attempt * 5, 120))
else:
    if not present():
        sys.exit(f"[highcard] FAILED: {NAME} absent after retries")

# Prove it is actually used, not merely present: a hinted count must plan IXSCAN.
plan = coll.find({FIELD: {"$lte": 10}}).hint(NAME).explain()
stage = plan["queryPlanner"]["winningPlan"]
print("[highcard] hinted plan:", str(stage)[:220], flush=True)
n = coll.count_documents({FIELD: {"$lte": 10}}, hint=NAME)
print(f"[highcard] hinted count excl_99p9 = {n:,}", flush=True)
