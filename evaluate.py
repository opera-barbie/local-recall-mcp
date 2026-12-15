#!/usr/bin/env python3
"""
Taiji Evaluation Script
Computes Recall@k, MRR, nDCG@3 on golden set.
Usage: python evaluate.py [--gate] [--k 3] [--threshold 0.82] [--golden tests/golden_set.jsonl]
       python evaluate.py --append-case "query" "relevant-doc" [--golden path]  (Fase 5C, dedup)
Exit code: 0 if pass, 1 if --gate and metrics below threshold.
"""

import sys
import json
import argparse
import os
import math
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from taiji_vectordb import TaijiVectorDB


def load_golden_set(path: str):
    """Load golden set from JSONL file."""
    golden = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            golden.append(json.loads(line))
    return golden


def compute_metrics(results, gold_slugs, k):
    """Compute Recall@k, MRR, nDCG@k for a single query."""
    # Extract slugs from results
    result_slugs = []
    for r in results:
        meta = r.get('metadata', {})
        slug = meta.get('slug', '')
        if slug:
            result_slugs.append(slug)

    # Normalize gold slugs (remove #chunk suffix)
    gold_normalized = set(g.split('#')[0] for g in gold_slugs)

    # Recall@k
    hits = sum(1 for s in result_slugs[:k] if s in gold_normalized)
    recall = hits / len(gold_normalized) if gold_normalized else 0.0

    # MRR
    mrr = 0.0
    for i, s in enumerate(result_slugs[:k]):
        if s in gold_normalized:
            mrr = 1.0 / (i + 1)
            break

    # nDCG@k
    rel_count = min(len(gold_normalized), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(rel_count))
    dcg = 0.0
    for i, s in enumerate(result_slugs[:k]):
        if s in gold_normalized:
            dcg += 1.0 / math.log2(i + 2)  # log2(i+2) for 1-indexed
    ndcg = dcg / idcg if idcg > 0 else 0.0

    return recall, mrr, ndcg


def run_evaluation(db, golden_set, k=3, feel_threshold=None):
    """Run evaluation on golden set."""
    recalls = []
    mrrs = []
    ndcgs = []

    for item in golden_set:
        query = item['query']
        gold = item['gold']

        res = db.ask(query, top_k=k, feel_threshold=feel_threshold)
        recall, mrr, ndcg = compute_metrics(res, gold, k)

        recalls.append(recall)
        mrrs.append(mrr)
        ndcgs.append(ndcg)

    return {
        'recall@{}'.format(k): sum(recalls) / len(recalls) if recalls else 0.0,
        'mrr': sum(mrrs) / len(mrrs) if mrrs else 0.0,
        'ndcg@{}'.format(k): sum(ndcgs) / len(ndcgs) if ndcgs else 0.0,
        'num_queries': len(golden_set),
    }


def print_table(before, after, k):
    """Print before/after comparison table."""
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS (k={})".format(k))
    print("=" * 60)
    print("{:<20} {:>12} {:>12} {:>12}".format("Metric", "Before", "After", "Delta"))
    print("-" * 60)

    metrics = ['recall@{}'.format(k), 'mrr', 'ndcg@{}'.format(k)]
    for m in metrics:
        b = before.get(m, 0.0)
        a = after.get(m, 0.0)
        delta = a - b
        sign = "+" if delta > 0 else ""
        print("{:<20} {:>12.4f} {:>12.4f} {:>+12.4f}".format(m.upper(), b, a, delta))

    print("-" * 60)
    print("Queries evaluated: {}".format(after.get('num_queries', 0)))
    print("=" * 60 + "\n")


def append_case(path: str, query: str, doc: str) -> int:
    """Fase 5C: tambah satu kasus terverifikasi (query, doc) ke golden set JSONL tanpa duplikat.
    - query sama + doc sama -> no-op (tidak menulis baris ganda)
    - query sama + doc baru -> doc digabung ke entry yang ada
    - query baru -> entry baru ditambahkan
    Return: 0 sukses, 1 error input."""
    query = (query or "").strip()
    doc = (doc or "").strip()
    if not query or not doc:
        print("ERROR: --append-case butuh QUERY dan DOC non-kosong")
        return 1
    entries = load_golden_set(path) if os.path.exists(path) else []
    for e in entries:
        if (e.get("query") or "").strip() == query:
            gold = e.setdefault("gold", [])
            if doc in gold:
                print("SKIP: case sudah ada (query+doc identik), tidak menulis duplikat")
                return 0
            gold.append(doc)
            print("UPDATED: doc digabung ke query yang ada ({} gold)".format(len(gold)))
            break
    else:
        entries.append({"query": query, "gold": [doc]})
        print("APPENDED: case baru (total {} queries)".format(len(entries)))
    with open(path, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    return 0


def main():
    parser = argparse.ArgumentParser(description='Taiji VectorDB Evaluation')
    parser.add_argument('--gate', action='store_true', help='Exit non-zero if metrics below threshold')
    parser.add_argument('--k', type=int, default=3, help='Top-k for recall/ndcg')
    parser.add_argument('--threshold', type=float, default=0.82, help='Feel threshold')
    parser.add_argument('--golden', type=str, default='tests/golden_set.jsonl', help='Golden set path')
    parser.add_argument('--min-recall', type=float, default=0.35, help='Minimum recall@k for gate')
    parser.add_argument('--min-mrr', type=float, default=0.75, help='Minimum MRR for gate')
    parser.add_argument('--min-ndcg', type=float, default=0.40, help='Minimum nDCG@k for gate')
    parser.add_argument('--append-case', nargs=2, metavar=('QUERY', 'DOC'), default=None,
                        help='Fase 5C: append kasus terverifikasi ke golden set (dedup) lalu exit')
    args = parser.parse_args()

    # Fase 5C: mode append-case — tidak inisialisasi DB, tidak evaluasi
    if args.append_case is not None:
        sys.exit(append_case(args.golden, args.append_case[0], args.append_case[1]))

    # Load golden set
    if not os.path.exists(args.golden):
        print("ERROR: Golden set not found: {}".format(args.golden))
        sys.exit(1)

    golden_set = load_golden_set(args.golden)
    print("Loaded {} queries from {}".format(len(golden_set), args.golden))

    # Initialize DB
    print("Initializing TaijiVectorDB...")
    db = TaijiVectorDB()
    print("DB ready: {} chunks, dim={}".format(len(db.texts), db.dim))

    # Run evaluation WITH feel_threshold
    print("\nRunning evaluation WITH feel_threshold={}...".format(args.threshold))
    metrics_with = run_evaluation(db, golden_set, k=args.k, feel_threshold=args.threshold)

    # Run evaluation WITHOUT feel_threshold (baseline)
    print("Running evaluation WITHOUT feel_threshold...")
    metrics_without = run_evaluation(db, golden_set, k=args.k, feel_threshold=None)

    # Print comparison
    print_table(metrics_without, metrics_with, args.k)

    # Gate check
    if args.gate:
        passed = True
        reasons = []

        if metrics_with['recall@{}'.format(args.k)] < args.min_recall:
            passed = False
            reasons.append("Recall@{} {:.4f} < {:.4f}".format(args.k, metrics_with['recall@{}'.format(args.k)], args.min_recall))

        if metrics_with['mrr'] < args.min_mrr:
            passed = False
            reasons.append("MRR {:.4f} < {:.4f}".format(metrics_with['mrr'], args.min_mrr))

        if metrics_with['ndcg@{}'.format(args.k)] < args.min_ndcg:
            passed = False
            reasons.append("nDCG@{} {:.4f} < {:.4f}".format(args.k, metrics_with['ndcg@{}'.format(args.k)], args.min_ndcg))

        if passed:
            print("GATE PASSED: All metrics above thresholds.")
            sys.exit(0)
        else:
            print("GATE FAILED:")
            for r in reasons:
                print("  - {}".format(r))
            sys.exit(1)

    # Print summary without gate
    print("Summary (with feel_threshold={}):".format(args.threshold))
    for m, v in metrics_with.items():
        if m != 'num_queries':
            print("  {}: {:.4f}".format(m.upper(), v))


if __name__ == '__main__':
    main()