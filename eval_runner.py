"""
eval_runner.py — Run 50 golden Q&A pairs against the live system.
Logs full metrics to DagsHub MLflow.

Usage: python eval_runner.py
"""
import sys, json, time, os
import dagshub
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

dagshub.init(repo_owner='Zappy17', repo_name='ai-lawyer', mlflow=True)

from AI_Lawyer.config.configuration import ConfigurationManager
from AI_Lawyer.components.query_router import QueryRouter
from AI_Lawyer.pipeline.stage03_embedding_creation import LocalSentenceTransformerEmbeddings


def run_eval():
    with open("eval_queries.json") as f:
        data = json.load(f)

    queries = data["queries"]
    config_manager = ConfigurationManager()
    emb_cfg = config_manager.get_embeddings_config()
    embedding = LocalSentenceTransformerEmbeddings(emb_cfg.model)
    router = QueryRouter(config_manager=config_manager, embedding_model=embedding)

    # ── Per-domain tracking ───────────────────────────────────────────────────
    domain_stats: dict = {}   # {domain: {correct, total}}
    routing_correct = 0
    routing_wrong   = []
    latencies       = []

    print(f"\nRunning {len(queries)} eval queries...\n{'='*60}")

    for q in queries:
        query    = q["query"]
        expected = q["domain"]

        # Track per-domain
        if expected not in domain_stats:
            domain_stats[expected] = {"correct": 0, "total": 0}
        domain_stats[expected]["total"] += 1

        t0 = time.perf_counter()
        try:
            domain, _, _ = router.route_query(query)
            latency = time.perf_counter() - t0
            latencies.append(latency)

            if domain == expected:
                routing_correct += 1
                domain_stats[expected]["correct"] += 1
            else:
                routing_wrong.append({
                    "id":       q["id"],
                    "query":    query[:60],
                    "expected": expected,
                    "got":      domain,
                    "latency":  round(latency, 3),
                })
        except Exception as exc:
            routing_wrong.append({
                "id":       q["id"],
                "query":    query[:60],
                "expected": expected,
                "got":      f"ERROR: {exc}",
                "latency":  0,
            })

    routing_accuracy = routing_correct / len(queries)

    # ── Console output ────────────────────────────────────────────────────────
    print(f"Routing accuracy: {routing_correct}/{len(queries)} = {routing_accuracy:.1%}")

    if routing_wrong:
        print("\nRouting failures:")
        for w in routing_wrong:
            print(f"  [{w['id']}] expected={w['expected']:<25} got={w['got']:<25} | {w['query']}")

    print(f"\nPer-domain accuracy:")
    for domain, stats in sorted(domain_stats.items()):
        pct = stats["correct"] / stats["total"] * 100
        bar = "█" * int(pct / 10) + "░" * (10 - int(pct / 10))
        print(f"  {domain:<30} {bar}  {stats['correct']}/{stats['total']} ({pct:.0f}%)")

    avg_latency = sum(latencies) / len(latencies) if latencies else 0
    print(f"\nAvg routing latency: {avg_latency*1000:.1f}ms")

    # ── Log to DagsHub MLflow ─────────────────────────────────────────────────
    try:
        import mlflow
        mlflow.set_experiment("ai_lawyer_eval")

        with mlflow.start_run(run_name=f"eval_{int(time.time())}"):

            # Overall metrics
            mlflow.log_metric("routing_accuracy",   routing_accuracy)
            mlflow.log_metric("routing_correct",    routing_correct)
            mlflow.log_metric("routing_total",      len(queries))
            mlflow.log_metric("routing_failures",   len(routing_wrong))
            mlflow.log_metric("avg_routing_latency_ms", avg_latency * 1000)

            # Per-domain accuracy metrics
            for domain, stats in domain_stats.items():
                acc = stats["correct"] / stats["total"]
                mlflow.log_metric(f"domain_acc_{domain}", acc)

            # Tags
            mlflow.set_tags({
                "eval_version":  data.get("version", "1.0"),
                "total_queries": str(len(queries)),
                "environment":   os.environ.get("APP_ENV", "dev"),
                "pass":          str(routing_accuracy >= 0.80),
            })

            # Save failures as artifact
            if routing_wrong:
                import tempfile
                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".json", delete=False
                ) as f:
                    json.dump(routing_wrong, f, indent=2)
                    tmp_path = f.name
                mlflow.log_artifact(tmp_path, artifact_path="failures")
                os.unlink(tmp_path)

        print("\nMLflow: full metrics logged to DagsHub")
        print("View at: https://dagshub.com/Zappy17/ai-lawyer/experiments")

    except Exception as exc:
        print(f"\nMLflow logging skipped: {exc}")

    # ── Pass / Fail ───────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    if routing_accuracy >= 0.80:
        print(f"PASS — routing accuracy {routing_accuracy:.1%} >= 80% threshold")
    else:
        print(f"FAIL — routing accuracy {routing_accuracy:.1%} < 80% threshold")
        sys.exit(1)


if __name__ == "__main__":
    run_eval()