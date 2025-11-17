import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import argparse
from src.data_loader import load_cosqa_data
from src.evaluation import evaluate_search_engine
from src.search_engine import SearchEngine
from src.train import train_model
from src.data_loader import load_cosqa_train_pairs
import pandas as pd
from config import (
    BASE_MODEL_NAME,
    TOP_K,
    TRAIN_EPOCHS,
    TRAIN_BATCH_SIZE,
    TRAIN_LEARNING_RATE,
    TRAIN_SEED,
    FINE_TUNED_MODEL_PATH
)

def run_fine_tuning_and_evaluation():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=BASE_MODEL_NAME, help="Model name or path")
    parser.add_argument("--output_dir", default=FINE_TUNED_MODEL_PATH, help="Output path")
    parser.add_argument("--epochs", type=int, default=TRAIN_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=TRAIN_BATCH_SIZE)
    parser.add_argument("--k", type=int, default=TOP_K, help="Top-k for metrics")
    args = parser.parse_args()

    # Fine-tune
    # Load training data
    train_pairs = load_cosqa_train_pairs()  # List[(query, code)]
    print(f"Loaded {len(train_pairs)} training pairs.")

    model, loss_history = train_model(
        model_name=args.model,
        train_pairs=train_pairs,
        output_path=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=TRAIN_LEARNING_RATE,
        seed=TRAIN_SEED
    )

    print(f"✅ Training complete. Final loss: {loss_history[-1]:.4f}")
    

    # Evaluate baseline
    print("\nEvaluating baseline...")
    corpus, _, test_queries_with_positives = load_cosqa_data('test')

    engine_baseline = SearchEngine(args.model)
    engine_baseline.add_documents(corpus)
    metrics_baseline = evaluate_search_engine(engine_baseline, test_queries_with_positives, k=args.k)

    # Evaluate fine-tuned
    print("Evaluating fine-tuned model...")
    engine_finetuned = SearchEngine(args.output_dir)
    engine_finetuned.add_documents(corpus)
    metrics_finetuned = evaluate_search_engine(engine_finetuned, test_queries_with_positives, k=args.k)

    # Compare
    # Build comparison table
    df_metrics = pd.DataFrame({
        "Metric": ["Recall@10", "MRR@10", "NDCG@10"],
        "Baseline": [
            metrics_baseline["recall@k"],
            metrics_baseline["mrr@k"],
            metrics_baseline["ndcg@k"]
        ],
        "Fine-tuned": [
            metrics_finetuned["recall@k"],
            metrics_finetuned["mrr@k"],
            metrics_finetuned["ndcg@k"]
        ]
    })
    df_metrics["Change"] = df_metrics["Fine-tuned"] - df_metrics["Baseline"]
    df_metrics["Change (%)"] = df_metrics["Change"] / df_metrics["Baseline"] * 100

    print(df_metrics.to_string(index=False, float_format="{:.4f}".format))

if __name__ == "__main__":
    run_fine_tuning_and_evaluation()