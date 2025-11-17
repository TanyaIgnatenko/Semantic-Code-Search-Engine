import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import argparse
from src.data_loader import load_cosqa_data
from src.evaluation import evaluate_search_engine
from src.search_engine import SearchEngine
from config import BASE_MODEL_NAME, TOP_K

def evaluate_baseline_model():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=BASE_MODEL_NAME, help="Model name or path")
    parser.add_argument("--k", type=int, default=TOP_K, help="Top-k for metrics")
    args = parser.parse_args()

    corpus, _, queries_with_positives = load_cosqa_data('test')

    print("Initializing search engine...")
    engine = SearchEngine(args.model)
    engine.add_documents(corpus)

    print("Evaluating...")
    metrics = evaluate_search_engine(engine, queries_with_positives, k=args.k)

    print("\n📊 Results:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

if __name__ == "__main__":
    evaluate_baseline_model()