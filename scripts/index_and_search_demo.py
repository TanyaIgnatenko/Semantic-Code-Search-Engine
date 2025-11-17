import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.search_engine import SearchEngine
from config import BASE_MODEL_NAME

def run_index_and_search_demo():
    model_name = BASE_MODEL_NAME
    engine = SearchEngine(model_name)

    test_corpus = {
        "add_func": "def add_numbers(a, b): return a + b",
        "multiply_func": "def multiply_numbers(x, y): return x * y",
        "factorial_func": "def factorial(n): return 1 if n == 0 else n * factorial(n-1)",
        "max_func": "def find_max(numbers): return max(numbers) if numbers else None",
        "sort_func": "def sort_list(items): return sorted(items)",
        "read_func": "def read_file(path): with open(path) as f: return f.read()"
    }

    engine.add_documents(test_corpus)
    print(f"✅ Indexed {len(test_corpus)} test functions.")

    queries = [
        "add two numbers",
        "multiply values",
        "recursive factorial",
        "find maximum in list",
        "sort array",
        "read file content"
    ]

    print("\n🔍 Semantic Code Search Demo:")
    for query in queries:
        results = engine.search(query, top_k=1)

        if results:
            best_match = results[0]["document"]
            print(f"Query: '{query}' -> {best_match}")
        else:
            print(f"Query: '{query}' -> No results found")

if __name__ == "__main__":
    run_index_and_search_demo()