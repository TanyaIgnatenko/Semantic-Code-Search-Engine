from src.data_loader import load_cosqa_data
from src.search_engine import SearchEngine
from src.evaluation import evaluate_search_engine
import pandas as pd
from config import BASE_MODEL_NAME

def compare_function_names_vs_bodies():
    """Compare metrics when using function names vs whole function bodies"""
    
    print("Running bonus experiment: Function Names vs. Full Bodies")
    
    corpus, _, test_queries = load_cosqa_data('test')
    
    # Extract function names from code bodies
    def extract_function_names(code_corpus):
        function_names_corpus = {}
        for doc_id, code in code_corpus.items():
            lines = code.strip().split('\n')
            for line in lines:
                if line.strip().startswith('def '):
                    func_name = line.strip().split('def ')[1].split('(')[0]
                    function_names_corpus[doc_id] = func_name
                    break
            # If no function name found, use first line
            if doc_id not in function_names_corpus:
                function_names_corpus[doc_id] = code.split('\n')[0][:50] + "..."
        return function_names_corpus
    
    function_names_corpus = extract_function_names(corpus)
    
    # Test with whole bodies
    print("\nTesting with whole function bodies...")
    body_engine = SearchEngine(BASE_MODEL_NAME)
    body_engine.add_documents(corpus)
    body_metrics = evaluate_search_engine(body_engine, test_queries, k=10)
    
    # Test with function names only
    print("\nTesting with function names only...")
    name_engine = SearchEngine(BASE_MODEL_NAME)
    name_engine.add_documents(function_names_corpus)
    name_metrics = evaluate_search_engine(name_engine, test_queries, k=10)
    
    # Comparison
    print("\n📊 Comparison: names vs bodies")

    metrics = ['recall@k', 'mrr@k', 'ndcg@k']
    
    diffs = [name_metrics[metric] - body_metrics[metric] for metric in metrics]

    df_metrics = pd.DataFrame({
            "Metric": metrics,
            "Full Bodies": [body_metrics[m] for m in metrics],
            "Function Names": [name_metrics[m] for m in metrics],
            'Difference (Names - Bodies)': diffs
    })
    print(df_metrics.to_string(index=False, float_format="{:.4f}".format))

    print("\nResults")
    if name_metrics['recall@k'] > body_metrics['recall@k']:
        print("Function names work better than whole bodies")
    else:
        print("Whole bodies work better than function names")
    
    return {
        'bodies': body_metrics,
        'names': name_metrics
    }