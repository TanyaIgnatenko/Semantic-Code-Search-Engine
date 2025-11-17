from datasets import load_dataset

def _load_cosqa_components():
    """Load CoSQA corpus and queries dictionaries."""

    corpus_data = load_dataset("CoIR-Retrieval/cosqa", "corpus")
    queries_data = load_dataset("CoIR-Retrieval/cosqa", "queries")
    corpus = {item['_id']: item['text'] for item in corpus_data['corpus']}
    queries = {item['_id']: item['text'] for item in queries_data['queries']}
    dataset = load_dataset("CoIR-Retrieval/cosqa")

    return dataset, corpus, queries

def load_cosqa_data(split: str = 'test'):
    """
    Load CoSQA data for evaluation.
    
    Args:
        split: Dataset split to load ('train', 'test', or 'validation')
        
    Returns:
        tuple: (corpus, queries, positive_pairs)
        - corpus: dict {doc_id: code_text}
        - queries: dict {query_id: query_text} 
        - positive_pairs: list of (query_text, [relevant_doc_ids])
    """

    # Load dataset components
    dataset, corpus, queries = _load_cosqa_components()
    
    # Get the specified split data
    split_data = dataset[split]
    
    # Extract positive query-code pairs
    query_to_positives = {}
    
    for item in split_data:
        query_id = item['query-id']
        corpus_id = item['corpus-id']
        relevance_score = item['score']
        
        # Only use positive examples (score > 0)
        if relevance_score > 0:
            query_text = queries[query_id]
            
            if query_text not in query_to_positives:
                query_to_positives[query_text] = []
                
            query_to_positives[query_text].append(corpus_id)
    
    # Convert to list of (query, positives) for evaluation
    positive_pairs = list(query_to_positives.items())
    
    return corpus, queries, positive_pairs

def load_cosqa_train_pairs(split: str = 'train'):
    """
    Load CoSQA positive (query, code) pairs for training.

    Args:
        split: Dataset split to load ('train', 'test', or 'validation')
    
    Returns:
        List of (query_text, code_text) tuples representing positive examples 
        for training.
    """
    dataset, corpus, queries = _load_cosqa_components()
    
    pairs = []
    for item in dataset[split]:
        if item['score'] > 0:
            q = queries.get(item['query-id'])
            c = corpus.get(item['corpus-id'])
            if q and c:
                pairs.append((q, c))

    return pairs