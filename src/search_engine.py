import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from typing import List, Dict, Union

class SearchEngine:
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.documents = []
        self.doc_ids = []

    def add_documents(self, corpus: Dict[str, str]) -> None:
        doc_ids = list(corpus.keys())
        doc_texts = [corpus[doc_id] for doc_id in doc_ids]

        # Store documents
        self.documents.extend(doc_texts)
        self.doc_ids.extend(doc_ids)

        # Generate embeddings for new documents
        new_embeddings = self.model.encode(
            doc_texts,
            convert_to_tensor=False,
            show_progress_bar=True,
            normalize_embeddings=True
        )

        new_embeddings = np.array(new_embeddings).astype('float32')

        # Initialize or update FAISS index
        if self.index is None:
            dimension = new_embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dimension)
        self.index.add(new_embeddings)

    def search(self, query_text: str, top_k: int = 10) -> List[Dict[str, Union[str, float]]]:
        """
        Search related documents to the query and return a list of {'doc_id': ..., 'document': ...}
        """
        if self.index is None:
            raise ValueError("No documents indexed. Call add_documents() first.")
        
        # Encode query
        query_embedding = self.model.encode(
            [query_text],
            convert_to_tensor=False,
            normalize_embeddings=True
        )
        
        # Search
        scores, indices = self.index.search(query_embedding, top_k)
        
        # Map FAISS indices to document info
        results = []
        for score, idx in zip(scores[0], indices[0]):
            results.append({
                'doc_id': self.doc_ids[idx],
                'document': self.documents[idx],
                'score': float(score),
            })
        
        return results