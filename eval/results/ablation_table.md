| Retrieval Strategy | Hit@5 | Recall@5 | MRR | Keyword Coverage | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dense Only (FAISS) | 72.22% | 72.22% | 0.7222 | 70.83% | 230.0 |
| Sparse Only (BM25 + SciTerms) | 100.00% | 100.00% | 0.8704 | 94.44% | 2.7 |
| Hybrid (FAISS + BM25 + RRF) | 100.00% | 100.00% | 0.8287 | 100.00% | 72.1 |
| Hybrid + BGE Cross-Encoder | 100.00% | 100.00% | 1.0000 | 100.00% | 5857.0 |