# High-Performance Search Engine (C++)

A dependency-free in-memory text search prototype using an inverted index and BM25 relevance scoring.

## Build and run
```bash
g++ -std=c++17 -O2 -Wall -Wextra search_engine.cpp -o search
./search
```
Enter a query such as `low latency search`.

## Implementation
- Tokenization and per-document term frequencies
- Inverted index: term -> document ID -> term frequency
- BM25-style ranking with document-length normalization
- Deterministic tie-breaking and top-k result limiting

## Next engineering steps
Add a benchmark harness, a compressed postings format, incremental indexing, persistence, concurrent query execution, and a larger relevance test collection. No throughput claims are made without benchmark results.
