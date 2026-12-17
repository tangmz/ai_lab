# AI Engineering Lab curriculum

**Version 1.0 · Agreed 17 December 2026 · Ming Ze Tang**

[Website](https://www.mingzetang.dev/lab) · [Educational repository](https://github.com/tangmz/ai_lab) · [Editorial guidelines](EDITORIAL_GUIDELINES.md)

The Lab teaches readers to explain an algorithm, implement it and evaluate the decisions it makes. Each tutorial stands alone. Every module ends with a working project.

## Scope and sequence

The 12 modules and their order are agreed. The 86 lesson slots include 12 capstones. Unpublished titles are working questions. Let evidence shape the conclusion. Keep existing IDs and published URLs stable. Record agreed scope changes in both repositories under the same new version.

| Module | Subject | Lessons | Python directory |
|---|---|---:|---|
| 01 | Information Retrieval | 7 | `information_retrieval/` |
| 02 | Embeddings & Representation Learning | 7 | `embeddings/` |
| 03 | Entity Resolution & Relationship Extraction | 6 | `entity_resolution/` |
| 04 | Knowledge Graphs & Graph Intelligence | 7 | `knowledge_graphs/` |
| 05 | Recommendation Systems & Ranking | 7 | `recommendation_systems/` |
| 06 | Statistical & Predictive Modelling | 8 | `statistical_modelling/` |
| 07 | Tabular Machine Learning | 7 | `tabular_ml/` |
| 08 | Deep Learning & Transformers | 8 | `deep_learning/` |
| 09 | Generative AI & LLM Engineering | 7 | `generative_ai/` |
| 10 | Retrieval-Augmented Generation | 7 | `rag/` |
| 11 | Agentic AI & Autonomous Systems | 8 | `agentic_ai/` |
| 12 | Production AI Engineering & MLOps | 7 | `production_ai/` |

## Publication record at adoption

- 01.01 · [BM25](https://www.mingzetang.dev/lab/information-retrieval/bm25) · [Implementation](https://github.com/tangmz/ai_lab/tree/main/information_retrieval/bm25)
- 01.02 · [Semantic search](https://www.mingzetang.dev/lab/information-retrieval/semantic-search) · [Implementation](https://github.com/tangmz/ai_lab/tree/main/information_retrieval/semantic_search)

The remaining 84 lessons are planned. The website module index and repository README track current availability. Keep future work out of public lesson navigation until it exists.

## Next experiment · 01.03

Start in `ai_lab/information_retrieval/retrieval_evaluation/`. Reserve `/lab/information-retrieval/retrieval-evaluation` for the article. Ask whether returning the same relevant documents in a different order changes the experience. Use the Belfast listings for hand calculations and BEIR SciFact for a separate public benchmark. Save per-query results and a reproducible baseline for 01.04–01.06. The comparison between BM25 and dense retrieval belongs in 01.04.

## Part I · Search, representation and knowledge

### 01 · Information Retrieval

| ID | Tutorial | Technical focus |
|---|---|---|
| 01.01 | Why does BM25 prefer the shorter result? | Term frequency, inverse document frequency and length normalisation |
| 01.02 | Can you find coffee by searching for espresso? | Vocabulary mismatch, sentence embeddings and cosine similarity |
| 01.03 | How do we know whether a search engine is actually good? | Relevance judgements, precision, recall, MRR, MAP, NDCG and uncertainty |
| 01.04 | When does keyword search beat semantic search? | Controlled comparison of BM25 and dense retrieval |
| 01.05 | What happens when two search engines disagree? | Hybrid retrieval and reciprocal rank fusion |
| 01.06 | Why retrieve 100 documents just to return five? | Cross-encoder reranking, candidate recall and latency |
| 01.07 | **Capstone** · Build a hybrid search engine | Index a collection, retrieve, rerank and evaluate results |

### 02 · Embeddings & Representation Learning

| ID | Tutorial | Technical focus |
|---|---|---|
| 02.01 | How does a computer represent a word? | One-hot encoding and sparse vectors |
| 02.02 | How does Word2Vec learn meaning? | CBOW, skip-gram and negative sampling |
| 02.03 | Why does one word have several meanings? | Contextual representations and word sense |
| 02.04 | How do sentence embeddings learn similarity? | Siamese networks, contrastive objectives and InfoNCE |
| 02.05 | What happens inside a 768-dimensional vector? | Geometry, anisotropy, PCA and UMAP |
| 02.06 | Can we teach an embedding model a new domain? | Fine-tuning and hard negatives |
| 02.07 | **Capstone** · Train a domain-specific embedding model | Compare with the original model on held-out retrieval tasks |

### 03 · Entity Resolution & Relationship Extraction

| ID | Tutorial | Technical focus |
|---|---|---|
| 03.01 | Are these two companies actually the same? | Normalisation and deterministic matching |
| 03.02 | How different can two versions of a name look? | Levenshtein distance, Jaro–Winkler and fuzzy matching |
| 03.03 | How do we compare a million records efficiently? | Blocking and candidate generation |
| 03.04 | What is the probability that two records match? | Fellegi–Sunter and probabilistic linkage |
| 03.05 | Who founded, owns or invested in this company? | Named entity recognition and relation extraction |
| 03.06 | **Capstone** · Build a company identity resolution engine | Link public records and audit false merges and missed matches |

### 04 · Knowledge Graphs & Graph Intelligence

| ID | Tutorial | Technical focus |
|---|---|---|
| 04.01 | When does a graph database make sense? | Relational and graph modelling |
| 04.02 | How do we represent knowledge as a graph? | Nodes, edges, properties and triples |
| 04.03 | How are two companies connected? | Neo4j, Cypher and graph traversal |
| 04.04 | Who is the most influential person in a network? | PageRank and centrality measures |
| 04.05 | Can we discover hidden communities? | Louvain and community detection |
| 04.06 | Can we predict relationships that have yet to form? | Graph embeddings, link prediction and graph neural networks |
| 04.07 | **Capstone** · Build a corporate intelligence graph | Explore connections between companies, directors and investors with source provenance |

## Part II · Prediction and decision systems

### 05 · Recommendation Systems & Ranking

| ID | Tutorial | Technical focus |
|---|---|---|
| 05.01 | How would you recommend a film to a stranger? | Popularity baselines and cold start |
| 05.02 | Can similar users predict your preferences? | Collaborative filtering |
| 05.03 | What can missing ratings tell us? | Matrix factorisation and alternating least squares |
| 05.04 | How do recommenders retrieve candidates? | Two-tower models |
| 05.05 | How does a machine learn to rank? | Pointwise, pairwise and listwise losses, LambdaMART |
| 05.06 | Why do good recommendations become repetitive? | Diversity, exploration and feedback loops |
| 05.07 | **Capstone** · Build a personalised recommendation engine | Evaluate recommendations on a public dataset such as MovieLens |

### 06 · Statistical & Predictive Modelling

| ID | Tutorial | Technical focus |
|---|---|---|
| 06.01 | How much can we learn from a small sample? | Sampling, distributions and uncertainty |
| 06.02 | How does linear regression find the best line? | Least squares and residuals |
| 06.03 | How do we predict the probability of an event? | Logistic regression |
| 06.04 | Is this improvement statistically significant? | Hypothesis testing and effect sizes |
| 06.05 | What happens when new evidence arrives? | Bayesian inference |
| 06.06 | How certain should we be about a prediction? | Bootstrap, calibration and prediction intervals |
| 06.07 | Can yesterday predict tomorrow? | Time series and backtesting |
| 06.08 | **Capstone** · Build a forecasting system with uncertainty | Validate interval coverage and forecast error over time |

### 07 · Tabular Machine Learning

| ID | Tutorial | Technical focus |
|---|---|---|
| 07.01 | Why is your model suspiciously accurate? | Data leakage and validation |
| 07.02 | How does a decision tree make a decision? | Entropy and Gini impurity |
| 07.03 | Why can hundreds of trees outperform one? | Random forests and bagging |
| 07.04 | How does gradient boosting correct mistakes? | Residuals and boosting |
| 07.05 | Which boosting library fits the problem? | Controlled benchmarks of XGBoost, LightGBM and CatBoost |
| 07.06 | Why did the model make this prediction? | SHAP, feature importance and limits of explanations |
| 07.07 | **Capstone** · Build an explainable scoring system | Validate, calibrate and explain predictions |

## Part III · Deep learning and generative AI

### 08 · Deep Learning & Transformers

| ID | Tutorial | Technical focus |
|---|---|---|
| 08.01 | How does a neural network learn? | Neurons, activations and loss |
| 08.02 | How does backpropagation work? | The chain rule and gradients |
| 08.03 | Why does training sometimes fail? | Optimisers, learning rates and regularisation |
| 08.04 | How does a neural network read a sequence? | RNNs and LSTMs |
| 08.05 | Why does attention work? | Queries, keys and values |
| 08.06 | What happens inside a transformer? | Multi-head attention, residuals and positional encoding |
| 08.07 | How does a language model predict the next token? | Autoregression and decoding |
| 08.08 | **Capstone** · Build a miniature language model from scratch | Train and evaluate a small transformer in PyTorch |

### 09 · Generative AI & LLM Engineering

| ID | Tutorial | Technical focus |
|---|---|---|
| 09.01 | Why does tokenisation matter? | Byte pair encoding, context windows and cost |
| 09.02 | Why does an LLM give different answers? | Temperature, top-p and sampling |
| 09.03 | How do you design a reliable prompt? | Few-shot examples and prompt evaluation |
| 09.04 | How do you extract structured information? | JSON Schema and constrained generation |
| 09.05 | When should you fine-tune a language model? | Supervised fine-tuning, LoRA and QLoRA |
| 09.06 | How do you evaluate generated answers? | Human assessment, automated evaluation and LLM judges |
| 09.07 | **Capstone** · Build a document extraction pipeline | Validate schemas and measure field-level accuracy |

### 10 · Retrieval-Augmented Generation

| ID | Tutorial | Technical focus |
|---|---|---|
| 10.01 | Why does an LLM invent information? | Hallucination and grounding |
| 10.02 | How should we split a document? | Chunking, overlap and document structure |
| 10.03 | How do vector databases find neighbours so quickly? | Approximate nearest neighbours, HNSW and FAISS |
| 10.04 | How do we retrieve the right context? | Hybrid search, query rewriting and reranking |
| 10.05 | Can we verify every citation? | Attribution, entailment and evidence validation |
| 10.06 | When does GraphRAG outperform conventional RAG? | Graph retrieval and comparative evaluation |
| 10.07 | **Capstone** · Build an evidence-grounded research assistant | Measure retrieval quality and support for cited answers separately |

## Part IV · Autonomous and production AI

### 11 · Agentic AI & Autonomous Systems

| ID | Tutorial | Technical focus |
|---|---|---|
| 11.01 | What makes an AI agent an agent? | Agent loops, observations and state |
| 11.02 | How does an LLM use tools? | Function calling and tool schemas |
| 11.03 | How does MCP work under the hood? | Clients, servers, resources and tools |
| 11.04 | How should an agent remember information? | Working memory, episodic memory and retrieval |
| 11.05 | Can an agent plan before it acts? | ReAct, task decomposition and hierarchical task networks |
| 11.06 | Do multiple agents perform better than one? | Coordination and controlled comparisons |
| 11.07 | How do we prevent costly agent mistakes? | Permissions, verification and human approval |
| 11.08 | **Capstone** · Build an autonomous research and analysis system | Combine planning, tools, execution traces and oversight |

### 12 · Production AI Engineering & MLOps

| ID | Tutorial | Technical focus |
|---|---|---|
| 12.01 | How do you serve a machine learning model? | APIs, FastAPI and inference |
| 12.02 | How do you make an experiment reproducible? | Versioning and experiment tracking |
| 12.03 | How do you process thousands of AI requests? | Queues, workers, batching and Kafka |
| 12.04 | How do you reduce inference costs? | Caching, routing and quantisation |
| 12.05 | How do you know when a model is deteriorating? | Drift, observability and evaluation |
| 12.06 | How do you secure an AI application? | Access control, privacy and defensive testing |
| 12.07 | **Capstone** · Deploy and monitor a production AI system | Operate a service with automated tests, cost tracking and evaluation |
