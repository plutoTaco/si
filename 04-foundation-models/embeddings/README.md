# Embedding Models: Deep Dive

A nine-chapter series on embedding models, from the geometry of vector spaces to running an index in production. Start with the overview, [Embedding Models](../03-embedding-models.md), which gives the ten-minute version and a map of the series.

1. [The Geometry of Embeddings](01-geometry-and-similarity.md): similarity measures, normalization, high-dimensional space, pooling, anisotropy, the single-vector limit
2. [Contrastive Training](02-contrastive-training.md): InfoNCE, temperature, in-batch and hard negatives, distillation, the training pipeline
3. [Matryoshka and Quantization](03-matryoshka-and-quantization.md): fewer dimensions, fewer bits, rescoring
4. [Instruction-Tuned, LLM-Based and Long-Context Embedders](04-instruction-llm-and-long-context.md): prefixes and instructions, decoder LLMs as encoders, long context, late chunking
5. [Late Interaction and Learned Sparse](05-late-interaction-and-sparse.md): ColBERT, PLAID, MUVERA, SPLADE, BGE-M3
6. [Multimodal Embeddings](06-multimodal-embeddings.md): CLIP, SigLIP, the modality gap, ColPali, multimodal LLM embedders
7. [Benchmarking and MTEB](07-benchmarking-and-mteb.md): what the benchmarks measure and how they mislead; building your own eval
8. [Choosing, Fine-Tuning and Serving](08-choosing-fine-tuning-and-serving.md): selection, fine-tuning recipes, serving, cost, operations, privacy
9. [Embeddings in RAG](09-embeddings-in-rag.md): how it all connects to [09-rag](../../09-rag/)

Hands-on: [`code/26_embeddings_from_scratch.py`](../../code/26_embeddings_from_scratch.py) (NumPy only).
