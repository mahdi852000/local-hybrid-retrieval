import argparse
from pathlib import Path
from time import perf_counter

from src.ingestion.document_loader import DocumentLoader
from src.ingestion.text_extractor import TextExtractor
from src.preprocessing.text_chunker import TextChunker

from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.embedding_service import EmbeddingService
from src.retrieval.semantic_retriever import SemanticRetriever
from src.retrieval.reciprocal_rank_fusion import ReciprocalRankFusion
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.retrieval_pipeline import RetrievalPipeline

from src.reranking.cross_encoder_reranker import CrossEncoderReranker
from src.generation.context_builder import ContextBuilder
from src.generation.prompt_builder import PromptBuilder
from src.generation.ollama_client import OllamaClient
from src.rag.rag_pipeline import RAGPipeline


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Local Hybrid Document Retrieval System"
    )

    parser.add_argument(
        "--documents",
        type=Path,
        default=Path("data/documents"),
        help="Directory containing PDF and TXT documents"
    )

    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="Search query"
    )

    parser.add_argument(
        "--mode",
        choices=["bm25", "semantic", "hybrid", "reranked"],
        default="hybrid",
        help="Retrieval method"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of search results"
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=150,
        help="Maximum number of words per chunk"
    )

    parser.add_argument(
        "--overlap",
        type=int,
        default=30,
        help="Number of overlapping words"
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Generate an answer using a local LLM"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="qwen3:8b",
        help="Ollama model name"
    )

    args = parser.parse_args()

    if not args.documents.is_dir():
        parser.error("Document directory does not exist")

    if not args.query.strip():
        parser.error("Query must not be empty")

    if args.top_k <= 0:
        parser.error("top-k must be positive")

    if args.chunk_size <= 0:
        parser.error("chunk-size must be positive")

    if not 0 <= args.overlap < args.chunk_size:
        parser.error("Invalid chunk overlap")

    return args


def create_pipeline() -> RetrievalPipeline:

    embedding_service = EmbeddingService()

    bm25_retriever = BM25Retriever()

    semantic_retriever = SemanticRetriever(
        embedding_service
    )

    fusion = ReciprocalRankFusion()

    hybrid_retriever = HybridRetriever(
        bm25_retriever=bm25_retriever,
        semantic_retriever=semantic_retriever,
        fusion=fusion
    )

    reranker = CrossEncoderReranker()

    return RetrievalPipeline(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker
    )


def main():

    args = parse_arguments()

    loader = DocumentLoader()
    extractor = TextExtractor()

    chunker = TextChunker(
        chunk_size=args.chunk_size,
        overlap=args.overlap
    )

    print("\nLocal Hybrid Document Retrieval")
    print("=" * 60)

    documents = loader.load_documents(args.documents)

    if not documents:
        print("No supported documents found.")
        return

    document_map = {
        document.id: document
        for document in documents
    }

    all_chunks = []

    for document in documents:

        pages = extractor.extract(document)

        chunks = chunker.chunk(pages)

        all_chunks.extend(chunks)

    if not all_chunks:
        print("No searchable text found.")
        return

    print(f"Documents: {len(documents)}")
    print(f"Chunks: {len(all_chunks)}")

    print("\nLoading retrieval models...")

    pipeline = create_pipeline()

    print("Building retrieval index...")

    pipeline.build_index(all_chunks)

    if args.generate:

        rag_pipeline = RAGPipeline(
            retrieval_pipeline=pipeline,
            context_builder=ContextBuilder(),
            prompt_builder=PromptBuilder(),
            ollama_client=OllamaClient(
                model=args.model
            )
        )

        print(f"\nQuery: {args.query}")
        print(f"Mode: {args.mode}")
        print(f"Model: {args.model}")
        print("\nGenerating answer...")

        start = perf_counter()

        result = rag_pipeline.answer(
            query=args.query,
            document_map=document_map,
            mode=args.mode,
            top_k=args.top_k
        )

        latency_ms = (perf_counter() - start) * 1000

        print("\nAnswer:")
        print("-" * 60)
        print(result.answer)

        print("\nRetrieved Sources:")

        for index, source in enumerate(
                result.sources,
                start=1
        ):
            chunk = source.chunk
            document = document_map[chunk.document_id]

            page = (
                chunk.page_number
                if chunk.page_number is not None
                else "N/A"
            )

            print(
                f"[S{index}] "
                f"{document.file_name} | "
                f"Page: {page}"
            )

        print(f"\nRAG latency: {latency_ms:.2f} ms")

        return

    print(f"\nQuery: {args.query}")
    print(f"Mode: {args.mode}")
    print(f"Top K: {args.top_k}")

    start = perf_counter()

    results = pipeline.search(
        query=args.query,
        mode=args.mode,
        top_k=args.top_k
    )

    latency_ms = (perf_counter() - start) * 1000

    print(f"Search latency: {latency_ms:.2f} ms")
    print(f"Results found: {len(results)}")

    if not results:
        print("\nNo matching results found.")
        return

    for result in results:

        chunk = result.chunk
        document = document_map[chunk.document_id]

        page = (
            chunk.page_number
            if chunk.page_number is not None
            else "N/A"
        )

        print("\n" + "-" * 60)

        print(f"Rank: {result.rank}")
        print(f"Score: {result.score:.4f}")
        print(f"Method: {result.retrieval_method}")

        print(f"Source: {document.file_name}")
        print(f"Path: {document.file_path}")
        print(f"Page: {page}")
        print(f"Chunk ID: {chunk.id}")

        print(f"\n{chunk.text}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()