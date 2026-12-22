from src.models.document import Document
from src.models.rag_result import RAGResult

from src.retrieval.retrieval_pipeline import (
    RetrievalPipeline,
    RetrievalMode
)

from src.generation.context_builder import ContextBuilder
from src.generation.prompt_builder import PromptBuilder
from src.generation.ollama_client import OllamaClient


class RAGPipeline:

    def __init__(
        self,
        retrieval_pipeline: RetrievalPipeline,
        context_builder: ContextBuilder,
        prompt_builder: PromptBuilder,
        ollama_client: OllamaClient
    ):

        self.retrieval_pipeline = retrieval_pipeline
        self.context_builder = context_builder
        self.prompt_builder = prompt_builder
        self.ollama_client = ollama_client

    def answer(
        self,
        query: str,
        document_map: dict[str, Document],
        mode: RetrievalMode = "hybrid",
        top_k: int = 5
    ) -> RAGResult:

        if not query.strip():
            raise ValueError("Query must not be empty")

        results = self.retrieval_pipeline.search(
            query=query,
            mode=mode,
            top_k=top_k
        )

        if not results:

            return RAGResult(
                query=query,
                answer="No relevant documents were found.",
                context="",
                sources=[]
            )

        context = self.context_builder.build(
            results=results,
            document_map=document_map
        )

        prompt = self.prompt_builder.build(
            query=query,
            context=context
        )

        answer = self.ollama_client.generate(prompt)

        return RAGResult(
            query=query,
            answer=answer,
            context=context,
            sources=results
        )