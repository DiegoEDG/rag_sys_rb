from pathlib import Path

from langchain.chains import RetrievalQA
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, OllamaLLM


def main() -> None:
    # --- Setup paths
    here = Path(__file__).resolve().parent
    faiss_dir = here / "faiss_store"

    # --- Recreate the same embedding model used during ingest
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    # --- Load FAISS store from disk
    vectorstore = FAISS.load_local(
        str(faiss_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    print("✅ FAISS store loaded!")

    # --- Create retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 20})

    # --- Add cross-encoder reranking (English)
    cross_encoder = HuggingFaceCrossEncoder(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    compressor = CrossEncoderReranker(model=cross_encoder, top_n=5)
    reranking_retriever = ContextualCompressionRetriever(
        base_retriever=retriever,
        base_compressor=compressor,
    )

    # --- Initialize LLM
    # llm = OllamaLLM(model='llama2:13b')
    # llm = OllamaLLM(model='phi3:14b')
    llm = OllamaLLM(model="mistral-nemo:12b")
    print("🧠 Model ---> ", llm.model)

    # --- Create QA chain
    chain = RetrievalQA.from_chain_type(llm=llm, retriever=reranking_retriever)

    # --- Ask a question
    question = "¿What are the effects of being in tokyo?"
    print("🤔 Question:", question)
    response = chain.invoke({"query": question})

    # Response may be under 'result' or 'text' depending on version
    answer = response.get("result") or response.get("text") or str(response)
    print("🤖 Answer:", answer)


if __name__ == "__main__":
    main()
