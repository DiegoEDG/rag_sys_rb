import argparse
from pathlib import Path
from typing import List, Optional, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from pypdf import PdfReader

from text_cleaning import (
    collapse_whitespace,
    detect_repeating_edges,
    fix_hyphenation,
    llm_clean,
    normalize_bullets,
    remove_header_footer,
    sentence_filter,
    strip_page_numbers_lines,
    to_paragraphs,
)


def _extract_pdf_pages(pdf_path: Path) -> List[str]:
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"Error: file not found. Expected at {pdf_path}."
        )
    reader = PdfReader(str(pdf_path))
    pages_text: List[str] = []
    for page in reader.pages:
        try:
            t: Optional[str] = page.extract_text()
        except Exception:
            t = None
        if t:
            pages_text.append(t)
    return pages_text


def _preprocess_pdf_pages(pages_text: List[str]) -> str:
    header, footer = detect_repeating_edges(pages_text, k=max(2, len(pages_text) // 5))
    cleaned_pages: List[str] = []
    for p in pages_text:
        p = remove_header_footer(p, header, footer)
        p = strip_page_numbers_lines(p)
        p = fix_hyphenation(p)
        p = normalize_bullets(p)
        p = collapse_whitespace(p)
        p = to_paragraphs(p)
        cleaned_pages.append(p)
    text = "\n\n".join(cleaned_pages)
    text = sentence_filter(text)
    return text


def _preprocess_text_blob(text: str) -> str:
    text = normalize_bullets(text)
    text = collapse_whitespace(text)
    text = to_paragraphs(text)
    text = sentence_filter(text)
    return text


def load_text(
    input_path: Path,
    input_type: Optional[str] = None,
    apply_pre: bool = True,
    use_llm: bool = True,
    llm_model: str = "phi3:14b",
) -> Tuple[str, Optional[str]]:
    if not input_path.exists():
        raise FileNotFoundError(f"Error: file not found at {input_path}.")

    detected = input_type
    if detected is None:
        suffix = input_path.suffix.lower()
        if suffix == ".pdf":
            detected = "pdf"
        else:
            detected = "text"

    raw: Optional[str] = None
    if detected == "pdf":
        pages_text = _extract_pdf_pages(input_path)
        raw = "\n\n".join(pages_text)
        text = _preprocess_pdf_pages(pages_text) if apply_pre else raw
    else:
        text = input_path.read_text(encoding="utf-8", errors="ignore")
        if apply_pre:
            text = _preprocess_text_blob(text)

    if use_llm:
        text = llm_clean(text, model=llm_model)

    return text, raw


def main() -> None:
    here = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default=str(here / "rb-koto.pdf"))
    parser.add_argument("--type", choices=["pdf", "text"], default=None)
    parser.add_argument("--no-pre", action="store_true")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--llm-model", type=str, default="phi3:14b")
    parser.add_argument("--embed-model", type=str, default="nomic-embed-text")
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=100)
    parser.add_argument("--print-only", action="store_true")
    args = parser.parse_args()

    input_path = Path(args.input)
    text, raw = load_text(
        input_path=input_path,
        input_type=args.type,
        apply_pre=(not args.no_pre),
        use_llm=(not args.no_llm),
        llm_model=args.llm_model,
    )

    if raw is not None:
        print("\n=== RAW TEXT ===\n")
        print(raw)

    print('\n=== FINAL TEXT ===\n')
    print(text)

    if args.print_only:
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=int(args.chunk_size),
        chunk_overlap=int(args.chunk_overlap),
    )
    docs = splitter.create_documents([text])

    embeddings = OllamaEmbeddings(model=args.embed_model)
    vectorstore = FAISS.from_documents(docs, embeddings)

    faiss_dir = here / "faiss_store"
    vectorstore.save_local(str(faiss_dir))


if __name__ == "__main__":
    main()
