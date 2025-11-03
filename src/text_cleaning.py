import re
from typing import List, Optional, Tuple

from langchain_ollama import OllamaLLM


def normalize_bullets(text: str) -> str:
    text = text.replace("•", "-")
    text = text.replace("·", "-")
    text = text.replace("–", "-")
    text = re.sub(r"\s*-\s*", " - ", text)
    return text


def fix_hyphenation(text: str) -> str:
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2\n", text)
    return text


def strip_page_numbers_lines(text: str) -> str:
    lines = text.splitlines()
    cleaned = []
    for ln in lines:
        if re.fullmatch(r"\s*\d+\s*", ln):
            continue
        cleaned.append(ln)
    return "\n".join(cleaned)


def collapse_whitespace(text: str) -> str:
    text = re.sub(r"\r", "\n", text)
    text = re.sub(r"\t", " ", text)
    text = re.sub(r"\u00A0", " ", text)
    text = re.sub(r"[ \f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def to_paragraphs(text: str) -> str:
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    return text


def detect_repeating_edges(
    pages: List[str], k: int = 2
) -> Tuple[Optional[str], Optional[str]]:
    firsts = {}
    lasts = {}
    for p in pages:
        ls = [line_text for line_text in p.splitlines() if line_text.strip()]
        if not ls:
            continue
        f = ls[0].strip()
        last_line = ls[-1].strip()
        firsts[f] = firsts.get(f, 0) + 1
        lasts[last_line] = lasts.get(last_line, 0) + 1
    header = (
        max(firsts, key=firsts.get) if firsts and max(firsts.values()) >= k else None
    )
    footer = max(lasts, key=lasts.get) if lasts and max(lasts.values()) >= k else None
    return header, footer


def remove_header_footer(
    text: str, header: Optional[str], footer: Optional[str]
) -> str:
    lines = text.splitlines()
    if header:
        lines = [ln for ln in lines if ln.strip() != header]
    if footer:
        lines = [ln for ln in lines if ln.strip() != footer]
    return "\n".join(lines)


def sentence_filter(text: str, lang_hint: Optional[str] = None) -> str:
    parts = re.split(r"(?<=[\.!?])\s+|\n\n+", text)
    keep: List[str] = []
    for s in parts:
        ss = s.strip()
        if not ss:
            continue
        if len(ss) < 5:
            continue
        letters = sum(ch.isalpha() for ch in ss)
        non_alnum = sum(not ch.isalnum() and not ch.isspace() for ch in ss)
        if letters and non_alnum / max(len(ss), 1) > 0.4:
            continue
        if len(ss) >= 6 and ss.isupper():
            continue
        if re.search(r"https?://|www\.\S+", ss):
            continue
        keep.append(ss)
    return "\n\n".join(keep)


def llm_clean(text: str, model: str = "phi3:14b") -> str:
    prompt = (
        "You are a text-cleaning assistant. Clean the following PDF rulebook text with STRICT preservation of wording and meaning.\n\n"
        "IMPORTANT (Hard constraints):\n"
        "- Do NOT rewrite, paraphrase, summarize, expand, shorten, translate, or RESUME any content. (DO NOT resume = do not condense or summarize.)\n"
        "- Preserve original wording, sentence order, punctuation, and capitalization except where an allowed operation explicitly permits change.\n"
        "- If you are uncertain whether something is content (header/footer/ornamentation), KEEP it unchanged.\n"
        "- Never invent, infer, remove, or change game rules, examples, numbers, dice notation, or any game-relevant content.\n\n"
        "ONLY perform the following allowed operations (no others):\n"
        "1) Remove repeating headers/footers — only when a line is an exact full-line repeat across multiple pages.\n"
        "   Example (REMOVE):\n"
        "     Page 1 line: 'MY GAME — RULES'\\n...\\nPage 2 line: 'MY GAME — RULES'  -> remove these repeated full lines.\n"
        "   If the line differs by page number, date, or any character, KEEP it.\n\n"
        "2) Fix hyphenation at line breaks (join split words caused by line-wrapping).\n"
        "   Example: 'compo-\\nsite' -> 'composite'\n"
        "   Only remove a hyphen when it clearly splits a single lexical word across a line break.\n\n"
        "3) Normalize bullets and simple list markers: replace bullets used as list markers ('•', '·', '–', '—') with '-' as the marker and ensure a single space after '-'.\n"
        "   Example: '• Attack: roll 1d6' -> '- Attack: roll 1d6'\n"
        "   Do NOT change punctuation or wording following the bullet other than normalizing the bullet marker and spacing.\n\n"
        "4) Normalize whitespace:\n"
        "   - Convert tabs to single spaces.\n"
        "   - Collapse multiple consecutive spaces into one (except where multiple spaces are clearly meaningful, e.g., aligned tables — if unsure, KEEP).\n"
        "   - Convert CR/LF mixtures to a single newline representation.\n"
        "   - Collapse runs of more than two consecutive newlines to exactly two newlines (preserve paragraph separation).\n"
        "   Example: 'This   is\\ttext' -> 'This is text'\n\n"
        "5) Join broken lines inside paragraphs: single newlines within a paragraph should become a single space; retain blank lines between paragraphs.\n"
        "   Example: 'This is a sentence\\nthat was wrapped.' -> 'This is a sentence that was wrapped.'\n"
        "   Do NOT join paragraphs separated by an empty line.\n\n"
        "6) Remove lines that are only page numbers (digits only) or digits with simple page markers like 'Page 12' when they appear on their own line.\n"
        "   Example: '12' on its own line -> remove. '\\nPage 12\\n' on its own line -> remove. If the page number is embedded in content, KEEP it.\n\n"
        "7) Remove standalone URLs that appear on their own line (keep URLs embedded inline within content if they are part of a rule or citation).\n"
        "   Example: 'http://example.com' on its own line -> remove. 'See http://example.com for details' -> KEEP.\n\n"
        "### Explicit NOs (examples of forbidden edits):\n"
        "- DO NOT rewrite 'roll 1d6' to 'roll one six-sided die'.\n"
        "- DO NOT replace 'must' with 'should', or change specific numbers, durations, or dice notation.\n"
        "- DO NOT merge separate list items into a single sentence or split single sentences into multiple.\n"
        "- DO NOT remove or rewrite examples, clarifications, or table content unless they are exact repeated headers/footers.\n\n"
        "Output rules:\n"
        "- Return ONLY the cleaned text. No preface, no commentary, no explanations, no code fences, no additional formatting, no summaries, no 'cleaned' labels.\n"
        "- Preserve the original encoding of characters unless an allowed operation requires change (e.g., normalize bullet characters to '-').\n\n"
        "Begin cleaning now. Input text follows:\n\n" + text
    )
    llm = OllamaLLM(model=model)
    return llm.invoke(prompt)
