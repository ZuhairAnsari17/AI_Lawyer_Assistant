"""
chunking_component.py - Domain-aware legal document chunking

Strategies per domain (read from config/config.yaml -> chunking -> domain -> strategy):
  constitution        -> article_based        : 1 article = 1 chunk
  bns_criminal_law    -> section_based        : 1 section = 1 chunk
  bnss_procedure      -> section_based        : 1 section = 1 chunk
  sakshya_evidence    -> section_based        : 1 section = 1 chunk
  case_law_sc_recent  -> case_structure_based : 1 judgment + paragraph split
  procedure_guides_db -> rule_based           : 1 rule/order = 1 chunk
  legal_templates_db  -> non_chunked          : preserve full document (via stage02)

Key findings from PDF analysis:
  - Constitution PDFs: article numbers preceded by NEWLINE  e.g. "\\n21. Protection"
  - BNS/BNSS PDFs:    section numbers preceded by SPACE    e.g. " 103.Punishment"
  Both patterns are handled by splitting on whitespace (\\s) before digits.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document
from AI_Lawyer.entity.config_entity import ChunkingConfig, DomainChunkingConfig, DataConfig
from AI_Lawyer.utils.logging_setup import logger

# Suppress transformers noise during langchain loader import
_orig_modules = sys.modules.copy()
if "transformers" in sys.modules:
    del sys.modules["transformers"]
try:
    from langchain_community.document_loaders import (
        PDFPlumberLoader, Docx2txtLoader, TextLoader,
    )
    from langchain_text_splitters import RecursiveCharacterTextSplitter
finally:
    sys.modules.update(_orig_modules)

# ---------------------------------------------------------------------------
MIN_CHUNK_CHARS = 150
MAX_CHUNK_CHARS = 3000
# Minimum number of splits before we trust the regex result.
# Set low (2) so even small documents don't fall back unnecessarily.
# The real PDFs will always produce far more splits than this.
MIN_SPLITS = 2
# ---------------------------------------------------------------------------


# ===========================================================================
# Helpers
# ===========================================================================

def _merge_short(chunks: List[str], min_chars: int = MIN_CHUNK_CHARS) -> List[str]:
    """Merge any chunk shorter than min_chars into the following chunk."""
    out: List[str] = []
    buf = ""
    for chunk in chunks:
        if len(chunk.strip()) < min_chars:
            buf += "\n" + chunk
        else:
            if buf:
                out.append((buf + "\n" + chunk).strip())
                buf = ""
            else:
                out.append(chunk.strip())
    if buf:
        if out:
            out[-1] = (out[-1] + "\n" + buf).strip()
        else:
            out.append(buf.strip())
    return [c for c in out if c]


def _split_big(chunks: List[str], max_chars: int, overlap: int) -> List[str]:
    """Further split any chunk exceeding max_chars."""
    sp = RecursiveCharacterTextSplitter(
        chunk_size=max_chars, chunk_overlap=overlap, add_start_index=False
    )
    out: List[str] = []
    for c in chunks:
        out.extend(sp.split_text(c) if len(c) > max_chars else [c])
    return out


def _article_num(text: str) -> Optional[str]:
    """Extract leading article/section number, e.g. '21A.' -> '21A'."""
    m = re.match(r"^\s*(\d{1,3}[A-Z]?)\.", text.strip())
    return m.group(1) if m else None


def _to_docs(
    raw_chunks: List[str],
    domain: str,
    strategy: str,
    source_file: str,
) -> List[Document]:
    """Wrap text chunks in Document objects with full metadata."""
    out: List[Document] = []
    for i, text in enumerate(raw_chunks):
        meta = {
            "domain": domain,
            "source_file": source_file,
            "chunking_strategy": strategy,
            "chunk_index": i,
        }
        num = _article_num(text)
        if num:
            meta["article_number"] = num
            meta["section_number"] = num
        out.append(Document(page_content=text, metadata=meta))
    return out


def _full_text(docs: List[Document]) -> str:
    return "\n".join(d.page_content for d in docs)


def _source_file(docs: List[Document]) -> str:
    return docs[0].metadata.get("source_file", "") if docs else ""


def _generic_docs(
    docs: List[Document],
    chunk_size: int,
    chunk_overlap: int,
    domain: str,
    strategy: str,
) -> List[Document]:
    """
    RecursiveCharacterTextSplitter fallback that still injects metadata.
    Used when regex yields too few splits (e.g. unusual PDF formatting).
    """
    sp = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=False
    )
    raw = sp.split_text(_full_text(docs))
    sf = _source_file(docs)
    logger.info("generic fallback: %d chunks for domain '%s'", len(raw), domain)
    return _to_docs(raw, domain, strategy + "_fallback", sf)


# ===========================================================================
# Strategy implementations
# ===========================================================================

def _article_based_split(
    docs: List[Document],
    domain: str,
    chunk_size: int = 700,
    chunk_overlap: int = 80,
) -> List[Document]:
    """
    Constitution of India: 1 article = 1 chunk.

    Constitution PDFs use NEWLINE before each article number:
        "\\n21. Protection of life and personal liberty."
        "\\n21A. Right to education."

    The regex splits on that newline while keeping the article number
    at the start of the new chunk (lookahead).
    """
    text = _full_text(docs)
    sf = _source_file(docs)

    # Split on newline immediately before "21." / "21A." style headers
    parts = re.split(r"\n(?=\d{1,3}[A-Z]?\.\s)", text)
    parts = _merge_short(parts)
    parts = _split_big(parts, MAX_CHUNK_CHARS, chunk_overlap)

    if len(parts) < MIN_SPLITS:
        logger.warning("article_based: only %d parts, using generic fallback", len(parts))
        return _generic_docs(docs, chunk_size, chunk_overlap, domain, "article_based")

    logger.info("article_based: %d chunks from %d pages for '%s'", len(parts), len(docs), domain)
    return _to_docs(parts, domain, "article_based", sf)


def _section_based_split(
    docs: List[Document],
    domain: str,
    chunk_size: int = 600,
    chunk_overlap: int = 50,
) -> List[Document]:
    """
    BNS / BNSS / Sakshya: 1 section = 1 chunk.

    These PDFs use SPACE before section numbers (column-layout PDF quirk):
      "Punishment 103.(1) Whoever commits murder..."
      "Culpable 101.If a person commits..."

    Strategy: insert a newline before every section number, split on those
    newlines, then discard short label fragments (column header words like
    "Causing death") that appear before the actual section text.
    """
    text = _full_text(docs)
    sf   = _source_file(docs)

    # Insert newline before every bare section number (handles space AND newline prefix)
    normalised = re.sub(r"(?<=\S)\s+(\d{1,3}[A-Z]?\.)", r"\n\1", text)
    # Also handle "Section 103." prefix style
    normalised = re.sub(r"(?<=\S)\s+(Section\s+\d{1,3}[A-Z]?\.)", r"\n\1", normalised)

    # Split — \s* handles both "103. " and "103.(1)"
    raw_parts = re.split(r"\n(?=(?:Section\s+)?\d{1,3}[A-Z]?\.\s*)", normalised)

    # Keep only parts that START with a section number or are the header block
    cleaned: List[str] = []
    for p in raw_parts:
        p = p.strip()
        if not p:
            continue
        if re.match(r"^\d{1,3}[A-Z]?\.", p):
            cleaned.append(p)           # proper section chunk
        elif not cleaned:
            cleaned.append(p)           # header block (chapter title etc.)
        elif len(p) < MIN_CHUNK_CHARS:
            pass                        # discard short label fragments
        else:
            cleaned.append(p)

    parts = _split_big(cleaned, MAX_CHUNK_CHARS, chunk_overlap)

    if len(parts) < MIN_SPLITS:
        logger.warning("section_based: only %d parts, using generic fallback", len(parts))
        return _generic_docs(docs, chunk_size, chunk_overlap, domain, "section_based")

    logger.info("section_based: %d chunks from %d pages for '%s'", len(parts), len(docs), domain)
    return _to_docs(parts, domain, "section_based", sf)
def _case_based_split(
    docs: List[Document],
    domain: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 120,
) -> List[Document]:
    """
    Supreme Court case law: 1 judgment = base chunk, large judgments
    further split at paragraph level.

    Primary pattern:  ALL-CAPS name + "v." + ALL-CAPS respondent
      e.g. "KESAVANANDA BHARATI v. STATE OF KERALA"
    Fallback:  numbered heading "1. Facts" style.
    """
    text = _full_text(docs)
    sf = _source_file(docs)

    # Primary: case name pattern
    parts = re.split(r"\n(?=[A-Z][A-Z\s\(\)\.]{4,}\s+v\.\s+[A-Z])", text)

    if len(parts) < MIN_SPLITS:
        # Fallback: numbered section headings
        parts = re.split(r"\n(?=\d+\.\s+[A-Z])", text)

    # Further split oversized judgment chunks at paragraph boundaries
    para_sp = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " "],
        add_start_index=False,
    )
    refined: List[str] = []
    for p in parts:
        refined.extend(para_sp.split_text(p) if len(p) > MAX_CHUNK_CHARS else [p])

    refined = _merge_short(refined)

    if len(refined) < MIN_SPLITS:
        logger.warning("case_based: too few chunks, using generic fallback")
        return _generic_docs(docs, chunk_size, chunk_overlap, domain, "case_structure_based")

    logger.info("case_based: %d chunks from %d pages for '%s'", len(refined), len(docs), domain)
    return _to_docs(refined, domain, "case_structure_based", sf)


def _rule_based_split(
    docs: List[Document],
    domain: str,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> List[Document]:
    """
    Procedure guides: 1 rule/chapter/order = 1 chunk.
    Handles 'Rule 1.', 'Order I.', 'Chapter I' headers.
    Falls back to bare-number style if headers not found.
    """
    text = _full_text(docs)
    sf = _source_file(docs)

    parts = re.split(
        r"\n(?=(?:Rule|Order|Chapter|RULE|ORDER|CHAPTER)\s+[\dIVXivx]+[\.\s])",
        text,
    )

    if len(parts) < MIN_SPLITS:
        # Fallback: bare section-number style
        parts = re.split(r"\n(?=\d{1,3}\.\s+[A-Z])", text)

    parts = _merge_short(parts)
    parts = _split_big(parts, MAX_CHUNK_CHARS, chunk_overlap)

    if len(parts) < MIN_SPLITS:
        logger.warning("rule_based: too few chunks, using generic fallback")
        return _generic_docs(docs, chunk_size, chunk_overlap, domain, "rule_based")

    logger.info("rule_based: %d chunks from %d pages for '%s'", len(parts), len(docs), domain)
    return _to_docs(parts, domain, "rule_based", sf)


# ===========================================================================
# Data_Loader  (public interface unchanged)
# ===========================================================================

class Data_Loader:

    def __init__(
        self,
        config: DataConfig,
        domain: str = None,
        domain_config: DomainChunkingConfig = None,
    ):
        self.config = config
        self.domain = domain
        self.domain_config = domain_config
        self.pdf_dir = Path(self.config.pdf_directory)

    def load_single_file(self, file_path: str) -> List[Document]:
        documents: List[Document] = []
        try:
            fp = Path(file_path)
            if not fp.exists():
                logger.error("File/directory not found: %s", file_path)
                return documents

            if fp.is_dir():
                logger.info("Loading directory: %s", file_path)
                for sub in fp.rglob("*"):
                    if not sub.is_file():
                        continue
                    suffix = sub.suffix.lower()
                    try:
                        if suffix == ".pdf":
                            loader = PDFPlumberLoader(str(sub))
                        elif suffix == ".docx":
                            loader = Docx2txtLoader(str(sub))
                        elif suffix in (".txt", ".doc"):
                            loader = TextLoader(str(sub), encoding="utf-8")
                        else:
                            continue
                        loaded = loader.load()
                        for doc in loaded:
                            doc.metadata["domain"] = self.domain
                            doc.metadata["source_file"] = sub.name
                            doc.metadata["source_type"] = suffix.lstrip(".")
                        documents.extend(loaded)
                        logger.info("Loaded %s", sub.name)
                    except Exception as exc:
                        logger.error("Error loading %s: %s", sub, exc)
                return documents

            loader = PDFPlumberLoader(str(fp))
            loaded = loader.load()
            for doc in loaded:
                doc.metadata["domain"] = self.domain
                doc.metadata["source_file"] = fp.name
            documents.extend(loaded)
            logger.info("Loaded %s | pages=%d", fp.name, len(loaded))

        except Exception as exc:
            logger.error("Error loading %s: %s", file_path, exc)
        return documents

    def load_pdfs(self) -> List[Document]:
        documents: List[Document] = []
        for pdf_file in self.pdf_dir.glob("*.pdf"):
            try:
                loader = PDFPlumberLoader(str(pdf_file))
                loaded = loader.load()
                for doc in loaded:
                    doc.metadata["domain"] = self.domain
                    doc.metadata["source_file"] = pdf_file.name
                documents.extend(loaded)
                logger.info("Loaded %s", pdf_file.name)
            except Exception as exc:
                logger.error("Error loading %s: %s", pdf_file, exc)
        return documents

    def main(self) -> List[Document]:
        if self.domain_config and self.domain_config.data_source:
            logger.info("Domain '%s' -> %s", self.domain, self.domain_config.data_source)
            return self.load_single_file(self.domain_config.data_source)
        return self.load_pdfs()


# ===========================================================================
# Chunking_text  (public interface unchanged)
# ===========================================================================

class Chunking_text:

    def __init__(
        self,
        config: ChunkingConfig,
        domain_config: DomainChunkingConfig = None,
    ):
        self.config = config
        self.domain_config = domain_config

    def create_chunks(self, documents: List[Document]) -> List[Document]:
        try:
            # Templates bypass chunking entirely (handled in stage02 before this)
            if self.domain_config and self.domain_config.preserve_full_document:
                logger.info("preserve_full_document=True for domain='%s', skipping", self.domain_config.domain)
                return documents

            if not self.domain_config:
                return _generic_docs(documents, self.config.chunk_size, self.config.chunk_overlap, "unknown", "generic")

            strategy = self.domain_config.strategy
            domain   = self.domain_config.domain
            size     = self.domain_config.chunk_size
            overlap  = self.domain_config.chunk_overlap

            logger.info("Chunking domain='%s' strategy='%s'", domain, strategy)

            if strategy == "article_based":
                chunks = _article_based_split(documents, domain, size, overlap)

            elif strategy == "section_based":
                chunks = _section_based_split(documents, domain, size, overlap)

            elif strategy == "case_structure_based":
                chunks = _case_based_split(documents, domain, size, overlap)

            elif strategy == "rule_based":
                chunks = _rule_based_split(documents, domain, size, overlap)

            else:
                # "default" or any unknown strategy name
                logger.info("Unknown strategy='%s', using generic splitter", strategy)
                chunks = _generic_docs(documents, size, overlap, domain, strategy)

            logger.info("Total chunks: %d for domain '%s'", len(chunks), domain)
            return chunks

        except Exception as exc:
            logger.error("Chunking error: %s", exc)
            raise

    def main(self, documents: List[Document]) -> List[Document]:
        return self.create_chunks(documents)
