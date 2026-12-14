"""Dataset loading, cleaning, and document chunk preparation."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import pandas as pd

_EMPTY_MARKERS = {"", "nan", "none", "null", "na", "n/a", "-"}


@dataclass
class DatasetStats:
    """Summary of dataset loading and cleaning operations."""

    source_name: str
    raw_rows: int
    cleaned_rows: int
    missing_rows_removed: int
    duplicate_rows_removed: int
    columns: List[str]


@dataclass
class DocumentChunk:
    """A searchable text chunk derived from a dataset record."""

    record_id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    source_row: Dict[str, Any] = field(default_factory=dict)


def _clean_cell(value: Any) -> Any:
    """Normalize string whitespace and turn empty markers into None."""
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    text = str(value).strip()
    if text.lower() in _EMPTY_MARKERS:
        return None
    return text


def _read_json_records(raw_bytes: bytes) -> pd.DataFrame:
    """Load JSON content (list of dicts, dict wrapper, or JSON lines) into a DataFrame."""
    text = raw_bytes.decode("utf-8-sig").strip()
    if not text:
        return pd.DataFrame()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
        return pd.DataFrame(records)

    if isinstance(parsed, list):
        return pd.DataFrame(parsed)
    if isinstance(parsed, dict):
        for key in ("records", "data", "faqs", "items", "rows"):
            if key in parsed and isinstance(parsed[key], list):
                return pd.DataFrame(parsed[key])
        return pd.DataFrame([parsed])
    raise ValueError("Unsupported JSON structure. Expected a list of records or object wrapper.")


def load_and_clean_dataset(
    source: Union[str, Path, BinaryIO],
    source_name: Optional[str] = None,
) -> Tuple[pd.DataFrame, DatasetStats]:
    """Load a CSV or JSON dataset, clean missing/duplicate rows, and return stats."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        resolved_name = source_name or path.name
        raw_bytes = path.read_bytes()
    else:
        resolved_name = source_name or getattr(source, "name", "uploaded_dataset")
        raw_bytes = source.read()
        if hasattr(source, "seek"):
            source.seek(0)

    ext = Path(resolved_name).suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(io.BytesIO(raw_bytes), dtype=str, keep_default_na=False)
    elif ext == ".json":
        df = _read_json_records(raw_bytes)
    else:
        raise ValueError(f"Unsupported file format '{ext}'. Please provide a .csv or .json file.")

    raw_rows = len(df)
    if df.empty:
        raise ValueError("The provided dataset is empty.")

    # Normalize column names while preserving readability
    df.columns = [str(col).strip() for col in df.columns]

    # Clean every cell and convert blank/null markers to None
    for col in df.columns:
        df[col] = df[col].apply(_clean_cell)

    # Drop completely empty rows
    before_missing = len(df)
    df = df.dropna(how="all")

    # If standard QA columns exist, both question and answer must be present
    lower_cols = {c.lower(): c for c in df.columns}
    if "question" in lower_cols and "answer" in lower_cols:
        df = df.dropna(subset=[lower_cols["question"], lower_cols["answer"]])
    else:
        # Otherwise require at least half of non-id columns to be populated
        non_id_cols = [c for c in df.columns if c.lower() != "id"]
        if non_id_cols:
            df = df.dropna(subset=non_id_cols, how="all")

    missing_rows_removed = before_missing - len(df)

    # Remove duplicate rows (and duplicate questions if QA schema)
    before_dup = len(df)
    if "question" in lower_cols:
        q_col = lower_cols["question"]
        df = df.assign(_q_norm=df[q_col].str.lower().str.strip())
        df = df.drop_duplicates(subset=["_q_norm"], keep="first").drop(columns=["_q_norm"])
    else:
        non_id_cols = [c for c in df.columns if c.lower() != "id"] or list(df.columns)
        df = df.drop_duplicates(subset=non_id_cols, keep="first")

    duplicate_rows_removed = before_dup - len(df)
    df = df.reset_index(drop=True)

    if df.empty:
        raise ValueError("No valid records remained after cleaning missing and duplicate rows.")

    # Fill optional metadata cells with empty string for clean display
    df = df.fillna("")

    stats = DatasetStats(
        source_name=resolved_name,
        raw_rows=raw_rows,
        cleaned_rows=len(df),
        missing_rows_removed=missing_rows_removed,
        duplicate_rows_removed=duplicate_rows_removed,
        columns=list(df.columns),
    )
    return df, stats


def _split_long_text(text: str, max_chars: int, overlap: int) -> List[str]:
    """Split text exceeding max_chars into overlapping chunks at word boundaries."""
    if len(text) <= max_chars:
        return [text]

    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            split_at = text.rfind(" ", start, end)
            if split_at > start + max_chars // 2:
                end = split_at
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def prepare_documents(
    df: pd.DataFrame,
    max_chunk_chars: int = 1200,
    overlap_chars: int = 150,
) -> List[DocumentChunk]:
    """Convert cleaned DataFrame rows into searchable DocumentChunk objects."""
    lower_cols = {c.lower(): c for c in df.columns}
    has_qa = "question" in lower_cols and "answer" in lower_cols
    id_col = lower_cols.get("id")

    documents: List[DocumentChunk] = []
    for idx, row in df.iterrows():
        raw_record = {col: str(row[col]).strip() for col in df.columns if str(row[col]).strip()}
        record_id = str(row[id_col]).strip() if id_col and str(row[id_col]).strip() else f"REC-{idx + 1:03d}"

        if has_qa:
            q_text = str(row[lower_cols["question"]]).strip()
            a_text = str(row[lower_cols["answer"]]).strip()
            meta_parts = [f"Record ID: {record_id}"]
            for meta_key in ("category", "department", "last_updated"):
                if meta_key in lower_cols:
                    val = str(row[lower_cols[meta_key]]).strip()
                    if val:
                        meta_parts.append(f"{meta_key.replace('_', ' ').title()}: {val}")
            extra_fields = [
                f"{col}: {val}"
                for col, val in raw_record.items()
                if col.lower() not in {"id", "category", "department", "last_updated", "question", "answer"}
            ]
            header = " | ".join(meta_parts)
            body = f"[{header}]\nQuestion: {q_text}\nAnswer: {a_text}"
            if extra_fields:
                body += "\n" + "\n".join(extra_fields)
        else:
            lines = [f"[Record ID: {record_id}]"]
            for col, val in raw_record.items():
                if col.lower() != "id":
                    lines.append(f"{col}: {val}")
            body = "\n".join(lines)

        text_parts = _split_long_text(body, max_chars=max_chunk_chars, overlap=overlap_chars)
        for part_idx, part_text in enumerate(text_parts):
            chunk_id = record_id if len(text_parts) == 1 else f"{record_id}#part{part_idx + 1}"
            documents.append(
                DocumentChunk(
                    record_id=chunk_id,
                    text=part_text,
                    metadata={
                        "row_index": int(idx),
                        "base_record_id": record_id,
                        "category": raw_record.get(lower_cols.get("category", ""), ""),
                        "department": raw_record.get(lower_cols.get("department", ""), ""),
                    },
                    source_row=raw_record,
                )
            )

    return documents
