#!/usr/bin/env python3
"""
PDF to cleaned text chunks.

Usage:
    python splitter.py input.pdf [output_folder] [--chunk-size 2000]
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

import pdfplumber

try:
    import fitz  # PyMuPDF
except Exception:
    fitz = None


@dataclass
class CleanStats:
    removed_repeated_margin: int = 0
    removed_noise: int = 0
    references_cut: bool = False


SENTENCE_END_RE = re.compile(r"[.!?:;)\]\"']$")
PAGE_MARKER_RE = re.compile(r"^\s*\[?\s*page\s+\d+\s*\]?\s*$", re.IGNORECASE)
CAPTION_RE = re.compile(r"^\s*(figure|fig\.?|table)\s+\d+([\.:]|\s|$)", re.IGNORECASE)
REFERENCE_HEADING_RE = re.compile(r"^\s*references\s*$", re.IGNORECASE)
SECTION_HEADING_RE = re.compile(r"^\s*\d+(\.\d+)?\s*[.)]?\s+[A-Z]", re.IGNORECASE)
INTRO_HEADING_RE = re.compile(r"^\s*1\s*[.)]?\s*introduction\b", re.IGNORECASE)
SUBJECT_HEADINGS_RE = re.compile(r"^\s*subject headings?:", re.IGNORECASE)
CAPTION_BLOCK_BREAK_RE = re.compile(r"^\s*(we|in|the|this|our|to|at|a)\b", re.IGNORECASE)
CAPTION_CONTINUATION_RE = re.compile(
    r"\b(contour|beam|aperture|spectrum|inset|top left|top right|bottom|multiwavelength)\b",
    re.IGNORECASE,
)


def split_text_into_chunks(text: str, chunk_size: int) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]


def normalize_line_for_matching(line: str) -> str:
    normalized = line.lower().strip()
    normalized = re.sub(r"\s+", " ", normalized)
    normalized = re.sub(r"\d+", "#", normalized)
    normalized = re.sub(r"[^a-z# ]+", "", normalized)
    return normalized.strip()


def looks_like_noise_line(line: str, keep_captions: bool) -> bool:
    line = re.sub(r"\s+", " ", line).strip()
    if not line:
        return True

    if len(line) < 3:
        return True

    alpha_chars = sum(ch.isalpha() for ch in line)
    if alpha_chars == 0:
        return True

    if len(line) >= 18 and (alpha_chars / len(line)) < 0.35:
        return True

    tokens = line.split()
    if len(tokens) <= 2 and alpha_chars <= 8:
        return True

    if len(tokens) == 1 and tokens[0].isupper() and len(tokens[0]) <= 10:
        return True

    long_token_count = len(tokens)
    short_token_count = sum(1 for token in tokens if len(token) <= 2)
    if long_token_count >= 8 and (short_token_count / long_token_count) > 0.55:
        return True

    lowercase_word_count = sum(
        1
        for token in re.findall(r"[A-Za-z]+", line)
        if any(ch.islower() for ch in token)
    )
    if long_token_count >= 8 and lowercase_word_count <= 2:
        return True

    if PAGE_MARKER_RE.match(line):
        return True

    if re.match(r"^\s*(draft version|preprint|arxiv|copyright)\b", line, re.IGNORECASE):
        return True

    if SUBJECT_HEADINGS_RE.match(line):
        return True

    if "(cid:" in line:
        return True

    if re.search(r"\b(inset shows|contours show|filled ellipses|partial large circle)\b", line, re.IGNORECASE):
        return True

    if not keep_captions and CAPTION_RE.match(line):
        return True

    if re.match(
        r"^\s*\d+\s*[A-Za-z].*(institute|department|university|observatory)\b",
        line,
        re.IGNORECASE,
    ):
        return True

    if re.search(r"\b(usa|japan|chile)\b", line, re.IGNORECASE) and re.search(r"\d{3,}", line):
        return True

    return False


def detect_repeated_margin_lines(pages: list[list[str]], sample_size: int = 4) -> set[str]:
    counts: Counter[str] = Counter()

    for lines in pages:
        candidates = lines[:sample_size] + lines[-sample_size:]
        normalized_unique = {
            normalized
            for normalized in (normalize_line_for_matching(line) for line in candidates)
            if normalized
        }
        counts.update(normalized_unique)

    return {
        line
        for line, count in counts.items()
        if count >= 2 and len(line) >= 6
    }


def is_likely_two_column_from_centers(centers: list[float], page_width: float) -> bool:
    if len(centers) < 120:
        return False

    midpoint = page_width / 2.0
    gap = page_width * 0.14
    half_gap = gap / 2.0

    left = sum(1 for c in centers if c < (midpoint - half_gap))
    right = sum(1 for c in centers if c > (midpoint + half_gap))
    center = sum(1 for c in centers if abs(c - midpoint) <= half_gap)

    center_ratio = center / len(centers)
    return left > 80 and right > 80 and center_ratio < 0.20


def is_likely_two_column(page: object, top: float, bottom: float) -> bool:
    body = page.crop((0, top, page.width, bottom))
    words = body.extract_words(
        x_tolerance=2,
        y_tolerance=3,
        keep_blank_chars=False,
        use_text_flow=False,
    )

    if not words or len(words) < 120:
        return False

    centers = [((word["x0"] + word["x1"]) / 2.0) for word in words]
    return is_likely_two_column_from_centers(centers, page.width)


def extract_lines_from_bbox(page: object, bbox: tuple[float, float, float, float]) -> list[str]:
    text = page.crop(bbox).extract_text(x_tolerance=2, y_tolerance=3) or ""
    return [re.sub(r"\s+", " ", line).strip() for line in text.splitlines() if line.strip()]


def trim_leading_caption_block(lines: list[str]) -> list[str]:
    if not lines:
        return lines

    first_line = lines[0]
    starts_as_caption = bool(CAPTION_RE.match(first_line) or CAPTION_CONTINUATION_RE.search(first_line))
    if not starts_as_caption:
        return lines

    for idx, line in enumerate(lines):
        if SECTION_HEADING_RE.match(line) or CAPTION_BLOCK_BREAK_RE.match(line):
            return lines[idx:]

    return []


def extract_page_lines(
    page: object,
    top_margin_ratio: float,
    bottom_margin_ratio: float,
    columns: str,
    keep_captions: bool,
) -> list[str]:
    page_height = page.height
    page_width = page.width

    safe_top = min(max(top_margin_ratio, 0.0), 0.45)
    safe_bottom = min(max(bottom_margin_ratio, 0.0), 0.45)

    top = max(0.0, page_height * safe_top)
    bottom = min(page_height, page_height * (1.0 - safe_bottom))

    if bottom <= top:
        top, bottom = 0.0, page_height

    column_mode = columns
    if columns == "auto":
        column_mode = "2" if is_likely_two_column(page, top, bottom) else "1"

    if column_mode == "2":
        mid = page_width / 2.0
        gutter = page_width * 0.02
        left_bbox = (0.0, top, max(1.0, mid - gutter), bottom)
        right_bbox = (min(page_width - 1.0, mid + gutter), top, page_width, bottom)
        left_lines = extract_lines_from_bbox(page, left_bbox)
        right_lines = extract_lines_from_bbox(page, right_bbox)
        if not keep_captions:
            left_lines = trim_leading_caption_block(left_lines)
            right_lines = trim_leading_caption_block(right_lines)
        return left_lines + right_lines

    body_bbox = (0.0, top, page_width, bottom)
    lines = extract_lines_from_bbox(page, body_bbox)
    if not keep_captions:
        lines = trim_leading_caption_block(lines)
    return lines


def extract_pages_with_pdfplumber(
    pdf_path: str,
    top_margin_ratio: float,
    bottom_margin_ratio: float,
    columns: str,
    keep_captions: bool,
) -> list[tuple[int, list[str]]]:
    extracted_pages: list[tuple[int, list[str]]] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            lines = extract_page_lines(
                page=page,
                top_margin_ratio=top_margin_ratio,
                bottom_margin_ratio=bottom_margin_ratio,
                columns=columns,
                keep_captions=keep_captions,
            )
            if lines:
                extracted_pages.append((page_num, lines))
    return extracted_pages


def extract_lines_from_blocks(blocks: list[tuple[float, float, float, float, str]]) -> list[str]:
    lines: list[str] = []
    for _, _, _, _, text in blocks:
        for raw_line in text.splitlines():
            line = re.sub(r"\s+", " ", raw_line).strip()
            if line:
                lines.append(line)
    return lines


def extract_page_lines_pymupdf(
    page: object,
    top_margin_ratio: float,
    bottom_margin_ratio: float,
    columns: str,
    keep_captions: bool,
) -> list[str]:
    page_height = float(page.rect.height)
    page_width = float(page.rect.width)

    safe_top = min(max(top_margin_ratio, 0.0), 0.45)
    safe_bottom = min(max(bottom_margin_ratio, 0.0), 0.45)

    top = max(0.0, page_height * safe_top)
    bottom = min(page_height, page_height * (1.0 - safe_bottom))
    if bottom <= top:
        top, bottom = 0.0, page_height

    raw_blocks: list[tuple[float, float, float, float, str]] = []
    for block in page.get_text("blocks", sort=True):
        x0, y0, x1, y1, text = block[:5]
        if y1 < top or y0 > bottom:
            continue
        stripped = text.strip()
        if not stripped:
            continue
        raw_blocks.append((float(x0), float(y0), float(x1), float(y1), stripped))

    if not raw_blocks:
        return []

    column_mode = columns
    if columns == "auto":
        centers = [((x0 + x1) / 2.0) for x0, _, x1, _, _ in raw_blocks]
        column_mode = "2" if is_likely_two_column_from_centers(centers, page_width) else "1"

    if column_mode == "2":
        midpoint = page_width / 2.0
        left_blocks = sorted(
            [block for block in raw_blocks if block[0] < midpoint],
            key=lambda item: (item[1], item[0]),
        )
        right_blocks = sorted(
            [block for block in raw_blocks if block[0] >= midpoint],
            key=lambda item: (item[1], item[0]),
        )

        left_lines = extract_lines_from_blocks(left_blocks)
        right_lines = extract_lines_from_blocks(right_blocks)
        if not keep_captions:
            left_lines = trim_leading_caption_block(left_lines)
            right_lines = trim_leading_caption_block(right_lines)
        return left_lines + right_lines

    blocks_sorted = sorted(raw_blocks, key=lambda item: (item[1], item[0]))
    lines = extract_lines_from_blocks(blocks_sorted)
    if not keep_captions:
        lines = trim_leading_caption_block(lines)
    return lines


def extract_pages_with_pymupdf(
    pdf_path: str,
    top_margin_ratio: float,
    bottom_margin_ratio: float,
    columns: str,
    keep_captions: bool,
) -> list[tuple[int, list[str]]]:
    if fitz is None:
        raise RuntimeError("PyMuPDF is not installed.")

    extracted_pages: list[tuple[int, list[str]]] = []
    document = fitz.open(pdf_path)
    try:
        for page_num, page in enumerate(document, start=1):
            lines = extract_page_lines_pymupdf(
                page=page,
                top_margin_ratio=top_margin_ratio,
                bottom_margin_ratio=bottom_margin_ratio,
                columns=columns,
                keep_captions=keep_captions,
            )
            if lines:
                extracted_pages.append((page_num, lines))
    finally:
        document.close()

    return extracted_pages


def clean_lines(
    page_lines: list[tuple[int, list[str]]],
    repeated_margin_lines: set[str],
    keep_captions: bool,
    keep_references: bool,
    keep_page_markers: bool,
    keep_front_matter: bool,
) -> tuple[list[str], CleanStats]:
    stats = CleanStats()
    cleaned: list[str] = []
    body_started = keep_front_matter
    in_caption_block = False

    for page_num, lines in page_lines:
        cleaned_page_lines: list[str] = []

        for line in lines:
            if in_caption_block and not keep_captions:
                if SECTION_HEADING_RE.match(line) or CAPTION_BLOCK_BREAK_RE.match(line):
                    in_caption_block = False
                else:
                    stats.removed_noise += 1
                    continue

            normalized = normalize_line_for_matching(line)

            if normalized in repeated_margin_lines:
                stats.removed_repeated_margin += 1
                continue

            if not keep_front_matter and not body_started:
                upper_line = line.upper()
                if "ABSTRACT" in upper_line:
                    body_started = True
                    split_index = upper_line.index("ABSTRACT") + len("ABSTRACT")
                    line = line[split_index:].strip(" :-")
                    if not line:
                        continue
                elif INTRO_HEADING_RE.match(line):
                    body_started = True
                else:
                    stats.removed_noise += 1
                    continue

            if not keep_references and REFERENCE_HEADING_RE.match(line):
                stats.references_cut = True
                return cleaned, stats

            if not keep_captions and CAPTION_RE.match(line):
                in_caption_block = True
                stats.removed_noise += 1
                continue

            if looks_like_noise_line(line, keep_captions):
                stats.removed_noise += 1
                continue

            cleaned_page_lines.append(line)

        if cleaned_page_lines:
            if keep_page_markers:
                cleaned.append(f"[Page {page_num}]")
            cleaned.extend(cleaned_page_lines)

    return cleaned, stats


def reflow_lines(lines: Iterable[str]) -> str:
    output: list[str] = []

    for line in lines:
        if not output:
            output.append(line)
            continue

        prev = output[-1]

        if prev.endswith("-") and line and line[0].islower():
            output[-1] = prev[:-1] + line
            continue

        if not SENTENCE_END_RE.search(prev) and line and line[0].islower():
            output[-1] = prev + " " + line
            continue

        output.append(line)

    return "\n".join(output)


def extract_text(
    pdf_path: str,
    out_dir: str,
    chunk_size: int = 2000,
    top_margin_ratio: float = 0.08,
    bottom_margin_ratio: float = 0.08,
    columns: str = "auto",
    keep_captions: bool = False,
    keep_references: bool = False,
    keep_page_markers: bool = False,
    keep_front_matter: bool = False,
    backend: str = "auto",
) -> None:
    if not os.path.isfile(pdf_path):
        sys.exit(f"[ERROR] File not found: {pdf_path}")

    os.makedirs(out_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(pdf_path))[0]

    print(f"\nProcessing: {pdf_path}")
    print(f"Output folder: {out_dir}\n")

    if backend == "pymupdf" and fitz is None:
        sys.exit("[ERROR] --backend pymupdf requested, but PyMuPDF is not installed.")

    use_pymupdf = backend == "pymupdf" or (backend == "auto" and fitz is not None)
    if use_pymupdf:
        extracted_pages = extract_pages_with_pymupdf(
            pdf_path=pdf_path,
            top_margin_ratio=top_margin_ratio,
            bottom_margin_ratio=bottom_margin_ratio,
            columns=columns,
            keep_captions=keep_captions,
        )
        backend_used = "pymupdf"
    else:
        extracted_pages = extract_pages_with_pdfplumber(
            pdf_path=pdf_path,
            top_margin_ratio=top_margin_ratio,
            bottom_margin_ratio=bottom_margin_ratio,
            columns=columns,
            keep_captions=keep_captions,
        )
        backend_used = "pdfplumber"

    print(f"Extraction backend: {backend_used}")

    repeated_margin_lines = detect_repeated_margin_lines([lines for _, lines in extracted_pages])
    cleaned_lines, stats = clean_lines(
        page_lines=extracted_pages,
        repeated_margin_lines=repeated_margin_lines,
        keep_captions=keep_captions,
        keep_references=keep_references,
        keep_page_markers=keep_page_markers,
        keep_front_matter=keep_front_matter,
    )

    full_text = reflow_lines(cleaned_lines)
    chunks = split_text_into_chunks(full_text, chunk_size)

    if not chunks:
        print("No text found after cleanup (PDF may be scanned/image-based).")
        return

    pad = len(str(len(chunks)))
    for idx, chunk in enumerate(chunks, start=1):
        filename = f"{base_name}_part{str(idx).zfill(pad)}_of{len(chunks)}.txt"
        filepath = os.path.join(out_dir, filename)
        with open(filepath, "w", encoding="utf-8") as handle:
            handle.write(chunk)
        print(f"Part {idx}/{len(chunks)} ({len(chunk.split())} words) -> {filepath}")

    print(f"\nDone: {len(chunks)} chunk(s), {len(full_text.split())} total words.")
    print(f"Removed repeated header/footer lines: {stats.removed_repeated_margin}")
    print(f"Removed noise lines: {stats.removed_noise}")
    if stats.references_cut:
        print("References section was excluded by default.")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and clean text from a PDF, then split into chunks.")
    parser.add_argument("pdf", help="Path to input PDF file")
    parser.add_argument("output", nargs="?", default=None, help="Output folder (default: <pdf_name>_chunks/)")
    parser.add_argument("--chunk-size", type=int, default=2000, help="Words per chunk (default: 2000)")
    parser.add_argument(
        "--top-margin",
        type=float,
        default=0.08,
        help="Fraction of page height trimmed from top before extraction (default: 0.08)",
    )
    parser.add_argument(
        "--bottom-margin",
        type=float,
        default=0.08,
        help="Fraction of page height trimmed from bottom before extraction (default: 0.08)",
    )
    parser.add_argument(
        "--columns",
        choices=["auto", "1", "2"],
        default="auto",
        help="Column handling mode (default: auto)",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "pdfplumber", "pymupdf"],
        default="auto",
        help="Extraction engine (default: auto, prefers pymupdf when available)",
    )
    parser.add_argument(
        "--keep-captions",
        action="store_true",
        help="Keep figure/table caption lines",
    )
    parser.add_argument(
        "--keep-references",
        action="store_true",
        help="Keep text after a REFERENCES heading",
    )
    parser.add_argument(
        "--keep-page-markers",
        action="store_true",
        help="Insert [Page N] markers into extracted text",
    )
    parser.add_argument(
        "--keep-front-matter",
        action="store_true",
        help="Keep title/author front matter before ABSTRACT or INTRODUCTION",
    )
    args = parser.parse_args()

    out_dir = args.output or (os.path.splitext(args.pdf)[0] + "_chunks")
    extract_text(
        pdf_path=args.pdf,
        out_dir=out_dir,
        chunk_size=args.chunk_size,
        top_margin_ratio=args.top_margin,
        bottom_margin_ratio=args.bottom_margin,
        columns=args.columns,
        keep_captions=args.keep_captions,
        keep_references=args.keep_references,
        keep_page_markers=args.keep_page_markers,
        keep_front_matter=args.keep_front_matter,
        backend=args.backend,
    )


if __name__ == "__main__":
    main()