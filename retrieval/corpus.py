"""Build the chunk corpus from the spec files, with spec, version and release metadata."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from parsers.docx_parser import VERSION_CODE_RE, DocxParser, parse_version_code

# Clause numbers: "5.4.4", "5.1.1a", "5.2a", and annex clauses such as "A.2".
CLAUSE_RE = re.compile(r"^((?:[A-Z](?=\.)|\d+[a-z]?)(?:\.\d+[a-z]?)*)\s")


@dataclass
class Chunk:
    id: str
    spec: str       # "38321"
    version: str    # "19.4.0"
    release: str    # "19"
    section: str    # "5.4.4 Scheduling Request"
    clause: str     # "5.4.4"
    text: str       # breadcrumb + body, as indexed


def clause_of(section: str) -> str:
    m = CLAUSE_RE.match(section)
    return m.group(1) if m else ""


def build(specs_dir: Path, chunk_size: int = 1500, overlap: int = 300) -> list[Chunk]:
    parser = DocxParser(chunk_size=chunk_size, chunk_overlap=overlap)
    out: list[Chunk] = []
    for path in sorted(specs_dir.glob("*.docx")):
        m = VERSION_CODE_RE.search(path.stem)
        if not m:
            continue
        code = "".join(m.groups())
        spec = path.stem.split("-")[0]
        version = parse_version_code(code)
        for c in parser.process_document(str(path), spec_id=path.stem):
            out.append(Chunk(id=f"{spec}-{code}-{c['chunk_id']}", spec=spec, version=version,
                             release=version.split(".")[0], section=c["section"],
                             clause=clause_of(c["section"]), text=c["text"]))
    return out


def load_or_build(specs_dir: Path, cache: Path) -> list[Chunk]:
    """Corpus cached as JSONL (contains spec text: keep it out of version control)."""
    files = sorted((p.name, p.stat().st_size) for p in specs_dir.glob("*.docx"))
    key = hashlib.sha256(json.dumps(files).encode()).hexdigest()[:12]
    path = cache / f"corpus-{key}.jsonl"
    if path.exists():
        return [Chunk(**json.loads(line)) for line in path.open(encoding="utf-8")]
    chunks = build(specs_dir)
    cache.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c)) + "\n")
    return chunks


def fingerprint(chunks: list[Chunk]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.id.encode())
    return h.hexdigest()[:12]
