"""The knowledge base: markdown policy documents, split into one chunk per "## " section.

Why section chunks and not fixed-size windows? Policy docs are already written as small, self-contained sections
("Return windows", "Cash-on-delivery refunds"). A section is the unit a customer question maps to, and its heading
is a ready-made citation.
"""
import re
from dataclasses import dataclass
from pathlib import Path

FRONTMATTER = re.compile(r"^---\n(.*?)\n---\n", re.S)


@dataclass(frozen=True)
class Chunk:
    id: str           # "returns#return-windows"
    doc_id: str       # "returns"
    title: str        # "Returns policy"
    heading: str      # "Return windows"
    text: str         # section body
    updated: str = ""

    @property
    def source(self) -> str:
        return f"{self.title} > {self.heading}"

    @property
    def search_text(self) -> str:
        """What gets indexed: title and heading carry a lot of the meaning in short sections."""
        return f"{self.title}. {self.heading}. {self.text}"


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def parse_doc(raw: str, fallback_id: str) -> list[Chunk]:
    meta: dict[str, str] = {}
    m = FRONTMATTER.match(raw)
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
        raw = raw[m.end():]
    doc_id = meta.get("id", fallback_id)
    title = meta.get("title", doc_id)
    chunks = []
    for section in re.split(r"^## ", raw, flags=re.M)[1:]:
        heading, _, body = section.partition("\n")
        body = " ".join(body.split())
        if body:
            chunks.append(Chunk(id=f"{doc_id}#{_slug(heading)}", doc_id=doc_id, title=title, heading=heading.strip(),
                                text=body, updated=meta.get("updated", "")))
    return chunks


def load_chunks(knowledge_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(knowledge_dir.glob("*.md")):
        chunks.extend(parse_doc(path.read_text(encoding="utf-8"), path.stem))
    ids = [c.id for c in chunks]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate knowledge chunk ids: {sorted(dupes)}")
    return chunks
