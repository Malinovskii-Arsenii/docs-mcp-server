import re
from dataclasses import dataclass
from pathlib import Path

HEADING = re.compile(r"^#{1,3}\s+(.+)$")


@dataclass(frozen=True)
class Chunk:
    file: str
    heading: str
    line: int
    text: str

    @property
    def source(self) -> str:
        return f"{self.file}:{self.line}"


def split_markdown(file: str, content: str) -> list[Chunk]:
    """Split a document into one chunk per heading, so every chunk covers one topic."""
    chunks = []
    heading, start, body = file, 1, []

    def save():
        text = "\n".join(body).strip()
        if text:
            chunks.append(Chunk(file, heading, start, text))

    for number, line in enumerate(content.splitlines(), start=1):
        match = HEADING.match(line)
        if match:
            save()
            heading, start, body = match.group(1).strip(), number, []
        else:
            body.append(line)
    save()
    return chunks


def load_folder(folder: Path) -> list[Chunk]:
    chunks = []
    for path in sorted(folder.rglob("*.md")):
        name = path.relative_to(folder).as_posix()
        chunks += split_markdown(name, path.read_text(encoding="utf-8"))
    return chunks
