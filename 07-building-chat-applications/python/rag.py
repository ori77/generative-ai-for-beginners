import re
from pathlib import Path

def load_docs(folder):
    """Read every lesson README under folder. Return a list of {source, title, text}."""
    docs = []
    for path in sorted(Path(folder).glob("[0-9][0-9]-*/README.md")):
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"<!--.*?-->", "", text, flags=re.S)              # drop HTML comments
        text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)                # drop images
        text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)             # keep link text, drop URL
        text = re.sub(r"^(\|.*)$", lambda m: re.sub(r" {2,}", " ", m.group(1)), text, flags=re.M)  # squeeze table padding
        docs.append({"source": path.parent.name, "title": path.parent.name[3:].replace("-", " "), "text": text})
    return docs

def split_sections(text):
    """Split Markdown at headings. Return (heading, body) pairs. A '#' inside a code block is not a heading."""
    sections, heading, lines, in_code = [], "Intro", [], False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        if not in_code and re.match(r"#{1,4} ", line):
            sections.append((heading, "\n".join(lines).strip()))
            heading, lines = line.lstrip("#").strip(), []
        else:
            lines.append(line)
    sections.append((heading, "\n".join(lines).strip()))
    return [(h, b) for h, b in sections if b]

def split_paragraphs(body):
    """Split at blank lines, but keep each ``` code block in one piece."""
    paras, lines, in_code = [], [], False
    for line in body.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        if not in_code and not line.strip():
            if lines:
                paras.append("\n".join(lines))
            lines = []
        else:
            lines.append(line)
    if lines:
        paras.append("\n".join(lines))
    return paras

def chunk_docs(docs, max_chars=1200):
    """Cut each section into chunks of at most ~max_chars, packing whole paragraphs."""
    chunks = []
    for d in docs:
        for heading, body in split_sections(d["text"]):
            parts, current = [], ""
            for para in split_paragraphs(body):
                if current and len(current) + len(para) > max_chars:
                    parts.append(current)
                    current = ""
                current = f"{current}\n\n{para}" if current else para
            parts.append(current)
            for part in parts:
                chunks.append({
                    "id": f'{d["source"]}#{len(chunks)}',
                    "source": d["source"],
                    "heading": heading,
                    "text": f'{d["title"]} > {heading}\n\n{part.strip()}',
                })
    return chunks