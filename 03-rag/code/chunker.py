import json
import re
from pathlib import Path
from sentence_transformers import SentenceTransformer

MAX_TOKENS = 200
OVERLAP_TOKENS = 40

ROOT = Path(__file__).parent.parent
notes_dir = Path(json.loads((ROOT / "config.json").read_text())["notes_dir"])
model = SentenceTransformer("all-MiniLM-L6-v2")

def count_tokens(text):
    return len(model.tokenizer.encode(text))

def split_by_headings(text):
    sections, stack, lines, in_fence = [], [], [], False

    def flush():
        body = "\n".join(lines).strip()
        if body:
            sections.append((" > ".join(title for _, title in stack), body))
        lines.clear()

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else re.match(r"^(#{1,6})\s+(.*)", line)
        if match:
            flush()
            level = len(match.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, match.group(2).strip()))
        elif in_fence or not re.match(r"^\s*([-*_])\1{2,}\s*$", line):
            lines.append(line)
    flush()
    return sections

def split_long(body, budget):
    if count_tokens(body) <= budget:
        return [body]
    units = []
    for para in re.split(r"\n\s*\n", body):
        if count_tokens(para) <= budget:
            units.append(para)
        else:
            units.extend(para.split("\n"))
    pieces, current = [], []
    for unit in units:
        if current and count_tokens("\n\n".join(current + [unit])) > budget:
            pieces.append("\n\n".join(current))
            last = current[-1]
            keep = (count_tokens(last) <= OVERLAP_TOKENS
                    and count_tokens(last + "\n\n" + unit) <= budget)
            current = [last] if keep else []
        current.append(unit)
    pieces.append("\n\n".join(current))
    return pieces

def build_chunks():
    chunks = []
    for path in sorted(notes_dir.rglob("*.md")):
        file = str(path.relative_to(notes_dir))
        for heading, body in split_by_headings(path.read_text(encoding="utf-8")):
            heading = heading or path.stem
            for piece in split_long(body, MAX_TOKENS - count_tokens(heading)):
                chunks.append({"file": file, "heading": heading,
                               "text": f"{heading}\n{piece}"})
    return chunks

if __name__ == "__main__":
    chunks = build_chunks()
    print("Chunks:", len(chunks))
    print("Largest:", max(count_tokens(c["text"]) for c in chunks))
    print("\nSMALLEST:")
    for c in sorted(chunks, key=lambda c: count_tokens(c["text"]))[:5]:
        print(f"\n--- {c['file']}\n{c['text']}")