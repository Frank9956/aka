import hashlib
import pymupdf


def file_hash(data):
    """Same file gives the same hash, so duplicates can be skipped."""
    return hashlib.sha256(data).hexdigest()


def make_chunks(data, name, size=180, overlap=30):
    """Split each page into small overlapping pieces (size is in words)."""
    chunks = []
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        for page_no, page in enumerate(pdf, start=1):
            words = page.get_text().split()
            start = 0
            while start < len(words):
                text = " ".join(words[start:start + size])
                chunks.append({"doc": name, "page": page_no, "text": text})
                if start + size >= len(words):
                    break
                start += size - overlap
    return chunks
