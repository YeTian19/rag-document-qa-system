from pathlib import Path
from typing import List, Dict
from pypdf import PdfReader
from docx import Document


DATA_DIR = Path("data")


def read_txt(file_path: Path) -> str:
    return file_path.read_text(encoding="utf-8", errors="ignore")


def read_pdf(file_path: Path) -> str:
    reader = PdfReader(str(file_path))
    texts = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            texts.append(text)
    return "\n".join(texts)


def read_docx(file_path: Path) -> str:
    doc = Document(str(file_path))
    texts = [para.text for para in doc.paragraphs if para.text.strip()]
    return "\n".join(texts)


def load_document(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    if suffix == ".txt":
        return read_txt(file_path)
    if suffix == ".pdf":
        return read_pdf(file_path)
    if suffix == ".docx":
        return read_docx(file_path)
    raise ValueError(f"Unsupported file type: {suffix}")


def split_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def process_documents(data_dir: Path) -> List[Dict]:
    all_chunks = []

    for file_path in data_dir.iterdir():
        if file_path.is_file():
            try:
                text = load_document(file_path)
                chunks = split_text(text)

                for i, chunk in enumerate(chunks):
                    all_chunks.append(
                        {
                            "source": file_path.name,
                            "chunk_id": i,
                            "text": chunk,
                        }
                    )

                print(f"[OK] {file_path.name}: {len(chunks)} chunks")

            except Exception as e:
                print(f"[ERROR] {file_path.name}: {e}")

    return all_chunks


if __name__ == "__main__":
    chunks = process_documents(DATA_DIR)
    print(f"\nTotal chunks: {len(chunks)}")

    if chunks:
        print("\nFirst chunk example:")
        print(chunks[0])