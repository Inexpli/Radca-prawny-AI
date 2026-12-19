from __future__ import annotations

import re
import os
import uuid
from typing import Dict, List
from typing import TYPE_CHECKING
from config import CONFIG, DATA_SOURCES

if TYPE_CHECKING:
    from qdrant_client import QdrantClient
    from sentence_transformers import SentenceTransformer

ARTICLE_PATTERN = re.compile(
    r'^(?:(?:[#*+\-]+\s*)|(?:\d+\.\s+))?(?:&lt;|<|\[)?(?:\*\*)?Art\.\s+'
    r'(?P<number>\d+[a-z]{0,3})'
    r'(?:\s*\[\s*(?P<index_bracket>\d+[a-z]{0,2})\s*\]'
    r'|\s*\^\s*(?P<index_caret>\d+[a-z]{0,2})'
    r'|\s+(?P<index_spaced>\d+[a-z]{0,2})'
    r'|(?P<index_super>[⁰¹²³⁴⁵⁶⁷⁸⁹]+[a-z]{0,2}))?'
    r'\s*\.(?:\*\*)?',
    re.IGNORECASE,
)
SUPERSCRIPT_DIGITS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def ensure_directories(path: str) -> None:
    """Tworzy katalogi, jeśli nie istnieją."""
    directory = os.path.dirname(path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory)


def download_pdf(source_url: str, pdf_path: str) -> None:
    """Pobiera PDF i odrzuca odpowiedzi HTML zwrócone przez serwer zamiast dokumentu."""
    import requests

    ensure_directories(pdf_path)
    try:
        with requests.get(source_url, timeout=120, allow_redirects=True) as response:
            response.raise_for_status()
            content = response.content
    except requests.TooManyRedirects as error:
        raise RuntimeError(f"Zbyt wiele przekierowań podczas pobierania {source_url}") from error

    if not content.startswith(b"%PDF"):
        raise RuntimeError(f"Adres {source_url} nie zwrócił pliku PDF.")

    with open(pdf_path, "wb") as file:
        file.write(content)


def convert_pdf_to_markdown(source_url: str, output_path: str) -> None:
    """Konwertuje plik PDF z podanego URL do formatu Markdown i zapisuje go lokalnie."""
    from docling.document_converter import DocumentConverter

    ensure_directories(output_path)
    pdf_path = os.path.splitext(output_path)[0] + ".pdf"

    print(f"LOG: Pobieranie {source_url} -> {pdf_path} ...")
    download_pdf(source_url, pdf_path)

    print(f"LOG: Konwertowanie {pdf_path} -> {output_path} ...")
    converter = DocumentConverter()
    doc = converter.convert(pdf_path).document

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(doc.export_to_markdown())

    print(f"LOG: Zapisano dokument do {output_path}")


def clean_noise(text: str) -> str:
    """Usuwa niepotrzebne bloki tekstu z dokumentu."""
    lines = text.split('\n')
    cleaned_lines = []
    skip_block = False
    
    for line in lines:
        s_line = line.strip()
        if s_line.startswith("1) Niniejsza ustawa") or s_line.startswith("Opracowano na podstawie") or s_line == "©Kancelaria Sejmu":
            skip_block = True
            continue
        
        if ARTICLE_PATTERN.match(s_line):
            skip_block = False
            
        if not skip_block:
            cleaned_lines.append(line)
    
    return "\n".join(cleaned_lines)


def parse_legal_act(text: str, source_label: str) -> List[Dict]:
    """
    Parsuje polskie akty prawne (Kodeksy, Konstytucję) dzieląc je na artykuły.
    """
    chapter_pattern = re.compile(r'^##\s+(Rozdział\s+[IVXLCDM]+|[IVXLCDM]+\.)', re.MULTILINE | re.IGNORECASE)
    
    chunks = []
    lines = text.split('\n')
    
    current_chapter = "Brak rozdziału / Część ogólna"
    article_chapter = current_chapter
    current_art_num = None
    current_content = []
    
    for line in lines:
        line = line.strip()
        if not line: continue

        chap_match = chapter_pattern.match(line)
        if chap_match:
            current_chapter = line.replace("##", "").strip()
            continue

        art_match = ARTICLE_PATTERN.match(line)
        if art_match:
            if current_art_num:
                full_text = "\n".join(current_content).strip()
                if full_text:
                    chunks.append({
                        "text": full_text,
                        "metadata": {
                            "source": source_label,
                            "chapter": article_chapter,
                            "article": f"Art. {current_art_num}"
                        }
                    })
            
            article_index = (
                art_match.group("index_bracket")
                or art_match.group("index_caret")
                or art_match.group("index_spaced")
                or art_match.group("index_super")
            )
            if article_index:
                article_index = "".join(
                    character.translate(SUPERSCRIPT_DIGITS)
                    if character.isdigit()
                    else character
                    for character in article_index
                )
            current_art_num = f"{art_match.group('number')}{article_index or ''}"
            article_chapter = current_chapter
            current_content = [line]
        else:
            if current_art_num:
                current_content.append(line)
    
    if current_art_num and current_content:
        chunks.append({
            "text": "\n".join(current_content).strip(),
            "metadata": {
                "source": source_label,
                "chapter": article_chapter,
                "article": f"Art. {current_art_num}"
            }
        })
        
    print(f"LOG: Sparsowano {len(chunks)} artykułów dla źródła: {source_label}")
    return chunks


def process_and_index(client: QdrantClient, embedder: SentenceTransformer, config: Dict) -> None:
    """
    Profesjonalna logika przetwarzania:
    - Bezpieczne tworzenie kolekcji
    - Dynamiczne wykrywanie wymiarowości modelu
    - Zoptymalizowany upload
    """
    from qdrant_client.http import models
    from fastembed import SparseTextEmbedding

    collection_name = config["collection_name"]
    file_path = config["file_path"]
    source_url = config.get("url")
    source_label = config["source_label"]
    
    embedding_dim = embedder.get_sentence_embedding_dimension()
    sparse_embedder = SparseTextEmbedding(model_name=CONFIG["SPARSE_MODEL"])

    print(f"\n--- Przetwarzanie: {source_label} ({collection_name}) ---")

    try:
        convert_pdf_to_markdown(source_url, file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            raw_text = f.read()
        
        clean_text = clean_noise(raw_text)
        articles = parse_legal_act(clean_text, source_label)

        if not articles:
            raise ValueError("Nie znaleziono artykułów. Sprawdź format pliku lub regex.")

        if not client.collection_exists(collection_name):
            client.create_collection(
                collection_name=collection_name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=embedding_dim,
                        distance=models.Distance.DOT
                    )
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams()
                }
            )
            print(f"LOG: Utworzono nową kolekcję: {collection_name}")
        else:
            print(f"LOG: Kolekcja {collection_name} istnieje. Dopisuję/Aktualizuję dane.")

        print("LOG: Generowanie embeddingów...")
        
        documents_to_embed = [
            f"passage: {art['metadata']['source']} {art['metadata']['chapter']} {art['metadata']['article']} {art['text']}"
            for art in articles
        ]

        dense_embeddings = embedder.encode(documents_to_embed, normalize_embeddings=True)
        sparse_embeddings = list(sparse_embedder.embed(documents_to_embed))

        print(f"LOG: Przygotowywanie {len(articles)} punktów...")
        points = []
        for idx, art in enumerate(articles):
            unique_string = f"{art['metadata']['source']}_{art['metadata']['article']}"
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, unique_string))
            
            dense_vec = dense_embeddings[idx].tolist()
            sparse_result = sparse_embeddings[idx]
            
            qdrant_sparse_vec = models.SparseVector(
                indices=sparse_result.indices.tolist(),
                values=sparse_result.values.tolist()
            )
            
            payload_data = {
                "text": art['text'],
                "chapter": art['metadata']['chapter'],
                "article": art['metadata']['article'],
                "source": art['metadata']['source'],
                "full_markdown": f"## {art['metadata']['article']}\n{art['text']}" 
            }
            
            points.append(models.PointStruct(
                id=point_id,
                vector={
                    "dense": dense_vec,
                    "sparse": qdrant_sparse_vec
                },
                payload=payload_data
            ))

        client.upload_points(
            collection_name=collection_name,
            points=points,
            batch_size=100,
            wait=True
        )

        print(f"SUKCES: Zakończono dla {collection_name}. Zaktualizowano {len(points)} rekordów.")

    except Exception as e:
        print(f"BŁĄD: Wystąpił błąd przy przetwarzaniu {source_label}: {str(e)}")
        raise e
    
    
def main():
    from qdrant_client import QdrantClient
    from sentence_transformers import SentenceTransformer

    print("LOG: Inicjalizacja modelu embeddingów (to może chwilę potrwać)...")
    embedder = SentenceTransformer(CONFIG["DENSE_MODEL"], device="cuda")
    
    print("LOG: Łączenie z Qdrant...")
    client = QdrantClient(path=CONFIG["QDRANT_PATH"])
    
    collection = CONFIG["SEARCHING_COLLECTION"]

    if client.collection_exists(collection):
        print(f"LOG: Kolekcja '{collection}' już istnieje w Qdrant.")
        client.delete_collection(collection)
        print(f"LOG: Usunięto istniejącą kolekcję '{collection}' dla czystej instalacji.")

    for source_config in DATA_SOURCES:
        process_and_index(client, embedder, source_config)
    
    print("\nLOG: Wszystkie operacje zakończone pomyślnie.")

if __name__ == "__main__":
    main()
