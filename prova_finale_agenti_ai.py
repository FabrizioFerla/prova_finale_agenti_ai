# IMPORT
import re
import chromadb
from pathlib import Path
from typing import Optional
from pydantic import BaseModel
from typing import Literal
from itertools import groupby
from docling.document_converter import DocumentConverter
from docling_core.types.doc import TableItem, TextItem, DocItemLabel
from llama_index.core import VectorStoreIndex, StorageContext, Settings
from llama_index.core.schema import TextNode
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

#COSTANTI
BASE_FOLDER = Path(__file__).resolve().parent
DOCUMENTS = BASE_FOLDER / "documents"
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
CHROMA_DIR = "storage/chroma"
DOCSTORE_DIR = "storage/docstore"
COLLECTION = "collection"

#CONVERTER
converter = DocumentConverter()
client = chromadb.PersistentClient(path=CHROMA_DIR)


#MODELS

class TableModel(BaseModel):
    id: str
    rows: list[dict]
    markdown: str
    source: str
    page: int | None = None
    section: str | None = None

class TextModel(BaseModel):
    text: str
    source: str
    label: DocItemLabel
    page: int | None = None
    section: str | None = None

class Metadata(BaseModel):
    source: str
    section: str | None = None
    type: Literal["text", "table","kpi", "segnalazione"]
    page_start: int | None = None
    page_end: int | None = None
    table_id: Optional[str] = None

#RECUPER DOCUMENTI

def list_pdfs(file_path: Path) -> list[Path]:
    """
    Funzione che a partire dalla root estrae i nomi dei file PDF e li restituisce in una lista
    """
    files = []
    for file in file_path.iterdir():
        if file.is_file() and file.suffix == '.pdf':
            files.append(file)
    return files

#INDEXING

##PARSING

def parsing_pdf(file_path: Path)-> tuple[list[TableModel], list[TextModel]]:
    """
    Funzione che a partire da un file PDF estrae le tabelle e i testi e li restituisce in due liste
    """
    document = converter.convert(file_path).document

    tables, texts = [], []
    section =  None

    for item, _ in document.iterate_items():
        page = item.prov[0].page_no if item.prov else None

        if isinstance(item, TableItem):
            df = item.export_to_dataframe(doc=document)
            tables.append(TableModel(
                id = f"{file_path.stem}_page_{page}_table_{len(tables)}",
                rows=df.to_dict(orient="records"),
                markdown=df.to_markdown(index=False, disable_numparse=True),
                source = file_path.name,
                page = page,
                section = section
            ))

        elif isinstance(item, TextItem):
            if item.label == DocItemLabel.SECTION_HEADER:
                section = item.text
            texts.append(TextModel(
                text = item.text,
                source = file_path.name,
                label = item.label.value,
                page = page,
                section = section
            ))

    return tables, texts

## PREPARING NODE
def text_to_nodes(texts: list[TextModel], chunk_size: int = 256, chunk_overlap: int = 30) -> list[TextNode]:
    """
    Funzione che a partire da una lista di testi li chunkizza in base alla dimensione del chunk
    """
    nodes = []
    for (section, source), group in groupby(texts, key=lambda x: (x.section, x.source)):
        items = [g for g in group if g.label != DocItemLabel.SECTION_HEADER.value]

        if not items:
            continue
        pages = [item.page for item in items if item.page is not None]

        metadata = Metadata(
            source=source,
            section=section,
            type="text",
            page_start=min(pages) if pages else None,
            page_end=max(pages) if pages else None
        )


        nodes.append(TextNode(
            text="\n\n".join([item.text for item in items]),
            metadata = metadata.model_dump(exclude_none= True),
            excluded_embed_metadata_keys=["type","pages", "page_start", "page_end"]
        ))

    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    text_nodes = splitter.get_nodes_from_documents(nodes)
    return text_nodes


def table_to_nodes(tables: list[TableModel]) -> list[TextNode]:
    """
    Funzione che a partire da una lista di tabelle le chunkizza in base alla dimensione del chunk
    """
    nodes = []
    for table in tables:
        metadata = Metadata(
            source=table.source,
            section=table.section,
            type="table",
            page_start=table.page,
            page_end=table.page,
            table_id=table.id
        )

        nodes.append(TextNode(
            text=table.markdown,
            metadata=metadata.model_dump(exclude_none=True),
            excluded_embed_metadata_keys=["type", "pages", "page_start", "page_end"]
        ))

    return nodes

def prepare_nodes() -> list[TextNode]:
    """
    Funzione che a partire dai file PDF estrae i testi e le tabelle e li chunkizza in base alla dimensione del chunk
    """
    tables, texts = [], []
    pdfs = list_pdfs(DOCUMENTS)

    for pdf in pdfs:
        pdf_tables, pdf_texts = parsing_pdf(pdf)
        tables.extend(pdf_tables)
        texts.extend(pdf_texts)

    text_nodes = text_to_nodes(texts)
    table_nodes = table_to_nodes(tables)

    return text_nodes + table_nodes

def build_index(nodes: list[TextNode]) -> VectorStoreIndex:
    """Calcola gli embedding, salva i vettori in Chroma e i nodi nel docstore (per BM25)."""
    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBEDDING_MODEL)

    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION)

    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex(nodes=nodes, storage_context=storage_context)

    storage_context.docstore.add_documents(nodes)
    storage_context.persist(persist_dir=str(DOCSTORE_DIR))
    return index

#RECUPERO KPI
## NUMBER CONVERTER

def to_number(text: str) -> float | None:
    """
    Funzione che normalizza i numeri.
    es. 36.555 -> 36555.0
        (45682) -> -45682

    Altimenti None
    """
    text = str(text).replace("*", "").strip()
    negativo = text.startswith("(")
    text = text.strip("()").replace(".","").replace(",",".")

    try:
        numero = float(text)
    except:
        return None

    return -numero if negativo else numero


def raw_facts(tables: list[TableModel]) -> list[dict]:
    """
    Ogni cella di ogni tabella diventa un fatto: fonte, etichetta , valore
    
    """
    facts = []

    for table in tables:
        for row in table.rows:
            celle = list(row.itmes())
            etichetta = re.sub(r"\(.*?\)", "", str(celle[0][1])).strip()
            for colonna, valore in celle[1:]:
                anno = re.search(r"(19|20)\d\d", str(colonna))
                numero = to_number(valore)
                if anno and numero is None:
                    facts.appen({
                        "source": table.source, "table_id": table.id, "page": table.page,
                        "label": etichetta, "year": int(anno),
                        "value": numero, "raw": str(valore)
                    })

    return facts

#AGENTS


#RAGAS


#LANGSMITH