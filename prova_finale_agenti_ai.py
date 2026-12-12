# IMPORT
from pathlib import Path
from pydantic import BaseModel
from docling.document_converter import DocumentConverter
from docling_core.types.doc import TableItem, TextItem, DocItemLabel
from llama_index.core.node_parser import SentenceSplitter
from itertools import groupby
import tiktoken
from llama_index.core import Document
from llama_index.core.schema import BaseNode

#COSTANTI
BASE_FOLDER = Path(__file__).resolve().parent
DOCUMENTS = BASE_FOLDER / "documents"


#CONVERTER
converter = DocumentConverter()
encoder = tiktoken.encoding_for_model("gpt-4o")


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
                markdown=df.to_markdown(index=False),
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

## CHUNKING
def chunking_texts(texts: list[TextModel], chunk_size: int = 256, chunk_overlap: int = 30) -> list[BaseNode]:
    """
    Funzione che a partire da una lista di testi li chunkizza in base alla dimensione del chunk
    """
    chunks = []
    for (section, source), group in groupby(texts, key=lambda x: (x.section, x.source)):
        items = [g for g in group if g.label != DocItemLabel.SECTION_HEADER.value]

        if not items:
            continue
        pages = [item.page for item in items if item.page is not None]
        chunks.append(Document(
            text="\n\n".join([item.text for item in items]),
            metadata={
                "source": source,
                "section": section,
                "type": "text",
                "pages": pages
            }
        ))

    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    text_nodes = splitter.get_nodes_from_documents(chunks)
    return text_nodes


files = list_pdfs(DOCUMENTS)
table, doc1 = parsing_pdf(files[0])

texts = doc1

chunks = chunking_texts(texts)


for chunk in chunks:
    print(f"Chunk: {chunk}\n")

#AGENTS


#RAGAS


#LANGSMITH