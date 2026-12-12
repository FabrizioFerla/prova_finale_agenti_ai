# IMPORT
from pathlib import Path
from pydantic import BaseModel
from docling.document_converter import DocumentConverter
from docling_core.types.doc import TableItem, TextItem, DocItemLabel

#COSTANTI
BASE_FOLDER = Path(__file__).resolve().parent
DOCUMENTS = BASE_FOLDER / "documents"


#CONVERTER
converter = DocumentConverter()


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

#INDEXING
def list_pdfs(file_path: Path) -> list[Path]:
    """
    Funzione che a partire dalla root estrae i nomi dei file PDF e li restituisce in una lista
    """
    files = []
    for file in file_path.iterdir():
        if file.is_file() and file.suffix == '.pdf':
            files.append(file)
    return files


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


#AGENTS


#RAGAS


#LANGSMITH