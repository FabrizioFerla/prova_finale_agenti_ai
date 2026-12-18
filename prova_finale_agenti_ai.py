# IMPORT
import os
from abc import ABC
from dotenv import load_dotenv
import re
import json
import chromadb
from collections import defaultdict
from pathlib import Path
from typing import Optional
from pydantic import BaseModel
from typing import Literal, Type, TypeVar
from itertools import groupby
from langchain_openai import ChatOpenAI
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
STORAGE = BASE_FOLDER / "storage"
ARCHIVE = STORAGE / "archivio.json"
MODEL_NAME = "openai/gpt-oss-120b"
SOGLIA_COVENANT = 3.5

LLM_API_BASE_URL= "https://api.groq.com/openai/v1"

KPI_STANDARD = Literal["ricavi", "crescita_ricavi", "ebitda", "liquidita", "debiti_lungo",
                       "debiti_breve", "pfn", "pfn_ebitda", "servizio_debito", "altro"]


#CONVERTER
load_dotenv()
converter = DocumentConverter()
client = chromadb.PersistentClient(path=CHROMA_DIR)
T = TypeVar("T", bound=BaseModel)


class LLM(ABC):

    @property
    def chat_model(self):
        """Proprietà in sola lettura per accedere al modello."""
        return self._chat
    
class ApiLLM(LLM):
    """Espone un modello chat remoto tramite un endpoint compatibile OpenAI (Groq, OpenRouter, OpenAI...)."""

    def __init__(self, api_key):
        self._chat = ChatOpenAI(
            model=MODEL_NAME,
            api_key=api_key,
            base_url=LLM_API_BASE_URL,
            temperature=0
        )

    def invoke(self, prompt, schema: Type[T] | None = None):
        if schema is None:
            return self._chat.invoke(prompt).content
        return self._chat.with_structured_output(
            schema, method="json_schema"
        ).invoke(prompt)

def get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print(f"Chiave API mancante: imposta la variabile d'ambiente GROQ_API_KEY.")

    return ApiLLM(api_key)

llm = get_llm()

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

class Abbinamento(BaseModel):
    etichetta: str
    kpi: KPI_STANDARD


class Abbinamenti(BaseModel):
    risultati: list[Abbinamento]

class FattoTesto(BaseModel):
    """Un valore numerico citato nel testo di un documento."""
    etichetta: str      # cosa misura, es. "crescita ricavi", "investimenti"
    anno: int
    valore: float       # in migliaia di euro se è un importo; in % se è una percentuale
    frase: str          # la frase del documento da cui è preso, copiata parola per parola


class FattiTesto(BaseModel):
    fatti: list[FattoTesto]


class SegnalazioneLLM(BaseModel):
    """Una criticità qualitativa trovata leggendo il documento."""
    tipo: Literal["dichiarazione_non_supportata", "incoerenza_interna",
                  "dato_mancante", "passaggio_ambiguo"]
    frase: str          # la frase del documento, copiata parola per parola
    motivo: str         # perché è una criticità, citando i numeri se servono


class SegnalazioniLLM(BaseModel):
    segnalazioni: list[SegnalazioneLLM]

class KPICalcolato(BaseModel):
    """Un KPI letto o calcolato dall'LLM, con la formula usata (per poterlo verificare)."""
    documento: str
    anno: int
    kpi: str
    valore: float
    calcolo: str        # es. "26500 + 9800 - 3100 = 33200" oppure "letto dalla tabella"

class SegnalazioneCalcolo(BaseModel):
    documento: str
    anno: int | None = None
    tipo: Literal["quadratura", "covenant", "incoerenza_documenti", "calcolo_errato"]
    descrizione: str    # deve contenere i numeri confrontati


class RisultatoCalcolo(BaseModel):
    kpi: list[KPICalcolato]
    segnalazioni: list[SegnalazioneCalcolo]

class ControlloTotali(BaseModel):
    segnalazioni: list[SegnalazioneCalcolo]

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

# PREPARING NODE
## NODI: TESTI E TABELLE

def text_to_nodes(texts: list[TextModel], chunk_size: int = 256, chunk_overlap: int = 30) -> list[TextNode]:
    """
    Funzione che ragruppa i testi per sezione e li divide in chunk con il SentenceSplitter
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
    Converte le tabelle in TextNode con markdown e metadata, senza chunking.
    Le tabelle sono considerate unità atomiche e non vengono suddivise in chunk.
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



#RECUPERO KPI
## NUMBER CONVERTER

def to_number(text: str) -> float | None:
    """
    Funzione che normalizza i numeri.
    es. 36.555 -> 36555.0
        (45682) -> -45682

    Altimenti None
    """
    text = str(text).replace("*", "").strip().rstrip("xX%").strip()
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
            celle = list(row.items())
            etichetta = re.sub(r"\(.*?\)", "", str(celle[0][1])).strip()
            for colonna, valore in celle[1:]:
                anno = re.search(r"(19|20)\d\d", str(colonna))
                numero = to_number(valore)
                if anno and numero is None:
                    facts.append({
                        "source": table.source, "table_id": table.id, "page": table.page,
                        "label": etichetta, "year": int(anno.group()),
                        "value": numero, "raw": str(valore)
                    })

    return facts

def map_labels(etichette: list[str]) -> dict[str, str]:
    """
    Funzione che chiama l'LLM per abbina re le etichette dei KPI ai KPI standard definiti in KPI_STANDARD.
    """
    prompt = ("Sei un esperto di finanza e contabilità. Per ogni etichetta presa da tabelle o testi di documenti"
                "finanziari, indica il KPI standard corrispondente. Se non c'è corrispondenza, scrivi 'altro'"
                + "\n".join(f"- {etichetta}" for etichetta in etichette)
            )
    llm_response = llm.invoke(prompt,Abbinamenti)

    return {a.etichetta: a.kpi for a in llm_response.risultati if a.kpi != "altro"}

def _verifica_frase(frase: str, testo: str) -> bool:
    """
    Verifica se la frase estratta dal testo è effettivamente presente nel testo.
    Normalizza il testo e la frase, rimuovendo spazi multipli e convertendo in minuscolo.
    Restituisce True se la frase è presente nel testo, altrimenti False.
    """
    norm = lambda t: re.sub(r"\s+", " ", t).strip().lower()
    return norm(frase)[:60] in norm(testo)

def text_facts(texts: list[TextModel]) -> list[dict]:
    """
    Legge il testo di ogni documento con l'LLM e restituisce i valori numerici citati,
    nello stesso formato dei fatti di raw_facts. Scarta i valori la cui frase non è nel documento.
    """
    facts = []
    for source in sorted(t.source for t in texts):
        testo = "\n".join(s.text for s in texts if s.source == source )
        prompt = (
            "Sei un analista finanziario. Dal testo seguente estrai SOLO i valori numerici"
            "esplicitamente scritti nel testo (importi, percentuali, multipli), con l'anno a cui si riferiscono."
            "Gli importi vanno in migliaia di euro. Per ogni valore copia parola per parola la frase da cui lo prendi."
            "Non calcolare nulla e non inventare valori. \n\n" + testo
        )

    risposta = llm.invoke(prompt, FattiTesto)
    for f in risposta.fatti:
        if not _verifica_frase(f.frase, testo):
            continue
        facts.append({
                "source": source, "table_id": None, "page": None,
                "label": f.etichetta, "year": f.anno,
                "value": f.valore, "raw": f.frase
            })

    return facts

def check_totals(tables: list[TableModel]) -> list[str]:
    """
    L'LLM legge ogni tabella e verifica che le righe 'Totale' corrispondano
    alla somma delle voci che le compongono.
    """
    segnalazioni = []
    for table in tables:
        if "totale" not in table.markdown.lower():
            continue                                    # niente totali: niente da controllare
        prompt = (
            "Sei un revisore contabile. Nella tabella seguente (numeri in formato italiano: "
            "il punto separa le migliaia, le parentesi indicano valori negativi) verifica, per ogni "
            "colonna di anno, che ogni riga che inizia con 'Totale' sia uguale alla somma delle voci "
            "che la compongono. Un totale generale può essere la somma di altri totali. "
            "Segnala SOLO i totali che non tornano, riportando la somma che hai calcolato e il "
            "totale indicato. Se tutto torna, restituisci una lista vuota.\n\n"
            f"Documento: {table.source} – Sezione: {table.section}\n\n{table.markdown}"
        )
        risposta = llm.invoke(prompt, ControlloTotali)
        segnalazioni += [f"{s.documento} {s.anno or ''} [{s.tipo}]: {s.descrizione}"
                         for s in risposta.segnalazioni]
    return segnalazioni


def compute_and_check(facts: list[dict], abbinamenti: dict[str, str],
                      tables: list[TableModel]) -> dict:
    """
    L'LLM riceve i valori già abbinati ai KPI standard, calcola gli indicatori derivati
    ed esegue i controlli. Restituisce {"kpi": [...], "segnalazioni": [...]}.
    """
    valori = []
    for f in facts:
        nome = abbinamenti.get(f["label"].lower(), "altro")
        if nome != "altro":
            valori.append({"documento": f["source"], "anno": f["year"], "kpi": nome,
                           "valore": f["value"], "fonte": "tabella" if f["table_id"] else "testo"})

    prompt = (
        "Sei un analista del credito. Ricevi valori estratti da documenti finanziari della stessa "
        "società (importi in migliaia di euro). Per ogni documento e anno:\n"
        "1. riporta i KPI ricevuti;\n"
        "2. calcola, quando hai i dati: pfn = debiti_lungo + debiti_breve - liquidita; "
        "pfn_ebitda = pfn / ebitda; crescita_ricavi = (ricavi anno / ricavi anno precedente - 1) * 100;\n"
        "3. segnala con tipo 'covenant' se pfn_ebitda calcolato supera "
        f"{SOGLIA_COVENANT};\n"
        "4. segnala con tipo 'calcolo_errato' se un dscr indicato è diverso da cfads / servizio_debito;\n"
        "5. segnala con tipo 'incoerenza_documenti' se lo stesso KPI nello stesso anno ha valori "
        "diversi (oltre lo 0,5%) in documenti diversi, indicando entrambi i valori.\n"
        "Per ogni KPI scrivi nel campo 'calcolo' la formula con i numeri usati, oppure "
        "'letto dal documento'. Non inventare valori che non puoi ricavare dai dati.\n\n"
        f"VALORI:\n{json.dumps(valori, ensure_ascii=False, indent=1)}"
    )
    risposta = llm.invoke(prompt, RisultatoCalcolo)

    segnalazioni = check_totals(tables) + [
        f"{s.documento} {s.anno or ''} [{s.tipo}]: {s.descrizione}" for s in risposta.segnalazioni
    ]
    return {
        "kpi": [k.model_dump() for k in risposta.kpi],
        "segnalazioni": segnalazioni,
    }

def review_documents(texts: list[TextModel], tables: list[TableModel], risultati: dict) -> list[str]:
    """
    l'LLM legge il testo intero (testo, tabelle) insieme ai KPI calcolati e restiutisce le criticità qualitative.
    """
    riepilogo_kpi = "\n".join(f" - {k["documento"]} {k["anno"]} {k["kpi"]}: {k["valore"]}" for k in risultati["kpi"])
    segnalazioni = []

    for source in sorted((t.source for t in texts)):
        testo = "\n".join(s for s in texts if s.source == source)
        tabelle = "\n\n".join(t.markdown for t in tables if t.source == source)
        prompt = (
            "Sei un revisore che fa un primo livello di lettura di documenti finanziari. "
            "Leggi il documento e segnala SOLO criticità concrete: affermazioni non supportate o "
            "contradette dai numeri, incorrenze tra sezioni dello stesso documento dati o allegati citati ma mancanti, passaggi ambigui."
            "Per ogniuna copia parola per parola la frase del documento. Se non trovi nulla restituisci una lista vuota."
            f"KPI calcolati dal sistema )TUTTI I DOCUMENTI:\n {riepilogo_kpi}"
            f"DOCUMENTO {source}: {testo} \n\n {tabelle}"
        )
        risposta = llm.invoke(prompt, SegnalazioneLLM)
        for s in risposta.segnalazioni:
            verificata = "" if _verifica_frase(s.frase, testo + tabelle) else "(Citazione non verificata)"
            segnalazioni.append(f"{source} [{s.tipo}]{verificata}:   \"{s.frase}\" - {s.motivo}")
        return segnalazioni

def extract_kpis(tables: list[TableModel], texts: list[TableModel]) -> dict:
    """
    raw_facts, text_fact -> map_labels -> compute_and_check -> review_documents.
    Restituisce il risultato con KPI, segnalazioni e abbinamenti
    """

    facts = raw_facts(tables) + text_facts(texts)
    etichette = sorted(f["label"] for f in facts)
    abbinamenti = map_labels(etichette)
    risultato = compute_and_check(facts,abbinamenti,tables)
    risultato["segnalazioni"] += review_documents(texts, tables,risultato)
    risultato["abbinamenti"] = abbinamenti

    return risultato

def save_archive(risultato: dict, path: Path = ARCHIVE) -> None:
    """
    Salva il risultato KPI, segnalazioni, abbinamenti in un file JSON
    """
    path.parent.mkdir(parents=True,exists_ok = True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(risultato,f, ensure_ascii=False, indent=2)


def kpi_to_nodes(risultato: dict)-> list[TextNode]:
    nodes = []

    for segnalazione in risultato["segnalazioni"]:
        metadata = Metadata(source= "Controlli automatici", type="segnalazione")
        nodes.append(TextNode(
            text = f"Segnalazione automatica: {segnalazione}",
            metadata=metadata.model_dump(exclude_none=True),
            excluded_embed_metadata_keys=["type"],
        ))

    per_documento = defaultdict(list)

    for k in risultato["kpi"]:
        per_documento[k["documento"]].append(f"{k["kpi"]} {k["anno"]}: {k["valore"]}")

    for documento, righe in per_documento.items():
        metadata = Metadata(source=documento, type="kpi")
        nodes.append(TextNode(
            text= f"Kpi calcolati dal sistema per {documento}:\n" + "\n".join(righe),
            metadata=metadata.model_dump(exclude_none=True),
            excluded_embed_metadata_keys=["type"],
        ))

    return nodes

# PIPELINE OFFLINE

def prepare_nodes() -> list[TextNode]:
    """
    Funzione che a partire dai file PDF estrae i testi e le tabelle e i kpi e li converte in nodi per l'indicizzazione. Restituisce una lista di TextNode
    """
    tables, texts = [], []
    pdfs = list_pdfs(DOCUMENTS)

    for pdf in pdfs:
        pdf_tables, pdf_texts = parsing_pdf(pdf)
        tables.extend(pdf_tables)
        texts.extend(pdf_texts)

    risultato = extract_kpis(tables, texts)
    save_archive(risultato)

    text_nodes = text_to_nodes(texts)
    table_nodes = table_to_nodes(tables)
    kpi_nodes = kpi_to_nodes(risultato)

    return text_nodes + table_nodes + kpi_nodes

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

#AGENTS


#RAGAS


#LANGSMITH

if __name__ == '__main__':

    nodes = prepare_nodes()

    vect = build_index(nodes)

    print(f"Elementi in Chroma: {client.get_collection(COLLECTION).count()}")