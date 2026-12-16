# Consegna

Ogni settimana i nostri analisti leggono centinaia di pagine tra bilanci, relazioni di revisione, memo di credito e verbali dei comitati rischio. È un lavoro prezioso ma lento, e nelle revisioni a campione emergono con regolarità omissioni, incoerenze tra sezioni dello stesso documento e passaggi ambigui che nessuno aveva notato.

Vorremmo capire se un agente AI conversazionale può diventare il primo livello di lettura di questa documentazione. L'idea è un prototipo che sappia fare tre cose:

Leggere e strutturare i documenti finanziari, estraendo i KPI rilevanti e segnalando anomalie, dati mancanti o dichiarazioni tra loro incoerenti.
Simulare scenari di rischio, mostrando come cambiano gli indicatori al variare di alcune ipotesi economiche di base.
Rispondere in modo interattivo alle domande dell'analista sulle analisi prodotte, citando i passaggi dei documenti su cui si basa e suggerendo verifiche o azioni correttive.
Sopra questo vorrei una dashboard di monitoraggio anche minimale, per vedere a colpo d'occhio le esposizioni e i punti di attenzione aperti.

Sul fronte tecnologico ci interessa un approccio basato su LLM con orchestrazione tramite LangChain e indicizzazione documentale con LlamaIndex: vogliamo valutarne la tenuta su documentazione reale prima di portarli nei mandati clienti.

Un punto importante: per ovvie ragioni di riservatezza non possiamo condividere materiale dei clienti. Genera tu un corpus di documenti fittizi ma realistici (bilanci, memo di credito, relazioni di audit) usando un LLM a tua scelta, inserendovi deliberatamente alcune criticità da far emergere. Consegnaceli insieme al codice, così possiamo replicare i test.

Non mi aspetto un sistema pronto per la produzione: mi interessa capire quanto ci si può fidare delle segnalazioni e dove invece serve sempre l'occhio dell'analista. Sii esplicito sui limiti che incontri.

# Spiegazione flusso

L'intero progetto è diviso in due fasi:

- **Fase offline**: viene eseguita una sola volta. Legge i pdf dalla cartella __documents__, separa testo e tabelle, costruisce l'indice di ricerca ed estrae i KPI con le relative segnbalazioni.

- **Fase online**: è il cuore dell'applicazione. Un Agente AI  risponde alle domande dell'analista usando l'indice e i KPI prodotti nella fase offline, citando le fonti


## Fase Offline

![offline](offline.png)

Il flusso offline è pensato per essere effettuato una volta sola su tutti i documenti PDF presenti nella cartella Documents.
Il flusso inizia dal caricamanento di tutti i PDF (__list_pdfs__) in una lista di Path. La lista viene passata a un parser (__parsing_pdf__) che tramite la libreria __Docling__ permettere di separare, per ogni singolo documento PDF, la parte testuale dalle tabelle, restituendo una tupla di liste di oggetti una per __Tabelle__ e una per __Testo__.

Dal Parser il flusso si ramifica in due rami:

1. **text_to_nodes**: la lista dei testi recuparata dal parser, viene raggruppata per sezione e sorgente e per ogniuna di queste coppie viene preparata una lista di nod formata da metadata e testi. Tramite l'utilizzo del __SentenceSplitter__ di __llman_index__, i nodi vengono spezzettati in __chunk__ e restituiti in una lista di __TextNode__

2. **table_to_nodes**: le tabelle, invece vengono trattate diversamente rispetto ai testi, in quanto non è una buona pratica separarli perché comporterebbe una perdita di contesto dell'intera tabella; è questo il motivo per cui il metodo __table_to_node__ riceve una lista di __TableModel__ e, per ogni tabella prepara un nodo formato dalla tabella in formato markdown con i sui metadata. Il metodo restituisce la lista dei nodi.



## Fase Online