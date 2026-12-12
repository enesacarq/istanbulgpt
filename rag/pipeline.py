# Bu dosyanın yaptığı iş tüm diğer dosyaları sırasıyla çağırıp iş yaptırkamtır .Bir zincir ,boru hattıdır.

import hashlib
from io import BytesIO                             #Bellekte çalışan, dosya gibi davranan binary akış
from typing import BinaryIO, Callable, Iterator    #BinaryIO: Binary modda açılmış dosya tipi. Callable: Çağrılabilir şey, yani fonksiyon. Iterator: Teker teker üreten yapı.

from .interfaces import Chunker, DocumentLoader, Embedder, LLMClient, Reranker, VectorStore
from .models import RetrievedChunk

SYSTEM_PROMPT = (
    "You are a research assistant answering questions about Istanbul based on "               # Sen İstanbul hakkında, seyahatnamelere dayanarak cevap veren bir araştırma asistanısın.
    "historical travel books (seyahatnameler). Answer ONLY using the provided context. "      # Sadece verilen bağlamı kullan. Dış bilgi, genel kültür, tahmin yok.
    "If the context does not contain the answer, say you could not find it in the documents. "# Belgede yoksa uydurma, bulamadım de. Buna halüsinasyonu engelleme kuralı denir.
    "Answer in the same language as the question. "                                           # Soru Türkçe ise cevap Türkçe, İngilizce ise İngilizce.  
    "Cite sources like [Source: file, p.X] after the relevant statements."                    # Her bilginin sonuna [Source: dosya, s.X] şeklinde kaynak ekle.
)


class RAGPipeline:
    def __init__(
        self,
        loader: DocumentLoader,
        chunker: Chunker,
        embedder: Embedder,                    #Bunların ne oldukları diğer dosyalarda bellidir.
        store: VectorStore,
        llm: LLMClient,
        embed_batch_size: int = 32,
        reranker: Reranker | None = None,
    ):
        self._loader = loader 
        self._chunker = chunker
        self._embedder = embedder
        self._store = store
        self._llm = llm
        self._batch = embed_batch_size         # Vektöre çevirirken kaç parçanın tek seferde gönderileceğidir
        self._reranker = reranker

    # ---------- Ingestion ---------PDF i sisteme indeksleyen kısımdır.
    def ingest(
        self,
        file: BinaryIO,
        filename: str,
        on_progress: Callable[[float, str], None] | None = None,     # işlem sırasında ilerleme durumunu bildiren bir callback fonksiyonudur yani ne kadarının indekslendiğini söyler None de olabilir. 
    ) -> int:
        
        data = file.read()                                           # PDF dosyasının içeriği okunarak belleğe alınır.
        doc_id = hashlib.sha256(data).hexdigest()[:12]               # PDF'in içeriğinden benzersiz bir kimlik oluşturulur. 256 tane değer hesaplar biz ilk 12 karakteri alıyoruz.hexadecimal türünde. Yani Pdflere zor bir id üretiyoruz.
        if self._store.has_document(doc_id):                         # PDF'in daha önce veritabanına eklenip eklenmediği kontrol edilir.
            return 0                                                 # Doküman zaten sistemde varsa fonksiyon burada sonlandırılır.

        report = on_progress or (lambda *_: None)                    # İlerleme bildirim fonksiyonu oluşturulur. Kullanıcı callback göndermemişse hata oluşmaması için boş bir fonksiyon kullanılır. 
        report(0.0, "PDF okunuyor...")                               # İlerleme bildirimi gönderilir. report fonksiyonu on_progressin ismini aldı.
        pages = self._loader.load(BytesIO(data), doc_id, filename)   # pdf sayfalara dönüştürülüyor.
        report(0.0, "Chunk'lara bölünüyor...")                       # Kullanıcıya PDF'in Chunk'lara bölünme aşamasına geçildiği bildirilir.
        chunks = self._chunker.split(pages)                          # chunk işlemi

        embeddings: list[list[float]] = []                           # Chunk'ların sayısal vektör karşılıklarını tutacak boş bir liste oluşturulur.
        for i in range(0, len(chunks), self._batch):                 # Chunk'lar belirlenen batch boyutuna göre gruplandırılarak sırayla işlenir.batch tek seferde yaptığı atladığı iş
            embeddings.extend(
                self._embedder.embed_documents([c.text for c in chunks[i : i + self._batch]])      # İlgili batch içerisindeki Chunk metinleri embedding modeline gönderilir ve sayısal vektörlere dönüştürülür.
            )
            report(len(embeddings) / len(chunks), f"Embedding: {len(embeddings)}/{len(chunks)}")   # Kaç Chunk'ın embedding işleminin tamamlandığı hesaplanır ve kullanıcıya bildirilir.

        self._store.add(chunks, embeddings)                          # Chunk'lar ve bunlara karşılık gelen embedding vektörleri veri deposuna kaydedilir
        return len(chunks)                                           # İndekslenen toplam Chunk sayısı döndürülür.


    # ---------- Retrieval & Generation ---------- (Bilgi Getirme ve Cevap Üretme)
    def retrieve(self, question: str, top_k: int) -> list[RetrievedChunk]:                    # Kullanıcının sorusuna en uygun top_k chunkı veritabanından getiren fonksiyondur.
        query_vec = self._embedder.embed_query(question)                                      # Kulanıcı sorgusu ,sorusunu vektöre çeviriyoruz.
        if self._reranker:  
            candidates = self._store.search(query_vec, top_k * 4)                             # top_knın 4 katı fazla çağırdık ki doğruluk artsın. Reranker bunları sıralasın .
            return self._reranker.rerank(question, candidates)[:top_k]                        # reranker sıralıyor, biz de ilk top_k tanesini alıyoruz [:top_k] dilimleme demek
        return self._store.search(query_vec, top_k)                                           # reranker yoksa direk chromadan gelen top_k tanesini veriyoruz

    def stream_answer(self, question: str, contexts: list[RetrievedChunk]) -> Iterator[str]:  # Soru ve chunklar birlikte verilir ve cevap alınır. parça parça cevapları verir .contexts = bulunan ilgili chunk'lar 
        context_text = "\n\n".join(                                                           # bulunan chunkları birleştiriyoruz, aralarına boş satır koyuyoruz ki birbirine yapışmasın
            f"[Source: {c.source}, p.{c.page}]\n{c.text}" for c in contexts                   # her chunkın başına kaynağını yazıyoruz, llm de kaynak göstersin diye
    
        )
        messages = [                                                                          # llm ile sohbetin tamamı, llm'in hafızası yok o yüzden her seferinde hepsini veriyoruz
            {"role": "system", "content": SYSTEM_PROMPT},                                     # system en başta bir kere yazılan talimat
            {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {question}"},   # Bulunan Chunk'lar ve kullanıcının sorusu aynı mesaj içerisinde LLM'e gönderilir.
        ]
        yield from self._llm.stream(messages)                                                 # Hazırlanan mesajlar LLM'e gönderilir ve oluşturulan cevap parça parça dışarı aktarılır.

    def list_sources(self) -> list[str]:                                                      # Sisteme yüklenmiş PDF veya diğer kaynak dosyaların isimlerini listeleyen fonksiyondur. indekste hangi kitaplar var diye soran yer
        return self._store.list_sources()                                                     # direk chromaya sorup listeyi veriyoruz
