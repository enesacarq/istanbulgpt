# Bu dosyada vektörleştiirliş chunkları saklayacağımız ve birbirine en yakın vektörleri bulması için gerekli yazılımlar burada.
from pathlib import Path

import chromadb

from .interfaces import VectorStore
from .models import Chunk, RetrievedChunk

_ADD_BATCH = 500      # chromaya gönderilecek ve değişmeyecek grup sayısı 500 er 500 er gidecek kayıtlar.


class ChromaStore(VectorStore):                                       # vectorstore kalıbına uyup gerekli soyu sınıfları kurmak zorunda .
    def __init__(self, persist_dir: Path, collection_name: str):      # persist_dir: verileri hangi yoldaki klasöre kaydedek, collection_name ise vd deki koleksiyonun adı  belgeler,istanbuldoc gibi.
        client = chromadb.PersistentClient(path=str(persist_dir))     # chromaya bağlanan istemciyi oluşturuyor . Persistent sayesinde diskte saklanıyor. program kapanıp açılsa da durur.
        self._col = client.get_or_create_collection(                  # istemciden koleksiyonu istiyor. varsa aç yoksa oluştur. ilk çalıştırmada oluştuuryor diğerlerinde açıyor.   
            name=collection_name, metadata={"hnsw:space": "cosine"}   # Hangi koleksiyonu açacağını söylüyor.
        )                                                             # yapılandırma ayarları hangi arama yönetmini kullanacağını bizimki hnswdir.en yakın komşu algoritmasına yakındır .
                                                                      # space değeri mesade benzerlik ölçütü, cosinüs benzerliği kullanılacak. 

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:  # chunkları ve vektörleri chromaya kaydeden metot. 1.chunkın vektörü 1. sırada olmalı. ->None ise bu metot sadece kaydediyor demek.
        for i in range(0, len(chunks), _ADD_BATCH):                             # batch sayısı kadar atlıyor her seferinde
            part = slice(i, i + _ADD_BATCH)                                     # dilim nesnesi oluştuuryor yani bir "dilim" (slice) tanımı üretir, henüz hiçbir veriyi kesmez, sadece "şu aralığı al" tarifini hazırlar.
            self._col.add(                                                      # chromanın koleksiyonuna ekleme yapıyoruz
                ids=[c.id for c in chunks[part]],                               # burada da id ,metin,metadata ve vektörler eklenir.
                documents=[c.text for c in chunks[part]],
                metadatas=[c.metadata for c in chunks[part]],
                embeddings=embeddings[part],
            )
                    
    def search(self, embedding: list[float], top_k: int) -> list[RetrievedChunk]:   # soru vektörünü alıyor,en yakın top_k tane sonucu getiriyor.sonuç RetrievedChunk nesnelerinin listesi oluyor.
        res = self._col.query(query_embeddings=[embedding], n_results=top_k)        # ChromaDB koleksiyonuna sorgu (arama) gönderir ve en yakın top_k sonucu getirir.
        results = []
        for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            results.append(
                RetrievedChunk(                                                     # top_k sonuç result listesine retrievedchunk data nesnesine çevirilerek listeye ekleniyor.
                    text=text,
                    source=meta["source"],
                    page=int(meta["page"]),
                    score=1.0 - float(dist),                                        # score hesaplanıyor cosinedir bu.
                )
            )
        return results

    def has_document(self, doc_id: str) -> bool:                                   # Kullanım amacı, aynı PDF i iki kere indekslememek. Eklemeden önce has_document("istanbul") diye soruyorsun, True gelirse tekrar eklemiyorsun.
        return len(self._col.get(where={"doc_id": doc_id}, limit=1)["ids"]) > 0    # documen isiminden arıyor chromaya bu idliyi kayıtlardan 1 tane bulsam yeter sonra "ids" listesini alıyor(chromanın dönen sözlükteki idler ) bunun uzunluğu 0 dan büyükse böyle bir belge vardır. 

    def list_sources(self) -> list[str]:                                           # Kullanım amacı, şu an indekste hangi kitaplar var diye göstermek.
        metas = self._col.get(include=["metadatas"])["metadatas"]                  # chromaya bütün kayıtların sadece metadatalarını istiyoruz (gereksiz veri çekmemek için). alfabetik sıraya göre(sorted) her metadatanın içinden soruce alıyor m kümesine koyuyor. 
        return sorted({m["source"] for m in metas})                                # tekrar eden elemanı eler çünkü kümedir {küme} liste olsaydı tekrar olurdu [liste] .
 

    def delete_document(self, doc_id: str) -> None:                                # Kullanım amacı, bir belgeyi indeksten tamamen kaldırmak. belirtilen doc_id li büütn kayıtları sil diyor tüm chunklar siliniyor. Hard Delete
        self._col.delete(where={"doc_id": doc_id})
