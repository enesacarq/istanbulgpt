# Bu dosya chunklanmış metinleri vektöre çevirmek içindir. Yani modelin anlayacağı sayı listesine dönüştürür.

import ollama

from .interfaces import Embedder


class OllamaEmbedder(Embedder):                                         # Embedder kalıpına uyacak olan bir embedding clası
    def __init__(self, host: str, model: str, batch_size: int = 32):    # host ollamanın adresidir model ise embedding modeli, batch size bir seferde kaç metin gidecekse odur deafult 32 dir.
        self._client = ollama.Client(host=host)                         # ollama istek atar yani kısaca bu init methodu ollamayla alakalı ayarlarımızıdr.
        self._model = model
        self._batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:   # bu method veköre çevirir belgeleri
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):                # 32şer şekilde atlıyor yani batch_size kaçsa
            batch = texts[i : i + self._batch_size]                     # ilk 32 metin batchi (grup)u son partide 32 kalmadıysa da kalan kadarını verir.
            response = self._client.embed(model=self._model, input=batch)   # asıl iş burada response (cevap) tır. İstek atıp ollamayla vektörleştirme yapılıyor. her seferinde istek atılıp 32 metinlik vektörleştiriliyor. 
            vectors.extend(response["embeddings"])                      # vectorse ekleniyor sözlük cevap yani vektörleştirilmiş metinler. append verdiğin şeyi tek bir eleman olarak olduğu gibi ekler, extend verdiğin listeyi açıp içindeki elemanları tek tek ekler. Her chunk bir vektör listesidir.
        return vectors

    def embed_query(self, text: str) -> list[float]:                                   # aynı işlemi soru için yapıyoruz.
        return self._client.embed(model=self._model, input=text)["embeddings"][0]      # ilk ve tek vektörü alırız. 
