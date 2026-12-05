# region 
# interfaces dosyası aslında iki kodun buluştuğu yer yani sıradan kullanıcı arayüzü değil
# programlama arayüzüdür yani sözleşme olarak düşünebiliriz. Bunlarda aslında kalıp gibidir.
# davranışın kalıbıdır. Models te duraklar vardı o durakta çalışan işçilerin iş tanımıdır. Bu şekil örneklerle hafızamızdaki kalıcılık artar.
# 
# ABC, Abstract Base Class demek. “Soyut sınıf” gerçek iş yapmaz,
# sadece ne yapılması gerektiğini tarif eder. Bundan direk nesne üretilmez. Şablondur
# @abstractmethod soyut method ise bunu doldurmak zorundasın .Soyut methodun gerçeğini sen yazman lazım.
# interfacede soyut classlar ve methodlar kurarken türleirnide yazarız.Method da -> ile return edecek değeri : ... şeklinde yaparız.
# endregion


from abc import ABC, abstractmethod
from typing import BinaryIO, Iterator

from .models import Chunk, PageText, RetrievedChunk

                                                                                    
class DocumentLoader(ABC):
    @abstractmethod
    def load(self, stream: BinaryIO, doc_id: str, source: str) -> list[PageText]: ... # belge yükleme interfacesi stream: byteların aktığı yer,doc_id: belge kimliği,source:kaynak adı dosyanın adı


                                                                                  
class Chunker(ABC):
    @abstractmethod
    def split(self, pages: list[PageText]) -> list[Chunk]: ...  # parça yapma interfacesi pages: sayfaların listesi, split: sayfaları parçalara böler

                                                                                   
class Embedder(ABC):
                                                                                   
    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...  # belge vektörleme methodu texts: parça yazılarının listesi, dönüş: her yazı için sayı listesi

                                                                                     
    @abstractmethod
    def embed_query(self, text: str) -> list[float]: ...  # soru vektörleme methodu text: tek soru yazısı, dönüş: sorunun sayı listesi

                                                                                     
                                                                                    
class VectorStore(ABC):
                                                                                    
    @abstractmethod
    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None: ...  # ekleme methodu chunks: saklanacak parçalar, embeddings: parçaların vektörleri

                                                                                   
    @abstractmethod
    def search(self, embedding: list[float], top_k: int) -> list[RetrievedChunk]: ...   # arama methodu embedding: sorunun vektörü, top_k: kaç sonuç getirilsin, dönüş: bulunan parçalar

                                                                                    
    @abstractmethod
    def has_document(self, doc_id: str) -> bool: ...   # belge var mı methodu doc_id: belge kimliği, dönüş: varsa True yoksa False

                                                                                   
    @abstractmethod
    def list_sources(self) -> list[str]: ...   # kaynak listeleme methodu dönüş: depodaki belge adlarının listesi

                                                                                    
    @abstractmethod
    def delete_document(self, doc_id: str) -> None: ...  # belge silme methodu doc_id: silinecek belgenin kimliği

                                                                                   
class LLMClient(ABC):
    @abstractmethod
    def stream(self, messages: list[dict]) -> Iterator[str]: ...   # llm cevap interfacesi messages: konuşma geçmişi, dönüş: cevabın parça parça akan yazıları

                                                                                    
class Reranker(ABC):
    """İleride eklenecek. Şimdilik pipeline'da None olarak bırakıldı."""

    @abstractmethod
    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]: ...  # yeniden sıralama interfacesi query: soru, candidates: bulunan aday parçalar, dönüş: yeniden sıralanmış parçalar