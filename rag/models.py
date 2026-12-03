# region 
#  yazılımın ana kod modelleri yani kalıpları, ana hatları üçe ayrılmış durumda.
# modele eklediğimiz sınıflar aslında veriy tutan ana  duraklardır.
# Yani araba değil arabanın yük aldığı duraktır.
# burada yüklenenn pdfleri okurken pdf sayfaları tutuluyor. 
# gelen sayfalar chunklara bölünüyor o chunklar tutuluyor. daha sonra vektörleştiriliyor.
# Vektörleştirlen query ile vektördb de cosinus benzerliğinden en uygun olanı alıyor. 
# Bu alakalı chunk tutuluyor burda da bir veri tutma var. Dolayısıyla 3 adet model var.
# endregion  

from dataclasses import dataclass, field

# @dataclass sadece veri tutmak için sınıf oluşturuyorsak ekstra 
# fonksiyon tanımlamadan değerleri girmemizi sağlar

@dataclass(frozen=True)
class PageText:
    doc_id: str
    source: str
    page: int  # 1 tabanlı
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    source: str
    page: int
    score: float  # cosine benzerliği (1- mesafe)
