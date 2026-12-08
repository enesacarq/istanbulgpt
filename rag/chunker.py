# Bu dosya chunklamayı yapıyor tüm detalarıyla birlikte.

from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from tokenizers import Tokenizer

from .interfaces import Chunker
from .models import Chunk, PageText


class TokenCounter:                                                            # Chun için token sayısı gerekli. Token sayma sınıfında tokenizer kullanırız embedding modelinin bir tokenizer dosyası var .
#                                                                              # Aslında bir sözlük gibi, kurallar listesi gibi düşünülebilir. Textleri tokenlera bölüyor yani.Ve sözlükte belirlenen sayılaraa dönüştürüyor ıd ye
    def __init__(self, tokenizer_name: str):
        if Path(tokenizer_name).exists():                                      # tokenizerin yolu doğru mu var mı böle bir yol var ise o dosyayı al. yok ise pretrained ile internetten indirir.
            self._tokenizer = Tokenizer.from_file(tokenizer_name) 
        else:
            self._tokenizer = Tokenizer.from_pretrained(tokenizer_name)

    def __call__(self, text: str) -> int:                                      # indirilen tokenizere bakılarak token bölme ve token sayısı ve idleri verilir.özel tokenı kapalı tuttuk.
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)


class ApproxTokenCounter:                                                      # Approx (yaklaşık) token sayma sınıfı tokenizer.json olmadan internet olmadanda tokenizer çalışır.
#                                                                              # İngilizce de ortlama 4 harf bir oken olduğu için texti direk 4 e bölüyoruz. parçalama yapmaz sadece tüm text karakter sayısını 4 eböler.
    def __call__(self, text: str) -> int:                                      # En azda 1 olması için max kullandık.
        return max(1, len(text) // 4)


class RecursiveTokenChunker(Chunker):

    SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]         # ayırıcı değerleri sırasıyla koyuyoruz. Paragraf,alt satır, nokta,virgül, soru işareti diye gidiyor en son boş string yani direk bulduğu yerden bölünüoyr.

    def __init__(self, token_counter, chunk_size: int, chunk_overlap: int):
        self._splitter = RecursiveCharacterTextSplitter(                       # asıl parçalama (chunk) işleminin ayarlarını yapan hazır method. nesne oluşturduğun an bu oluşur.
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=token_counter,                                     # normalde uzzunluk karakterle ölçülür fakat burada biz bunu token sayısı yapıyoruz.Yukarıdaki sınıfları burada dahile diyoruz.
            separators=self.SEPARATORS,
        )

    def split(self, pages: list[PageText]) -> list[Chunk]:                    # parçalama işlemini asıl yapan budur.
        chunks: list[Chunk] = []
        for page in pages:
            for i, text in enumerate(self._splitter.split_text(page.text)):   # _splitter ayarlarına bakarak split_text ile böler. Tek tek sayfa sayfa inceler  
                chunks.append(
                    Chunk(                                                    # chunk adındaki models de sınıfımız vardı. Onun nesnelerini oluşturuyrouz dataclasstı hatta.                                                                                                                                     
                        id=f"{page.doc_id}-p{page.page}-c{i}",                # Chunk bilglerini id olarak tutuyoruz.Hangi dosya ve sayfa ve kaçıncı chunk olduğu.
                        text=text,                                            # bu nesnelerde değerleri tutyoruz ve listede tutuluyor.doc_id genelde dosyanın adıdr.source ise adıve uzantısı. 
                        metadata={                                            
                            "doc_id": page.doc_id,
                            "source": page.source,
                            "page": page.page,
                        },
                    )
                )
        return chunks