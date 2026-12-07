# region
# Bu dosyadaki tek iş : pypdf ile PDF i sayfa sayfa okumak
# BinaryIO aslında belgenin işlenmesidir. Belgenin aktığı yerdir ,musluk gibi.
# re metin kütüphanesidir.
# interfacesden ve models dosyamızdan sınıfları çağırıyoruz.
# Ana hareket için DocumentLoader interfaceden çağırdık sayfa verilerini tutmak içind modensden PageText çağırdık.
# def loda ise soyut methottu
# endregion
import re
from typing import BinaryIO

from pypdf import PdfReader

from .interfaces import DocumentLoader
from .models import PageText

                                                
class PyPdfLoader(DocumentLoader):
    """pypdf ile sayfa sayfa metin çıkarır. İleride PyMuPDFLoader aynı arayüzle eklenebilir."""

    def load(self, stream: BinaryIO, doc_id: str, source: str) -> list[PageText]:
        reader = PdfReader(stream)                                 # ham byte akışını açıp sayfaları olan PDF haline getiriyor.Okumaya hazır ediyor.
        pages: list[PageText] = []                                 # Boş liste açıp içine pagetext koyacağız.
        for number, page in enumerate(reader.pages, start=1):      # her sayfaya numara veriliyor. ilk sayfaya 1
            text = self._clean(page.extract_text() or "")          # sayfadan metni çıkarır boş veya resim var ise okunmuyorsa boş metin kullanır. page.extract_text() ile ham yazı alınıyor ve _clean ile temizlenip konuluyor.
            if text:                                               # sadece metin olan için kayıt yapılır. Dolayısyla boş için else demeye gerek yok zaten sayfa numarası var fakat boş metin. Boş metin 0 olduğu için hareket etmez if kuralına göre.
                pages.append(PageText(doc_id=doc_id, source=source, page=number, text=text))   #dolu olan pdf deki sayfalar kimliğiyle ve sayfa numarasıyla birlikte kaydediliyor.
        return pages          

    @staticmethod                                     # @staticmethod self kullanmayan yardımcı method nesneyle bir alakası yok direk sınıf içinden işini hallediyor.
    def _clean(text: str) -> str:                     # zaten _ ile başlıyo clean . Bu aslında iç kullanım anlamına gelir.
        text = re.sub(r"-\n(?=\w)", "", text)         # satır sonu tire birleştirme eksşk kelimeyi bireştir ist-\n anbul istanbul yapar.
        text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)  # tek satır sonlarını boşluğa çevir enterı space çevirmek gibi cümleleri enterlı değil sspaceli hale getiriyor. sonuçta pc \n da karakteer olarak sayıyor bunu çıkarmak için.Ama sadece alt satıra geçmek için paragraf ayrımında yapmaz.
        text = re.sub(r"[ \t]+", " ", text)           # art arda gelen boşluk ve tabları tek boşluğa indiriyor.
        return text.strip()                           # texti return ediyor fakat pdfdeki sayfların başında ve sonunda büyük boşluklar oluyor. Bunu siliyor boşlukları bu sayede sayfa boş ise de bunun sayesinde anlaşılıyor.
