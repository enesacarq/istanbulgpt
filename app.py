# Bu dosya: RAG uygulamasının arayüzünü çalıştıran ana dosya
# Kullanıcı PDF yükler, soru sorar, cevabı ve kaynakları burada görür

# Streamlit kütüphanesini st adıyla alıyoruz
import streamlit as st

# Önceki oluşturduğumuz dosyalardaki sınıfları buraya alıyoruz
# Arayüz, arkadaki sisteme bu importlar ile bağlanıyor
from rag.chunker import RecursiveTokenChunker, TokenCounter    # rag/chunker.py dosyasından, metni parçalayanlar
from rag.config import Settings                                # rag/config.py dosyasından, tüm ayarları tutan sınıf
from rag.embedder import OllamaEmbedder                        # rag/embedder.py dosyasından, metni vektöre çeviren
from rag.llm import OllamaLLM                                  # rag/llm.py dosyasından, cevap üreten
from rag.pdf_loader import PyPdfLoader                         # rag/pdf_loader.py dosyasından, PDF okuyan
from rag.pipeline import RAGPipeline                           # rag/pipeline.py dosyasından, hepsini birleştiren ana akış
from rag.vector_store import ChromaStore                       # rag/vector_store.py dosyasından, vektörleri saklayan

# Dosya yollarını işletim sisteminden bağımsız yönetmek için
from pathlib import Path



# İcon ayarları
# __file__: bu dosyanın yolu, örn: istanbulgpt/app.py
# .parent: bir üst klasör, örn: istanbulgpt/
# / "assets": o klasörün içindeki assets klasörü . assets klasörü, app.py ile aynı yerde olmalı
ASSETS = Path(__file__).parent / "assets"

# Tek ikon, her yerde aynı dosya
ICON_PATH = ASSETS / "icon_tea_saucer_1024.png"

# Dosya varsa yolunu al, yoksa None olsun
# None olursa if LOGO: kontrolü sayesinde sayfa çökmez
if ICON_PATH.exists():
    ICON = str(ICON_PATH)                                      # Varsa yolunu string yap, ICON içine koy
else: 
    ICON = None                                                # Yoksa ICON içine None koy

FAVICON = ICON                                                 # Tarayıcı sekmesi ikonu büyü harf yapma nedenim değişmemesi gerektiğindendir.
LOGO = ICON                                                    # Sol menü, ana başlık ve sohbet avatarı için kendi ikonun
AVATAR = ICON                                                  # sohbet avatarı için 

# Dosyanın gerçek boyutu değişmez, sadece ekrandaki görünüm değişir
SIDEBAR_ICON_WIDTH = 100                                       # Sol menüdeki ikon boyutu piksel olarak
HERO_ICON_WIDTH = 120                                          # Ana başlıktaki ikon boyutu piksel olarak




# Bu fonksiyon ağır işi bir kere yapıp sonucu saklar
# Streamlit her etkileşimde dosyayı baştan çalıştırır, cache olmasa her soruda pipeline yeniden kurulurdu
@st.cache_resource(show_spinner="Sistem hazırlanıyor...")      # İlk kurulumda ekranda bu yazı döner
def build_pipeline() -> RAGPipeline:                           # -> RAGPipeline: Bu fonksiyonun ne döndürdüğünü söyler
    # Composition root: Tüm bağımlılıklar burada bağlanır. Main gibi düşün. ona gerek kalmaz.
    # Yani tüm nesneler burada kurulur, başka yerde tek tek kurulmaz
    
    # s = Settings() demek, rag/config.py dosyasındaki varsayılan ayarlarla dolu bir nesne oluştur demek
    # Bundan sonraki tüm nesneler bu s nesnesinden beslenecek
    s = Settings()

    # RAGPipeline nesnesini oluşturup döndürüyoruz
    # Pipeline kendisi parça yaratmıyor, parçaları dışarıdan alıyor
    return RAGPipeline(
        # Bu dosyadaki s nesnesi ayar istemiyor, rag/pdf_loader.py dosyasındaki PyPdfLoader sınıfından boş nesne kuruyor
        # Çünkü PDF okuyucunun ayarlanacak bir şeyi yok, işi sabit
        loader=PyPdfLoader(),

        # Bu dosyadaki s nesnesi, rag/chunker.py dosyasındaki 2 sınıfı üst üste kuruyor
        # Önce içteki kurulur: TokenCounter(s.tokenizer_name)
        # TokenCounter: Hangi tokenizer dosyasıyla token sayılacak, s.tokenizer_name
        # Sonra dıştaki kurulur: RecursiveTokenChunker(önceki nesne, s.chunk_size, s.chunk_overlap)
        # s.chunk_size: Her parça kaç token
        # s.chunk_overlap: Parçalar ne kadar çakışacak
        chunker=RecursiveTokenChunker(TokenCounter(s.tokenizer_name), s.chunk_size, s.chunk_overlap),

        # Bu dosyadaki s nesnesi, rag/embedder.py dosyasındaki OllamaEmbedder sınıfından nesne kuruyor
        # İçine 3 ayar veriyor
        # s.ollama_host: Ollama nerede çalışıyor
        # s.embed_model: Hangi embedding modeli
        # s.embed_batch_size: Kaçar kaçar gönderilecek
        embedder=OllamaEmbedder(s.ollama_host, s.embed_model, s.embed_batch_size),

        # Bu dosyadaki s nesnesi, rag/vector_store.py dosyasındaki ChromaStore sınıfından nesne kuruyor
        # İçine 2 ayar veriyor
        # s.chroma_dir: Veriler nereye kaydedilecek, ./chroma_db
        # s.collection_name: Hangi koleksiyona yazılacak, seyahatname_bge_m3
        store=ChromaStore(s.chroma_dir, s.collection_name),

        # Bu dosyadaki s nesnesi, rag/llm.py dosyasındaki OllamaLLM sınıfından nesne kuruyor
        # İçine 5 ayar veriyor
        # s.ollama_host: Aynı Ollama adresi, embedder ile aynı s den geliyor
        # s.llm_model: Hangi cevap modeli
        # s.llm_temperature: Ne kadar yaratıcı
        # s.llm_num_ctx: Toplam token bütçesi
        # s.llm_think: Düşünme modu açık mı
        llm=OllamaLLM(s.ollama_host, s.llm_model, s.llm_temperature, s.llm_num_ctx, s.llm_think),

        # Bu dosyadaki s nesnesi, Pipeline ın kendisine de ayar veriyor
        # Embedder içinde de var, burada da var, ikisi aynı s den geldiği için çakışma olmuyor
        # Embedder: Tek tek vektöre çevirmeyi bilir
        # Pipeline: İndekslerken kaçlı gruplar halinde göndereceğini bilir
        embed_batch_size=s.embed_batch_size,
    )

# Sol menüyü çizen fonksiyon, sonunda seçilen top-k değerini döndürür
def render_sidebar(pipeline: RAGPipeline, default_top_k: int) -> int:
    # pipeline: Yukarıda kurulan hazır sistem
    # default_top_k: Slider başlangıç değeri 
    with st.sidebar:                                                                              # Bundan sonraki her şey sol menüye gider
        st.header("Doküman Yükle")                                                                # Sol menüye başlık yaz
        files = st.file_uploader("PDF seçin", type="pdf", accept_multiple_files=True)             # PDF seçme kutusu, sadece pdf, birden fazla seçilebilir
        if st.button("İndeksle", disabled=not files):                                             # Butona basıldıysa çalış, dosya yoksa buton pasif olsun
            for f in files:                                                                       # Seçilen her PDF için tek tek
                bar = st.progress(0.0, text=f.name)                                               # İlerleme çubuğu oluştur, başına dosya adını yaz
                n = pipeline.ingest(f, f.name, lambda p, msg, b=bar: b.progress(p, text=msg))     # PDF yi işle, ilerledikçe barı güncelle, n: eklenen chunk sayısı
                bar.empty()                                                                       # İş bitince çubuğu kaldır
                st.success(f"{f.name}: {n} chunk eklendi" if n else f"{f.name}: zaten indeksli")  # n varsa eklendi yaz, 0 ise zaten var yaz

        st.subheader("İndekslenen kitaplar")                                                      # Alt başlık yaz
        for src in pipeline.list_sources():                                                       # İndeksli kaynakları tek tek al
            st.write(f"• {src}")                                                                  # Her kaynağı madde olarak yaz

        st.divider()                                                                              # İnce bir ayraç çizgisi koy
        return st.slider("Getirilecek chunk sayısı (top-k)", 1, 10, default_top_k)                # Kaydırıcı çiz, 1 ile 10 arası, seçilen değeri döndür

# Kaynakları tıklayınca açılan kutuda gösteren fonksiyon
def render_sources(sources) -> None:                                                  # sources: Gösterilecek chunk listesi, None: Ekrana çizer, değer döndürmez
    with st.expander("Kaynaklar"):                                                    # Tıklayınca açılan kutu oluştur
        for c in sources:                                                             # Her kaynak chunk için
            st.markdown(f"**{c.source}** — s.{c.page} — benzerlik: `{c.score:.3f}`")  # Dosya adı, sayfa no, benzerlik skorunu 3 basamakla yaz
            st.caption(c.text)                                                        # Chunk metnini küçük gri yazıyla göster

# Sayfanın ana akışı
def main() -> None:                                                                   # None: Değer döndürmez, sadece ekranı çizer
    st.set_page_config(page_title="Seyyahların Gözünden İstanbul", page_icon="assets\icon_tea_saucer_1024.png")      # Tarayıcı sekmesi başlığı ve ikonu, en başta çağrılmalı
    st.title("Seyyahların Gözünden İstanbul")                                         # Sayfanın en üstüne büyük başlık yaz
    pipeline = build_pipeline()                                                       # Yukarıda kurulan pipeline ı al, cache sayesinde varsa hazır olanı gelir
    top_k = render_sidebar(pipeline, Settings().top_k)                                # Yeni bir geçici Settings nesnesi kurup sadece top_k alanını okuyor, 5

    history = st.session_state.setdefault("history", [])                              # Sohbet geçmişini al, yoksa boş liste oluşturup sakla, rerun da silinmez
    for msg in history:                                                               # Geçmişteki her mesaj için
        with st.chat_message(msg["role"]):                                            # role neyse ona uygun baloncuk aç, user veya assistant
            st.markdown(msg["content"])                                               # Mesaj metnini baloncuğa yaz
            if msg.get("sources"):                                                    # Bu mesajın kaynağı varsa Kaynakları da altına ekle
                render_sources(msg["sources"])                                       

    question = st.chat_input("Sorunuzu yazın...")                                     # Altta soru yazma kutusu çiz, yazılanı al
    if not question:                                                                  # Henüz soru yazılmadıysa
        return                                                                     
    if not pipeline.list_sources():                                                   # Hiç PDF indekslenmemişse
        st.warning("Önce soldan en az bir PDF yükleyip indeksleyin.")                 # Uyarı kutusu göster
        return                                                                        

    history.append({"role": "user", "content": question})                             # Soruyu geçmişe ekle
    with st.chat_message("user"):                                                     # Kullanıcı baloncuğu aç
        st.markdown(question)                                                         # Soruyu ekrana yaz

    with st.chat_message("assistant"):                                                # Asistan baloncuğu aç
        contexts = pipeline.retrieve(question, top_k)                                 # Soruya en yakın top-k chunk ı getir
        answer = st.write_stream(pipeline.stream_answer(question, contexts))          # Cevabı parça parça ekrana bas, bitince tam cevabı answer a koy
        render_sources(contexts)                                                      # Kullanılan kaynakları cevabın altına ekle
    history.append({"role": "assistant", "content": answer, "sources": contexts})     # Cevabı ve kaynakları geçmişe ekle

if __name__ == "__main__":                                                            # Dosya doğrudan çalıştırıldıysa, başka yerden import edilmediyse
    main()                                                                            # Ana akışı başlat