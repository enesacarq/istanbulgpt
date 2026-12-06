# region 
# config dosyası bütün ayarların toplandığı tek yerdir
# kodun içine dağılmış magic number olmasın diye ayarlar burada tutulur. Tek dosyadan yönetilir.
# Settings dataclass'tır, Settings() yazarsak varsayılanlarla gelir, Settings(top_k=8) yazarsak sadece o değişir.
# frozen=True olduğu için ayarlar sonradan değişemez, program çalışırken bozulmaz.
# ollama_host, llm_model, embed_model: hangi modelin, nerede çalışacağını söyler.
# temperature düşük tutuldu çünkü RAG'de modelin uydurmasını değil, kaynağa sadık kalmasını istiyoruz.
# chunk_size=512, overlap=64: parçalar 64 token ortak taşır, cümle sınırda bölünse bile bağlam kaybolmaz.
# top_k=5: her soruda 5 parça getirilir. chroma_dir: vektörlerin saklandığı klasördür.
# endregion


from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    # Ollama
    ollama_host: str = "http://localhost:11434"
    llm_model: str = "qwen3:4b"
    embed_model: str = "bge-m3"
    llm_temperature: float = 0.2      #ölçekleme değeri  0.0-0.3 arası doğruluk istenen işler rag,kod,ans-qes vb. 0.4-0.7 arası dengeli işler günlük asistan ,e posta yazma vb. chatgpt varsayılan 0.7 dir. 0.8-1.2 yaratıcılık istenen işler şiir,hikaye,slogan vb.
    llm_num_ctx: int = 8192   # Bağlam penceresi 
    llm_think: bool = False  # Qwen3 "düşünme" modu kapalı (hız için)

    # Chunking (token sayımı BGE-M3 tokenizer'ı ile yapılır)
    tokenizer_name: str = "tokenizer/tokenizer.json"
    chunk_size: int = 512
    chunk_overlap: int = 64

    # Retrieval
    top_k: int = 5
    embed_batch_size: int = 32     # Vektöre çevirirken kaç parçanın tek seferde gönderileceğidir. 32 genel değerdir donanıma göre değişir. Tek Tek göndermek chunkları uzun iştir.

    # ChromaDB
    chroma_dir: Path = Path("./chroma_db")
    collection_name: str = "seyahatname_bge_m3"
