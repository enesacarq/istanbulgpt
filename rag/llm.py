# Bu dosyanın amacı llmler ile konuşmak. Cevapları canlı canlı almak.
# İki sınıf var: OllamaLLM (bilgisayardaki model) ve OpenAICompatibleLLM (internet üzerinden API)
# İkisi de LLMClient sözleşmesine interfacesine uyuyor, pipeline hangisinin geldiğini bilmiyor

from typing import Iterator

import ollama
from openai import OpenAI                                    # OpenAI ve OpenAI uyumlu servislerle konuşan resmi kütüphane

from .interfaces import LLMClient


class OllamaLLM(LLMClient): 
    def __init__(self, host: str, model: str, temperature: float, num_ctx: int, think: bool):
        self._client = ollama.Client(host=host)    # host ollama adresi, model bildiğimiz ismi, temperature yaratılık değeri 0 a yakında en güvenli kelimeyi - 1 e yakınsa daha yaratıcı cesur cevaplar verir.
        self._model = model                        # num_ctx context numarasıdır yani modelin tek seferde bakabildiği token sayısı. Bu değere tüm işlemlerdeki tokenlar dahildir. think ise düşünme modu ayarıdır.
        self._think = think
        self._options = {"temperature": temperature, "num_ctx": num_ctx}   # Ayarları sözlük olarak saklıyor.  

    def stream(self, messages: list[dict]) -> Iterator[str]:     # modelle konuşup cevabı canlı canlı, parça parça aldığımız yer. Iterator[str] demek, bu metot bir kere de hepsini değil, parça parça yazı döndürecek demek.
        for part in self._client.chat(                           # ollamaya istek atıyor
            model=self._model,                                   # messages modelle yaptığın sohbetin tamamı. Modelin hafızası yok, o yüzden her seferinde geçmişi ona yeniden vermen lazım. Liste olarak tutuluyor, 
            messages=messages,                                   # liste içinde sözlük var role ve content kim ve ne söylüyor. system: sistemin en başta birkere yazılan talimatıdır,user: kullanıcı sorusu ,assistant :modelin cevabıdır.
            stream=True,                                         # stream parça parça tokenler ilk geldiği andan tiibaren cevabı ver. flase olsaydı tek seferde ama bir süre sonra verirdi.
            think=self._think,
            options=self._options,
        ):
            yield part.message.content or ""                     # yield demek, return gibi değil. return fonksiyonu bitirip çıkıyor. yield ise bu parçayı ver, sonra kaldığın yerden devam et diyor.
#                                                                # part modelden gelen küçük parça. part.message o parçanın mesaj nesnesi. part.message.content de o parçanın yazısı, yani cevabın küçük bir parçası.  
#                                                                # "" ise kimi zaman ya none dönüyor düşünüyor bunun için metin yok döndürülür program çökmesi diye.

# Openai uyumlu api kullanımı için sınıf

class OpenAICompatibleLLM(LLMClient): 
    def __init__(self, api_key: str, model: str, base_url: str | None = None, temperature: float = 0.2):
        self._client = OpenAI(api_key=api_key, base_url=base_url)    # api_key servise kim olduğunu gösteren gizli anahtar, base_url servisin adresi. None olursa OpenAI nin kendi adresine gider, başka servis kullanırsan onun adresini yazıyorsun.
        self._model = model                        # model bildiğimiz ismi, hangi modeli kullanacaksan onun adı. temperature yaratılık değeri 0 a yakında en güvenli kelimeyi - 1 e yakınsa daha yaratıcı cesur cevaplar verir.
        self._temperature = temperature            # Burada num_ctx ve think yok çünkü onlar Ollama ya özgü ayarlar, API tarafında öyle bir şey göndermiyorsun.

    def stream(self, messages: list[dict]) -> Iterator[str]:     # modelle konuşup cevabı canlı canlı, parça parça aldığımız yer. Iterator[str] demek, bu metot bir kere de hepsini değil, parça parça yazı döndürecek demek. OllamaLLM ile aynı, pipeline ikisini de aynı sanıyor.
        response = self._client.chat.completions.create(         # API ye istek atıyor, Ollama daki chat in buradaki karşılığı bu
            model=self._model,                                   # messages modelle yaptığın sohbetin tamamı. Modelin hafızası yok, o yüzden her seferinde geçmişi ona yeniden vermen lazım. Liste olarak tutuluyor,
            messages=messages,                                   # liste içinde sözlük var role ve content kim ve ne söylüyor. system: sistemin en başta birkere yazılan talimatıdır,user: kullanıcı sorusu ,assistant :modelin cevabıdır. Biçim Ollama ile aynı o yüzden pipeline değişmiyor.
            temperature=self._temperature,                       # Yukarıda sakladığımız yaratıcılık değerini burada gönderiyoruz
            stream=True,                                         # stream parça parça tokenler ilk geldiği andan itibaren cevabı ver. false olsaydı tek seferde ama bir süre sonra verirdi.
        )
        for chunk in response:                                   # Gelen her parça için tek tek dönüyor, Ollama daki part neyse buradaki chunk o
            if chunk.choices and chunk.choices[0].delta.content: # choices boş gelebilir kimi zaman son pakette sadece bilgi yolluyorlar yazı yok, delta.content de boş olabilir. İkisi de doluysa devam et yoksa program çökmesin diye kontrol ediyoruz.
                yield chunk.choices[0].delta.content             # yield demek, return gibi değil. return fonksiyonu bitirip çıkıyor. yield ise bu parçayı ver, sonra kaldığın yerden devam et diyor.
#                                                                # chunk modelden gelen küçük parça. chunk.choices o parçanın cevap listesi, [0] ilk cevabı al demek. delta da bu pakette yeni gelen kısım, content de onun yazısı yani cevabın küçük bir parçası.