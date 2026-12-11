# Bu dosyanın amacı llmler ile konuşmak. Cevapları canlı canlı almak.

from typing import Iterator

import ollama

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
