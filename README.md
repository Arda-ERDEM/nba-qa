# NBA QA (`251478104-nba-qa`) — YZM301 Ödev 9: Üretme, Seç! ("Decision, not Generate")

> **Ders:** YZM301 — Yazılım Mühendisliği Gerçekleme ve Test (Dr. Nurettin ŞENYER)  
> **Mimari:** Soru anında sıfır içerik üretimi · `catalog.json` içinde **53 damıtılmış basketbol kesiti (`10–60 sn`)** · Polarite (olumsuzlama) ve yazım hatası duyarlı **JEV System One NLP ön-katmanı (`src/nlp_engine.py`)** + JSON Şema/Enum kısıtlı **Gemini Flash / OpenRouter LLM seçici (`src/router.py`)**

---

## Kurulum ve Çalıştırma (3 Komut)

```bash
pip install -r requirements.txt
python eval.py && pytest -q
python src/app.py
```

Ardından tarayıcıda **`http://127.0.0.1:8000`** adresini açın.  
*(Arayüz doğrudan GitHub Pages üzerinde statik olarak da, Vercel üzerinde `api/ask.py` sunucusuz fonksiyonuyla API anahtarını istemciye gömmeden de çalışır.)*

---

## Kataloğu Nasıl Damıttık? (Distillation Yöntemi)

53 kliplik `catalog.json` arşivi oluşturulurken yerele tek bir `.mp4` veya `.webm` video dosyası indirilmemiştir. Çevrimdışı hazırlık aşamasında (`src/distiller.py`), `youtube-transcript-api` ile konuşma zaman damgaları (`start`, `duration`, `text`) ve `yt-dlp --skip-download` ile YouTube bölüm (`chapters`) + en çok tekrar izlenen yoğunluk eğrisi (`heatmap` zirveleri) çekilmiştir. Örneğin Houston Rockets'ın 2 dk 14 sn'lik videosundan Alperen Şengün'ün hem İngilizce *"That makes me so happy!"* hem Türkçe *"Çok mutluyum!"* dediği tam `77–95 sn` (`18 sn`) aralığı; Golden State Warriors'ın 250 sn'lik derlemesinden Curry'nin *Night Night* kutlamasını yaptığı `212–226 sn` (`14 sn`) zirvesi ve *Mind the Game* kanalının 589 sn'lik yayınından `+3 öndeyken faul` taktiğinin anlatıldığı `64–84 sn` (`20 sn`) bölümü ayrıştırılmıştır. Tüm 53 klibin gömülü oynatma (`oEmbed HTTP 200`) uyumluluğu ve `10–60 sn` süre sınırı hem otomatik testle hem de oynatıcıda elle tek tek kontrol edilmiştir.

---

## TDD ve Regresyon Testi Disiplini

- **TDD (Sommerville 8.2):** `git log` geçmişinde karar motorunun zorunlu davranışları (*katalog dışı `clip_id` geldiğinde güvenli fallback, boş/uzun/saldırı girdilerinin LLM'e hiç gitmeden fallback'e düşmesi, cevap şemasında üretim yasağı ve olumsuzlama polaritesi*) önce başarısız (kırmızı) test, ardından gerçekleme (yeşil) commit'i sırasıyla geliştirilmiştir.
- **Regresyon Güvencesi:** Her özellik ve belge commit'inden önce `pytest -q`, `python eval.py` ve `python ../../.github/scripts/evaluate_pr.py --dir .` komutlarını bir arada koşturan pre-commit doğrulama zinciri çalıştırılarak tüm test takımının yeşil kalması zorunlu tutulmuştur.

---

## Canlı Yayın ve Demo Video

- **Canlı Uygulama Linki (Vercel / GitHub Pages):** *(PR açıklamasında ve Classroom tesliminde paylaşılacaktır)*
- **60–90 sn Demo Video Linki:** *(PR açıklamasında ve Classroom tesliminde paylaşılacaktır)*

---

## AI Ajan Beyanı

Bu projede çevrimdışı altyazı/zaman damgası tarama betiklerinde, Türkçe-İngilizce NLP motorunun kodlanmasında ve test otomasyonunda **Antigravity** kodlama ajanından yararlanılmıştır:

1. **Ajanı hangi adımda kullandım?** Çevrimdışı YouTube zaman damgası damıtma yardımcı aracının (`src/distiller.py`), polarite/morfoloji destekli `src/nlp_engine.py` modülünün, `tests/test_router.py` birim testlerinin ve sade bordo-mavi NBA arayüzünün (`index.html`) geliştirilmesinde kullandım.
2. **Ajanın "bitti / testler geçti" dediği ama gerçekte bitmemiş bir durum yaşadım mı?** Evet, iki kritik hata yaşadım:
   - İlk sürümde tüm birim testleri yeşil olmasına rağmen `"night night"` sorgusu genel maç özetinin 3. çeyreğindeki sıradan bir şutu (`349. sn`) açıyor, gerçek uyuma hareketini göstermiyordu.
   - İkinci olarak arayüzde tek başına `"happy"` yazdığımda sistem, Kobe Bryant'ın *"What's there to be happy about? Job's not finished."* (retorik olumsuzlama: *"Mutlu olacak ne var?"*) videosunu döndürüyordu; çünkü klasik BM25 cümlenin olumsuz bağlamını anlamadan `"happy"` kelimesine yüksek IDF puanı veriyordu.
3. **Bunu kendi çalıştırdığım hangi komutla / denemeyle fark edip düzelttim?** Yerelde `python src/app.py` ile ayağa kaldırdığım `http://127.0.0.1:8000` ekranında bizzat `"night night"` ve `"happy"` sorgularını elle deneyerek ve `python src/router.py "happy"` çıktısını inceleyerek yakaladım. Çözüm olarak `src/nlp_engine.py` içine retorik olumsuzlama kapsam analizörü (`what is there to be <X> about` → `neg_happy`), durak kelime baskılama ve yazım hatası düzeltici (`"kkobe"` → `"kobe"`) eklendi; ayrıca Alperen Şengün'ün gerçek *"That makes me so happy! Çok mutluyum!"* (`77–95 sn`) kesiti kataloğa dahil edilip regresyon testiyle kilitlendi.
