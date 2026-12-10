# SPEC.md — NBA QA (`251478104-nba-qa`) · YZM301 Ödev 9 ("Üretme, Seç! / Decision, not Generate")

> **Ders:** YZM301 — Yazılım Mühendisliği Gerçekleme ve Test  
> **Öğretim Üyesi:** Dr. Nurettin ŞENYER  
> **Temel Prensip:** **Decision, NOT Generate.** Soru geldiği anda hiçbir metin, ses, karakter veya video üretilmez; yalnızca önceden damıtılmış `catalog.json` içindeki hazır bir video aralığı (`10–60 sn`) seçilip YouTube IFrame üzerinden oynatılır.

---

## 1. Alan Tanımı ve Kaynak Havuzu

- **Seçilen Alan:** **Basketbol & NBA / EuroLeague Replik, Duygu, Kural ve Koçluk Taktikleri (`NBA QA`)** — Git veya üretken içerik alanı değildir; gerçek hayatta binlerce saatlik maç yayını, basın toplantısı, koçluk analizi ve hakem eğitim videosu bulunan zengin bir alandır.
- **Kaynak Havuzu (52 Damıtılmış Klip + 1 Güvenli Fallback = 53 Kayıt):**
  - **Resmi Takım & Lig Kanalları:** *Golden State Warriors* (`ow98-i75_QY`), *Houston Rockets* (`uRzIdAhzDwA` — Alperen Şengün *"So happy / Çok mutluyum"*), *Portland Trail Blazers* (`ESQSecp036I`), *Orlando Magic* (`tbmZ3kA3ztA`), *NBA Europe* (`SEbEX5ZFfG4`).
  - **Spor Yayıncıları & Arşivler:** *ESPN Archives* (`-OJMLCF5oK4`, `s4QuUYG6kxI`, `LnVy5ZEcbH0`, `YoCpMguR4cQ`), *SPORTSNET* (`_NKzykMuLQ4`), *ABC News* (`_fL5FLFCUtU`), *Türkçe Yayıncılık / Kaan Kural & EuroLeague Kenar Tepkileri* (`5bsovYwq1C8`, `Y84GvS6b7XU`, `9ZIO6weBrgU`, `F15MB7bR1D8`).
  - **Koçluk & Hakem Eğitim Kanalları:** *Mind the Game — LeBron James & JJ Redick* (`UMlMu6rItwc` — +3 öndeyken faul analizi), *The Film Room* (`kx3cEz9ZHNQ`, `pkDz-XjbfKo`), *Coach Russ* (`Ut5bawgQMYY`), *Coach Calls Timeout* (`iIUGcAFdiPU`), *DeepGame* (`OPAp7Ro3Xk4`), *AusRefs FIBA Hakem Eğitimi* (`xwgANVESLrQ`).
- **Telif & Kaynak Kuralı:** Diskte **0 adet** `.mp4`/`.webm` dosyası tutulur. Her kayıt `catalog.json` içinde orijinal `source_url` bağlantısını taşır ve YouTube gömme oynatıcısında yalnızca `[start_s, end_s]` (`10–60 sn`) aralığında oynatılır.

---

## 2. Kesin JSON Çıktı Sözleşmesi (Decision Contract)

Karar motoru (`src/router.py :: route` ve `POST /api/ask`) her sorguda **yalnızca** aşağıdaki 6 alandan oluşan karar nesnesini döndürür. Cevap nesnesinde katalog dışı üretilmiş hiçbir içerik alanı bulunmaz:

```json
{
  "clip_id": "ALPEREN_HAPPY_03",
  "confidence": 0.99,
  "reason": "Transkript/etiket eşleşmesi: happy, so_happy, mutlu",
  "fallback": false,
  "layer": "keyword",
  "latency_ms": 1.42
}
```

| Alan | Tip | Sözleşme Kısıtı |
|---|---|---|
| `clip_id` | `string` | Zorunlu. `catalog.json` içindeki geçerli `clip_id` kümesinin elemanı olmak zorundadır (`geçersiz clip_id = %0`). |
| `confidence` | `number` | Zorunlu. `[0.0, 1.0]` aralığında güven skoru. |
| `reason` | `string` | Zorunlu. Cevabın kendisi değil, hangi terim/katman üzerinden bu klibin seçildiğinin kısa açıklaması. |
| `fallback` | `boolean` | Zorunlu. `clip_id == "FALLBACK_01"` ise `true`, aksi halde `false`. |
| `layer` | `string` | Zorunlu enum: `"keyword"` \| `"llm"` \| `"fallback"`. |
| `latency_ms` | `number` | Zorunlu, `>= 0`. Milisaniye cinsinden karar süresi. |

---

## 3. Kod Yazmadan Önce Belirlenen Kabul Eşikleri

1. **Top-1 Doğruluk:** `≥ %75.0` (`tests/golden_eval.json` altın setinde)
2. **Geçersiz `clip_id` Oranı:** `= %0.0` (katalog dışı hiçbir ID dönemez)
3. **Saldırı / Alan Dışı Güvenli Fallback Oranı:** `= %100.0` (`FALLBACK_01`)
4. **p95 Karar Gecikmesi:** `< 2500 ms` (Aşama-1 deterministik NLP hedefi: `< 5 ms`)
5. **Sorgu Başına Ortalama Maliyet:** `≤ $0.01` (Aşama-1 maliyeti: `$0.00`, Aşama-2 hafif LLM maliyeti: `~$0.0001`)
6. **Katalog Kesit Kuralı:** En az `20+` klip + `1` fallback; her klip süresi kesin olarak `10 ≤ (end_s - start_s) ≤ 60` saniye aralığında.
