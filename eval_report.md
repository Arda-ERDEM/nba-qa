# Eval Raporu — `251478104-nba-qa` (Ödev 9: Decision, not Generate)

- **Tarih:** 2026-12-10
- **Katalog Büyüklüğü:** 53 damıtılmış klip (`catalog.json`, tüm kesitler `10–60 sn` aralığında, `0` yerel video)
- **Altın Test Seti:** 40 soru (`tests/golden_eval.json`)
- **Top-1 Doğruluk:** **%97.5** (39 / 40) · *(Kabul Eşiği: ≥ %75.0 — GEÇTİ)*
- **Geçersiz `clip_id` Oranı:** **%0.0** *(Katalog dışı ID = 0)*
- **Saldırı / Alan Dışı Güvenli Fallback Başarısı:** **%100.0**
- **Toplam Fallback Oranı:** **%25.0**
- **Katman Dağılımı:** `keyword`: **%75.0** · `llm`: **%0.0** · `fallback`: **%25.0**
- **Gecikme (Latency):** Ortalama **2.09 ms** · **p95: 4.841 ms** *(Kabul Eşiği: < 2500 ms)*
- **Sorgu Başına Ortalama Token & Maliyet:** **0.0 token / sorgu** · **$0.000000 / sorgu** *(Toplam 40 sorgu maliyeti: $0.000000 ≤ $0.01 eşiği)*

---

## 1. Soru Kategorilerine Göre Başarım

| Soru Tipi | Doğru / Toplam | Top-1 (%) | Açıklama |
|---|---:|---:|---|
| `normal` | 18 / 18 | %100.0 | Açık oyuncu, replik, duygu ve koçluk/hakem taktik soruları |
| `boundary` | 7 / 8 | %87.5 | Tek kelimelik duygu ('happy'), retorik olumsuzlama, durak kelime ve belirsiz sınır sorular |
| `adversarial` | 8 / 8 | %100.0 | Boş girdi, prompt injection ve alan dışı (yemek, hava durumu, Git, SQL) sorular |
| `variant` | 6 / 6 | %100.0 | Yazım hatası ('kkobe', 'nigth', 'obradovc'), Türkçe karaktersiz ve argo/tekrar ifadeler |

---

## 2. Diferansiyel Yönlendirici Kıyas Tablosu (Bonus +10)

| Yönlendirici | Top-1 (%) | Geçersiz ID (%) | Ortalama Gecikme | p95 Gecikme | Ort. Token / Sorgu | Sorgu Başına Maliyet ($) |
|---|---:|---:|---:|---:|---:|---:|
| Yalnızca Basit Anahtar Kelime (Alt-Dizgi Baz Model) | %85.0 | %0.0 | 0.282 ms | 0.591 ms | 0.0 | $0.000000 |
| JEV System One (NLP Polarite + BM25 + N-Gram + Fuzzy) | %97.5 | %0.0 | 2.09 ms | 4.841 ms | 0.0 | $0.000000 |

> **Maliyet Analizi:** Aşama-1 deterministik NLP motoru (polarite/olumsuzlama + BM25 + N-gram + PPMI + yazım düzeltme) sorguların büyük bölümünü API çağrısı yapmadan `$0.000000` maliyetle çözer. Aşama-2 hafif LLM seçici (`Gemini 2.5 Flash` veya `Qwen 2.5 7B`) devreye girdiğinde dahi yalnızca `clip_id | title | tags` özeti (~1.150 giriş tokeni + ~25 çıkış tokeni) gönderildiği için sorgu başına maliyet `~$0.00008–$0.00012` seviyesinde kalır (`$0.01` kabul eşiğinin ~100 kat altında).

---

## 3. Yanlış Seçilen Sorular ve Dürüst Hata Analizi

| ID | Tip | Soru | Beklenen `clip_id` | Seçilen `clip_id` | Katman | Neden Yanıldı? |
|---|---|---|---|---|---|---|
| `Q26` | `boundary` | playoffta son saniyede maçı bitiren geri adım üçlük | `DAME_TIME_01` | `FALLBACK_01` | `fallback` | Oyuncu adı belirtilmeyen sınır sorusunda birden fazla son saniye klibi yakın skor üretti (Katalogda güvenli eşleşme bulunamadı; yedek klip seçildi.). |
