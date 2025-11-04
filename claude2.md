# MODEL KARŞILAŞTIRMASI

## Mevcut Durum: llama3.2:1b

**Performans:**
- ✅ Hız: 0.8 sn/kayıt → 720k = 161 saat (6.7 gün)
- ❌ Kalite: %70.5 hatalı kategori
- ❌ Prompt anlama: Çok zayıf

**Sonuç:** KULLANILMAZ! ❌

---

## ÖNERİ 1: llama3.2:3b (EN İYİ DENGE)

**Avantajlar:**
- ✅ Hız: ~1.5 sn/kayıt → 720k = 300 saat (12.5 gün)
- ✅ Kalite: Çok daha iyi (tahminen %80+ doğru)
- ✅ Prompt anlama: İyi
- ✅ GPU Memory: ~3GB per instance → 8 instance hala çalışır

**Dezavantajlar:**
- ⚠️ 2x daha yavaş (ama kabul edilebilir)

**KARAR:** En dengeli seçenek! ⭐

---

## ÖNERİ 2: llama3:latest (8B)

**Avantajlar:**
- ✅ Kalite: En iyi (%90+ doğru)
- ✅ Prompt anlama: Mükemmel
- ✅ Vatandaş dili: Garantili

**Dezavantajlar:**
- ❌ Hız: ~3 sn/kayıt → 720k = 600 saat (25 gün)
- ❌ GPU Memory: ~8GB per instance → Sadece 2-3 instance çalışır
- ❌ Çok yavaş

**KARAR:** Sadece kalite çok önemliyse

---

## ÖNERİ 3: qwen2.5:3b (TÜRKÇE ODAKLI)

**Avantajlar:**
- ✅ Hız: ~1.2 sn/kayıt → 720k = 240 saat (10 gün)
- ✅ Türkçe: Llama'dan daha iyi
- ✅ Kalite: İyi (tahminen %75+ doğru)

**Dezavantajlar:**
- ⚠️ Llama3.2:3b kadar test edilmedi

---

## KARAR MATRİSİ

| Model | Hız | Kalite | Süre (720k) | Öneri |
|-------|-----|--------|-------------|-------|
| llama3.2:1b | ⭐⭐⭐⭐⭐ | ❌❌ | 6.7 gün | KULLANMA |
| **llama3.2:3b** | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | **12.5 gün** | **✅ TAVSİYE** |
| qwen2.5:3b | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | 10 gün | ✅ Alternatif |
| llama3:latest | ⭐⭐ | ⭐⭐⭐⭐⭐ | 25 gün | Sadece kalite öncelikliyse |

---

## CURSOR'A VERECEĞİN KOMUT

```bash
# 1. Mevcut modeli durdur
pkill -f ollama

# 2. Yeni modeli indir
ollama pull llama3.2:3b

# 3. zero_shot_categorization.py'de model değiştir
# Satır ~50: 'model': 'llama3.2:1b'  →  'model': 'llama3.2:3b'

# 4. 8 instance başlat (her biri farklı port)
for port in {11434..11441}; do
  OLLAMA_HOST=0.0.0.0:$port ollama serve &
done

# 5. 1000 kayıt ile yeniden test et
python src/zero_shot_categorization.py --test_mode --batch_size 200
```

---

## BEKLENTİLER (llama3.2:3b ile)

**1000 kayıt test:**
- Süre: ~25 dakika
- Kalite: %75-85 doğru kategori
- Hata oranı: %1 altı

**720k kayıt production:**
- Süre: 12-13 gün
- Benzersiz kategori: ~250,000 (ham)
- Temizlik sonrası: ~60,000-80,000

---

## SONUÇ

**TAVSİYEM:** 

1. ✅ Prompt'u iyileştir (artifact'taki yeni prompt)
2. ✅ Model'i değiştir: `llama3.2:3b`
3. ✅ 1000 kayıt ile test et
4. ✅ Kalite %75+ ise → 720k'yı işle
5. ✅ Hala sorun varsa → `qwen2.5:3b` veya `llama3:latest` dene