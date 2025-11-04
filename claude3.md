# KOD DÜZELTMELERİ

Cursor'a şunu söyle:

---

## DEĞİŞİKLİK 1: PROMPT'U BASİTLEŞTİR ⭐

**Satır 27-51'deki `CATEGORIZATION_PROMPT` değişkenini şununla değiştir:**

```python
CATEGORIZATION_PROMPT = """Aşağıdaki metni oku ve vatandaşın NE DEDİĞİNİ 5-8 kelime ile özetle.

YASAKLAR:
- "Talep", "Rica", "Kategorisi" kelimelerini kullanma
- İki nokta (:) kullanma  
- Resmi dil kullanma

SADECE SORUNU YAZ:

{text}

Sorun (5-8 kelime): """
```

**Neden?**
- ✅ Çok daha kısa → Model karışmaz
- ✅ Yasaklar net → "Talep Tüketim" gibi hatalar önlenir
- ✅ "Sorun:" etiketi → Sadece sorunu yazmasını sağlar

---



## DEĞİŞİKLİK 5: BATCH SIZE'I KÜÇÜLT (Opsiyonel)

**Satır 62'deki batch size'ı küçült:**

```python
# ESKI:
BATCH_SIZE = 1000               # Her 1k kayıtta checkpoint

# YENİ:
BATCH_SIZE = 500                # Her 500 kayıtta checkpoint (daha sık kaydet)
```

**Neden?**
- ✅ Daha sık checkpoint → Crash durumunda daha az kayıp
- ✅ 12 günlük işlem için güvenlik

---

## ÖZET: CURSOR'A TEK SEFERDE SÖYLE

```
zero_shot_categorization.py dosyasında şu 4 değişikliği yap:

1. Satır 27-51: CATEGORIZATION_PROMPT'u basitleştir (yukarıdaki yeni prompt)

4. Satır 62: BATCH_SIZE'ı 500 yap

Sonra 200 kayıt ile test et.
```

---

## BEKLENTİLER (Değişiklikler Sonrası)

### Test (200 kayıt):
- Süre: ~5 dakika
- Kalite: %70-80 doğru kategori (iyileşme bekleniyor)
- Hata oranı: %1 altı

### Production (720k kayıt):
- Süre: **12-13 gün** (llama3.2:3b ile)
- Benzersiz kategori: ~200,000-300,000 (ham)
- Temizlik sonrası: ~50,000-80,000

---

## EĞER HALA SORUN VARSA

