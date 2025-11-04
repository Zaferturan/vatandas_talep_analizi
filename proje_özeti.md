# Vatandaş Talepleri Analiz Yazılımı – Proje Özeti

## 🎯 Amaç
- 10 yıllık (~720k satır) vatandaş taleplerinin `ACIKLAMA` sütununu analiz etmek.
- **Zero-Shot Kategorizasyon** ile her kayıt için vatandaş dilinde kategori üretmek.
- Ollama API üzerinden lokal LLM'ler ile hızlı ve kaliteli sınıflandırma.
- GPU hızlandırması ile büyük veri işleme (RTX 4000 Ada 20GB).

---

## ⚙️ Teknolojiler
- **Veri Formatı:** Parquet (sıkıştırılmış, hızlı okuma)
- **Dil:** Python 3.10.12 (GPU uyumluluğu için)
- **Ortam:** `venv` (proje klasörü içinde `/venv`)
- **LLM Kategorizasyon:**
  - Ollama API (localhost:11434) → GPU hızlandırması
  - Test edilen modeller: `gemma:latest`, `llama3.2:3b`, `qwen2.5:3b`, `nous-hermes2-mixtral:latest`
  - En iyi model: **gemma:latest** (2.43 sn/kayıt, 5262 benzersiz kategori)
- **HTTP İletişim:** `requests` kütüphanesi
- **Veri İşleme:** `pandas` + `pyarrow` (Parquet desteği)
- **Progress Tracking:** `tqdm` (ilerleme çubuğu)
- **GPU:** NVIDIA RTX 4000 Ada Generation (20GB VRAM, CUDA 12.9)

---

## 🧩 Mimari
```
data/ACIKLAMALAR.parquet (720k kayıt)
         ↓
src/test_top3_models.py (Ana script)
         ↓
Ollama API (localhost:11434)
         ↓
GPU İnference (CUDA 12.9)
         ↓
output/zero_shot_{timestamp}/ (CSV sonuçlar)
```

### Kod Yapısı
```
/src
  ├── test_top3_models.py       # Ana test script'i
  ├── data_loader.py            # Parquet okuma
  ├── preprocessing.py          # Metin temizleme
  ├── utils.py                  # Yardımcı fonksiyonlar
  └── visualization.py          # Streamlit arayüzü (opsiyonel)

/data
  └── ACIKLAMALAR.parquet       # 720k kayıt

/output
  └── zero_shot_{timestamp}/    # Her test için timestamped klasör
      ├── zeroshot_gemma_latest.csv
      ├── zeroshot_llama3.2_3b.csv
      └── ...
```

---

## 🖥️ Çalışma Ortamı
- **GPU:** NVIDIA RTX 4000 Ada (20GB VRAM)
- **RAM:** 125GB (kullanılabilir: ~109GB)
- **CPU:** 4 thread (Ollama ayarında)
- **İşletim Sistemi:** Linux 6.8.0-85-generic
- **Python:** 3.10.12
- **CUDA:** 12.9
- **Ollama:** GPU accelerated inference

---

## 📊 Test Sonuçları (10.000 Kayıt)

| Model | Ort. Süre | 720k Tahmini | Benzersiz Kategori |
|-------|-----------|--------------|-------------------|
| **gemma:latest** | 2.431s | 20.3 gün | 5262 ✅ |
| **llama3.2:3b** | 3.930s | 32.7 gün | 7799 |
| **qwen2.5:3b** | 1.087s | 9.1 gün | 1586 |
| **nous-hermes2-mixtral:latest** | 8.165s | 68.0 gün | 1770 |

### Değerlendirme
- **En Hızlı:** qwen2.5:3b (1.087s/kayıt) - Ancak çok az benzersiz kategori (aşırı genelleme)
- **En Dengeli:** gemma:latest (2.431s/kayıt, 5262 kategori) - Kalite/hız dengesi ✅
- **En Detaylı:** llama3.2:3b (7799 kategori) - Çok fazla detay, bazı cevaplar yarım

---

## 🚀 Yol Haritası

### ✅ TAMAMLANDI
1. **Hazırlık**
   - Parquet dosyası hazırlandı (720k kayıt)
   - Test dataset'leri oluşturuldu (100, 2000, 10000 kayıt)
   
2. **Model Testleri**
   - 9 farklı LLM modeli test edildi
   - Performans karşılaştırması yapıldı
   - En iyi 4 model seçildi

3. **Prompt Engineering**
   - Zero-shot prompt optimize edildi
   - Örneklerle prompt iyileştirildi
   - Format kuralları eklendi

4. **10K Test**
   - 4 model ile 10.000 kayıt test edildi
   - Hız ve kalite metrikleri toplandı
   - Gemma:latest en iyi model seçildi

### 🔄 DEVAM EDİYOR
5. **Full Veri İşleme**
   - [ ] 720k kayıt ile gemma:latest testi
   - [ ] Checkpoint sistemi implementasyonu
   - [ ] Error handling ve retry mekanizması
   - [ ] Progress monitoring

6. **Post-Processing**
   - [ ] Kategori temizliği (fazladan satır, markdown temizleme)
   - [ ] Kategori standardizasyonu
   - [ ] Benzer kategorilerin birleştirilmesi

7. **Final Analiz**
   - [ ] Kategori dağılımı analizi
   - [ ] Kalite kontrol (örnek inceleme)
   - [ ] Final rapor ve dokümantasyon

---

## 📦 Çıktılar
- **CSV Dosyaları**: Her model için kategorize edilmiş kayıtlar
  - `id`: Kayıt ID
  - `model`: Kullanılan model adı
  - `original_text`: Orijinal talep metni
  - `category`: LLM tarafından üretilen kategori
  - `processing_time`: İşlem süresi (saniye)
  - `error`: Hata mesajı (varsa)
  
- **Performans Metrikleri**:
  - Ortalama işlem süresi
  - Benzersiz kategori sayısı
  - 720k tahmini süre
  
- **Teknik Dokümantasyon**: `TEKNIK_DOKUMAN.md`

---

## 🔍 Teknik Detaylar

### Zero-Shot Prompt Yapısı
```
Kategori belirle. SADECE kategori adını yaz, başka bir şey yazma!

ÖRNEKLER:
budama atıklarının alınması
inşaat atıklarının alınması
...

KURALLAR:
- Sadece tek satır kategori yaz
- Markdown kullanma
- Liste yapma
- Açıklama ekleme

Metin: {text}
Kategori:
```

### Ollama API Parametreleri
```python
{
    'model': model_name,
    'prompt': prompt,
    'stream': False,
    'options': {
        'temperature': 0.1,      # Düşük = tutarlı
        'num_predict': 50,       # Max token
        'num_gpu': 1,            # GPU kullan
        'num_thread': 4          # CPU thread
    }
}
```

### İşlem Akışı
1. Parquet dosyasından veri yükleme
2. Her kayıt için prompt oluşturma
3. Ollama API'ye HTTP POST isteği
4. GPU'da model inference
5. Yanıtı parse etme ve kaydetme
6. CSV'ye yazma

---

**Son Güncelleme:** 10 Ekim 2025  
**Proje:** Bursa Nilüfer Belediyesi - Vatandaş Talep Analizi  
**Geliştirici:** Nilüfer Belediyesi Yapay Zeka Bürosu
