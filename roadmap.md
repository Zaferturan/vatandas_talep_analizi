# Vatandaş Talepleri Analiz Yazılımı – Yol Haritası

## 🔹 Aşama 0 – Ortam Kurulumu (Python 3.10.12) ✅ TAMAMLANDI
- [x] Eski venv sil, Python 3.10.12 ile yeni venv oluştur
- [x] `requirements.txt` güncelle (GPU paketleri ile)
- [x] `start.sh` script'i güncelle
- [x] Bağımlılıkları kur (PyTorch CUDA + faiss-cpu)
- [x] **GPU Desteği: RTX 4000 Ada 20GB** - tam kurulum
- [x] `src/` klasör yapısını oluştur (main.py + modüller)
- [x] `tests/` klasörünü hazırla

**🚀 GPU Kurulum:**
- [x] PyTorch CUDA 12.1 kurulumu
- [x] faiss-cpu kurulumu (geçici)
- [x] pynvml kurulumu (VRAM monitörü)
- [x] CUDA uyumluluk testi (RTX 4000 Ada, 20GB VRAM)
- [x] GPU memory management test

---

## 🔹 Aşama 1 – Veri Hazırlık ✅ TAMAMLANDI
- [x] Access verisini Parquet formatına çıkar (`ID`, `ACIKLAMA`)
- [x] Test için 10k satırlık küçük dataset hazırla
- [x] `data_loader.py` içinde Parquet okuma fonksiyonları yaz
- [x] Unit test: `test_data_loader.py`

---

## 🔹 Aşama 2 – Temel Pipeline (Embedding + Clustering) ✅ TAMAMLANDI
- [x] `preprocessing.py`: metin temizleme, cümle/öbek bölme
- [x] `embedding.py`: embedding üretme (ollama / openai)
- [x] `clustering.py`: FAISS index + KMeans/HDBSCAN
- [x] `main.py`: temel akış → data_loader → preprocess → embedding → clustering
- [x] `utils.py`: Timer, SystemMonitor, Logger

---

## 🔹 Aşama 3 – Kategori Başlıkları (Labeling) ✅ TAMAMLANDI
- [x] `labeling.py`: clusterlardan örnek cümle seç, LLM ile özet başlık çıkar
- [x] `main.py`'ye labeling entegrasyonu
- [x] Kategori sözlüğü çıktısı (JSON/CSV)
- [x] Test: örnek cluster'lara başlık üretme

---

## 🔹 Aşama 4 – Unit Testler ✅ TAMAMLANDI
- [x] `test_preprocessing.py`: metin temizleme testleri
- [x] `test_embedding.py`: embedding üretme testleri
- [x] `test_clustering.py`: clustering testleri
- [x] `test_labeling.py`: kategori başlığı testleri
- [x] Pipeline entegrasyon testi

---

## 🔹 Aşama 5 – Multi-label Desteği ✅ TAMAMLANDI
- [x] `preprocessing.py` içinde öbek bazlı ayırma geliştir
- [x] Kayıtlar birden fazla kategoriye atanabilsin
- [x] Çıktı formatı: `kayıt_id → [kategori1, kategori2, ...]`
- [x] Multi-label testleri

---

## 🔹 Aşama 6 – Arayüz (Streamlit) ✅ TAMAMLANDI
- [x] `streamlit_app.py`: Streamlit arayüzü
- [x] Dosya yükleme, dataset boyutu seçme
- [x] Progress bar, sistem monitörü
- [x] Sonuç tablosu, arama, export
- [x] Grafikler (bar chart, pie chart)
- [x] **VRAM kullanım göstergesi ekleme** (pynvml)

---

## 🔹 Aşama 7 – Full Veri İşleme (Production) ✅ TAMAMLANDI
- [x] 722k satır embedding çıkar (batch işleme)
- [x] Clustering + kategori başlıkları üret
- [x] Nihai kategori sözlüğünü kaydet
- [x] Tüm veriyi etiketleyip export et

---

## 🔹 Aşama 8 – GPU Optimizasyonu ✅ TAMAMLANDI
- [x] faiss-gpu kurulumu ve test
- [x] pynvml kurulumu (VRAM monitörü)
- [x] CUDA ayarları ve GPU memory kontrolü
- [x] **Embedding modülünde GPU desteği**
- [x] **Clustering modülünde GPU desteği (FAISS + KMeans)**
- [x] **utils.py'ye VRAM monitörü ekleme**
- [x] **Streamlit'e VRAM göstergesi ekleme**
- [x] Performance karşılaştırması (CPU vs GPU)
- [x] GPU memory management optimizasyonu

---

## 🔹 Aşama 9 – İyileştirme & Finalizasyon ✅ TAMAMLANDI
- [x] LLM kategori başlıklarını gözden geçir
- [x] Benzer başlıkları birleştir, gereksizleri temizle
- [x] Kategori sözlüğünü finalize et
- [x] Gerçek LLM ile kategori kalitesini artır
- [x] Final test ve optimizasyon

---

## 🔹 Aşama 10 – Model Test ve Optimizasyon ✅ TAMAMLANDI
### Embedding Modeli Testleri (4 model)
- [x] nomic-embed-text:latest
- [x] mxbai-embed-large
- [x] all-MiniLM-L6-v2
- [x] sentence-transformers/all-mpnet-base-v2

### LLM Modeli Testleri (9 model)
- [x] mistral:latest
- [x] llama3:latest
- [x] gemma:latest
- [x] mixtral:latest
- [x] deepseek-llm:7b-chat
- [x] nous-hermes2-mixtral:latest
- [x] qwen2.5-coder:latest
- [x] llava:latest
- [x] gpt-oss:latest

### Sonuç
- [x] Performance karşılaştırması
- [x] En iyi model kombinasyonu seçimi
- [x] Final konfigürasyon belirlendi

---

## 🔹 Aşama 11 – Zero-Shot Kategorizasyon (YENİ YAKLAŞIM) ✅ TAMAMLANDI

### 11.1 - Script Geliştirme ✅
- [x] `test_top3_models.py` (ana test script'i)
- [x] Zero-shot prompt tasarımı
- [x] Ollama API entegrasyonu
- [x] Error handling ve timeout yönetimi
- [x] CSV export fonksiyonları

### 11.2 - İlk Testler (100 kayıt) ✅
- [x] 9 farklı model test edildi
- [x] Prompt optimizasyonu yapıldı
- [x] En iyi 3 model belirlendi:
  - gemma:latest
  - llama3.2:3b
  - qwen2.5:3b

### 11.3 - Prompt Engineering ✅
- [x] Ultra-strict prompt versiyonu denendi
- [x] Example-based prompt oluşturuldu
- [x] Format kuralları eklendi
- [x] Negative examples eklendi
- [x] Temperature ve token ayarları optimize edildi

### 11.4 - Gelişmiş Testler ✅
- [x] 100 kayıtla ince ayar testleri
- [x] 2000 kayıtla prompt validasyonu
- [x] User-corrected data ile prompt iyileştirme
- [x] Few-shot learning denemesi (başarısız - overfitting)

### 11.5 - Final Test (10.000 Kayıt) ✅
- [x] 4 en iyi model ile test:
  - gemma:latest: 2.431 sn/kayıt, 5262 benzersiz kategori ⭐
  - llama3.2:3b: 3.930 sn/kayıt, 7799 benzersiz kategori
  - qwen2.5:3b: 1.087 sn/kayıt, 1586 benzersiz kategori
  - nous-hermes2-mixtral:latest: 8.165 sn/kayıt, 1770 benzersiz kategori
- [x] **EN İYİ MODEL: gemma:latest** (kalite/hız dengesi)

### 11.6 - Performans Optimizasyonu Denemeleri ✅
- [x] Paralel processing denendi (Ollama ile uyumsuz)
- [x] vLLM batch inference denendi (HuggingFace model erişim sorunu)
- [x] Single-thread senkron işlem en iyi sonuç verdi

### 11.7 - Dokümantasyon ✅
- [x] `TEKNIK_DOKUMAN.md` oluşturuldu
- [x] `proje_özeti.md` güncellendi
- [x] `roadmap.md` güncellendi

---

## 🔹 Aşama 12 – Full Veri İşleme (720k Kayıt) ⏳ PLANLANDI

### 12.1 - Hazırlık
- [ ] Checkpoint sistemi implementasyonu
- [ ] Error handling ve retry mekanizması
- [ ] Progress monitoring (logging + metrics)
- [ ] Disk alanı kontrolü (~2-3 GB CSV bekleniyor)

### 12.2 - İşleme
- [ ] gemma:latest ile 720k kayıt işleme (~20 gün)
- [ ] Her 10k kayıtta checkpoint kaydetme
- [ ] Error log takibi
- [ ] VRAM ve RAM kullanım monitoring

### 12.3 - Post-Processing
- [ ] Kategori temizliği (fazla satır, markdown, vb.)
- [ ] Kategori standardizasyonu (küçük/büyük harf, boşluk)
- [ ] Duplicate kategori birleştirme

---

## 🔹 Aşama 13 – Benzerlik Analizi & Birleştirme ⏳ PLANLANDI

### 13.1 - Embedding
- [ ] Tüm benzersiz kategorileri embedding'e çevir
- [ ] sentence-transformers ile similarity matrix oluştur

### 13.2 - Clustering
- [ ] Cosine similarity > 0.85 olanları grupla
- [ ] Manuel review için benzer grupları listele
- [ ] Final kategori sözlüğü oluştur

---

## 🔹 Aşama 14 – Final Analiz & Raporlama ⏳ PLANLANDI
- [ ] Kategori dağılımı analizi
- [ ] En sık kullanılan kategoriler (top 100)
- [ ] Kalite kontrol (rastgele 1000 kayıt inceleme)
- [ ] İstatistiksel rapor hazırlama
- [ ] Streamlit dashboard ile görselleştirme

---

## 📊 GENEL DURUM

### ✅ Tamamlanan Aşamalar: 11/14 (79%)
- Ortam kurulumu
- Veri hazırlık
- Pipeline geliştirme
- Model testleri
- Zero-shot kategorizasyon (10k test)
- Dokümantasyon

### 🔄 Devam Eden: 0/14
- (Şu anda tüm testler tamamlandı)

### ⏳ Bekleyen: 3/14 (21%)
- Full veri işleme (720k)
- Benzerlik analizi
- Final raporlama

---

## 🎯 SONRAKİ ADIMLAR

1. **Checkpoint sistemi** ekle (`test_top3_models.py`'ye)
2. **gemma:latest** ile 720k kayıt işlemeye başla (~20 gün)
3. Sonuçları analiz et ve post-processing yap
4. Benzerlik temizliği ile final kategori sözlüğü oluştur
5. Streamlit dashboard'da sonuçları görselleştir

---

**Son Güncelleme:** 10 Ekim 2025  
**Proje:** Bursa Nilüfer Belediyesi - Vatandaş Talep Analizi  
**Geliştirici:** Nilüfer Belediyesi Yapay Zeka Bürosu
