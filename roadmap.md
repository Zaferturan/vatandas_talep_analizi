# Vatandaş Talepleri Analiz Yazılımı – Yol Haritası

## 🔹 Aşama 0 – Ortam Kurulumu (Python 3.10.12) ✅
- [x] Eski venv sil, Python 3.10.12 ile yeni venv oluştur
- [x] `requirements.txt` güncelle (GPU paketleri ile)
- [x] `start.sh` script'i güncelle
- [x] Bağımlılıkları kur (PyTorch CUDA + faiss-cpu)
- [x] **GPU Desteği: RTX 4000 Ada 20GB** - tam kurulum
- [x] `src/` klasör yapısını oluştur (main.py + modüller)
- [x] `tests/` klasörünü hazırla

**🚀 GPU Kurulum Sırası:**
1. [x] PyTorch CUDA 12.1 kurulumu ✅
2. [x] faiss-cpu kurulumu (geçici) ✅
3. [x] pynvml kurulumu (VRAM monitörü) ✅
4. [x] CUDA uyumluluk testi ✅ (RTX 4000 Ada, 20GB VRAM)
5. [x] GPU memory management test ✅

```bash
python3 -m venv venv
source venv/bin/activate

------

#!/bin/bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

pandas
pyarrow
faiss-cpu   # veya faiss-gpu
scikit-learn
streamlit
psutil
pytest

-----

# Vatandaş Talepleri Analiz Yazılımı – Yol Haritası

## 🔹 Aşama 1 – Veri Hazırlık ✅ TAMAMLANDI
- [x] Access verisini Parquet formatına çıkar (`ID`, `ACIKLAMA`).
- [x] Test için 10k satırlık küçük dataset hazırla.
- [x] `data_loader.py` içinde Parquet okuma fonksiyonları yaz.
- [x] Unit test: `test_data_loader.py`.

## 🔹 Aşama 2 – Temel Pipeline (Embedding + Clustering) ✅ TAMAMLANDI
- [x] `preprocessing.py`: metin temizleme, cümle/öbek bölme.
- [x] `embedding.py`: embedding üretme (ollama / openai).
- [x] `clustering.py`: FAISS index + KMeans/HDBSCAN.
- [x] `main.py`: temel akış → data_loader → preprocess → embedding → clustering.
- [x] `utils.py`: Timer, SystemMonitor, Logger.

## 🔹 Aşama 3 – Kategori Başlıkları (Labeling) ✅ TAMAMLANDI
- [x] `labeling.py`: clusterlardan örnek cümle seç, LLM ile özet başlık çıkar.
- [x] `main.py`'ye labeling entegrasyonu.
- [x] Kategori sözlüğü çıktısı (JSON/CSV).
- [x] Test: örnek cluster'lara başlık üretme.

## 🔹 Aşama 4 – Unit Testler ✅ TAMAMLANDI
- [x] `test_preprocessing.py`: metin temizleme testleri.
- [x] `test_embedding.py`: embedding üretme testleri.
- [x] `test_clustering.py`: clustering testleri.
- [x] `test_labeling.py`: kategori başlığı testleri.
- [x] Pipeline entegrasyon testi.

## 🔹 Aşama 5 – Multi-label Desteği ✅ TAMAMLANDI
- [x] `preprocessing.py` içinde öbek bazlı ayırma geliştir.
- [x] Kayıtlar birden fazla kategoriye atanabilsin.
- [x] Çıktı formatı: `kayıt_id → [kategori1, kategori2, ...]`.
- [x] Multi-label testleri.

## 🔹 Aşama 6 – Arayüz (Streamlit) ✅ TAMAMLANDI
- [x] `streamlit_app.py`: Streamlit arayüzü.
- [x] Dosya yükleme, dataset boyutu seçme.
- [x] Progress bar, sistem monitörü.
- [x] Sonuç tablosu, arama, export.
- [x] Grafikler (bar chart, pie chart).
- [x] **VRAM kullanım göstergesi ekleme** (pynvml)

## 🔹 Aşama 7 – Full Veri İşleme (Production) ✅ TAMAMLANDI
- [x] 722k satır embedding çıkar (batch işleme).
- [x] Clustering + kategori başlıkları üret.
- [x] Nihai kategori sözlüğünü kaydet.
- [x] Tüm veriyi etiketleyip export et.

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

## 🔹 Aşama 9 – İyileştirme & Finalizasyon ✅ TAMAMLANDI
- [x] LLM kategori başlıklarını gözden geçir
- [x] Benzer başlıkları birleştir, gereksizleri temizle
- [x] Kategori sözlüğünü finalize et
- [x] Gerçek LLM ile kategori kalitesini artır
- [x] Final test ve optimizasyon

## 🔹 Aşama 10 – Model Test ve Optimizasyon ✅ TAMAMLANDI
- [x] Embedding modeli testleri (4 model)
  - [x] nomic-embed-text:latest
  - [x] mxbai-embed-large
  - [x] all-MiniLM-L6-v2
  - [x] sentence-transformers/all-mpnet-base-v2
- [x] LLM modeli testleri (9 model)
  - [x] mistral:latest
  - [x] llama3:latest
  - [x] gemma:latest
  - [x] mixtral:latest
  - [x] deepseek-llm:7b-chat
  - [x] nous-hermes2-mixtral:latest
  - [x] qwen2.5-coder:latest
  - [x] llava:latest
  - [x] gpt-oss:latest (en son)
- [x] Performance karşılaştırması
- [x] En iyi model kombinasyonu seçimi
- [ ] Final konfigürasyon

---

## 🔹 Test & Debug Kuralları
- Her aşamada ilgili modül için unit test yaz.
- `pytest` ile testleri düzenli çalıştır.
- `utils.py` içinde logger kullan, uzun açıklamalardan kaçın.
- Debug için Streamlit paneli opsiyonel.

---

## 🔹 Notlar
- Kod modüler olacak, her şey `main.py` içinde toplanmayacak.
- Cursor uzun uzun açıklama yapmasın, sadece ilgili çıktı veya kısa not versin.
- Tek kullanıcı kullanımı için tasarlandı.
