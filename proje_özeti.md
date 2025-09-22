# Vatandaş Talepleri Analiz Yazılımı – Proje Özeti

## 🎯 Amaç
- 10 yıllık (~800k satır) vatandaş taleplerinin `ACIKLAMA` sütununu analiz etmek.
- Tekrarlanan/benzer talepleri **embedding + clustering** yöntemiyle gruplamak.
- Otomatik olarak **kategori sözlüğü taslakları** çıkarmak.
- Tek bir kayıtta birden fazla konu varsa ayrı ayrı ele almak (**multi-label**).
- Çıktı: kategorize edilmiş dataset + kategori sözlüğü.

---
## ⚙️ Teknolojiler
- **Veri Formatı:** Parquet (küçük denemeler için CSV opsiyonel)  
- **Dil:** Python 3.10.12 (GPU uyumluluğu için)  
- **Ortam:** `venv` (proje klasörü içinde `/venv`)  
- **Embedding:**  
  - Yerel: Ollama modelleri (`mistral`, `llama3`, vb.) → **GPU hızlandırması kullanılacak (RTX 4000 Ada 20 GB)**  
  - Opsiyonel: OpenAI `text-embedding-3-large` (API, GPU kullanılmaz)  
- **Clustering:**  
  - FAISS → GPU sürümü (`faiss-gpu`) tercih edilecek.  
  - CPU sürümü (`faiss-cpu`) yedek olarak kullanılabilir.  
- **Çoklu Etiketleme:** cümle/öbek bölme + her öbeği ayrı embedding  
- **Arayüz:** Streamlit (progress bar, CPU/GPU/RAM/VRAM monitor, tablo, arama, export)  
- **Monitoring:** `psutil` + opsiyonel `pynvml` (GPU/VRAM takibi)  
- **Test & Debug:** pytest (unit test), utils.py içinde logger, gerekirse Streamlit debug paneli  
---

## 🧩 Mimari
Kod **modüler** olacak, her şey tek dosyada tutulmayacak:

/src
  ├── main.py            # Ana akış
  ├── data_loader.py     # Parquet/CSV okuma, batch işleme
  ├── preprocessing.py   # Metin temizleme, cümle/öbek bölme
  ├── embedding.py       # Embedding üretme (ollama / openai)
  ├── clustering.py      # FAISS + KMeans/HDBSCAN
  ├── labeling.py        # Cluster özetleme, kategori başlığı çıkarma
  ├── utils.py           # Log, timer, sistem bilgisi
  └── visualization.py   # Tablo/grafik (Streamlit)


---

## 🖥️ Çalışma Ortamı
- Proje **`/venv`** klasörü ile çalışacak.
- Başlatma için `start.sh` script’i olacak:
- Eğer GPU mevcutsa `faiss-gpu` kurulmalı, yoksa `faiss-cpu` tercih edilmeli.
- Ollama varsayılan olarak GPU hızlandırmasını kullanacak (RTX 4000 Ada desteklenecek).
- `utils.py` içine GPU/VRAM takibi için opsiyonel `pynvml` entegre edilebilir.
- Streamlit arayüzünde CPU, RAM ve GPU (VRAM) kullanım göstergeleri yer alacak.

#!/bin/bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

- `requirements.txt` içinde olacaklar:

pandas
pyarrow
faiss-cpu   # veya faiss-gpu
scikit-learn
streamlit
psutil
pytest

---

## 🔍 Test Stratejisi
- **Unit test**: `tests/` klasörü, pytest ile.
  - `test_preprocessing.py` → metin temizliği doğru mu?
  - `test_embedding.py` → dummy embedding çalışıyor mu?
  - `test_clustering.py` → küçük örnek dataset doğru clusterlanıyor mu?
- **Debug**:
  - `utils.py` içinde `logger` fonksiyonu
  - Streamlit arayüzünde opsiyonel debug panel

---

## 🚀 Yol Haritası
1. **Hazırlık**
   - Access verisini Parquet formatına çıkar (sadece `ID, ACIKLAMA`).
   - 10k satırlık küçük test dataset hazırla.
   - Proje klasörünü oluştur.

2. **Pipeline v1 (Konsol)**
   - Parquet dosyasını oku (Pandas).
   - Örnek 10k satır embedding çıkar (kullanıcı model seçebilsin).
   - FAISS ile index oluştur.
   - KMeans/HDBSCAN ile clustering yap.
   - Her cluster’dan örnek cümle seç ve LLM ile özet başlık üret.
   - Sonuçları JSON/CSV’ye kaydet (kategori sözlüğü taslağı).

3. **Pipeline v2 (Multi-label)**
   - Cümle/öbek bölme ekle.
   - Her öbeği ayrı embedding + clustering.
   - Çıktıyı “kayıt_id → kategori listesi” formatında tut.

4. **Arayüz (Streamlit)**
   - Dosya yükleme (Parquet seç).
   - Deneme dataset boyutu seçimi (örn. 10k / tümü).
   - Progress bar (% ilerleme, süre tahmini).
   - CPU/GPU/RAM kullanım göstergesi.
   - Kategoriler tablosu.
   - Arama kutusu (kelime ile filtreleme).
   - Export (CSV / Excel).
   - Opsiyonel grafikler (bar chart, word cloud).

5. **Full Veri İşleme**
   - Tüm 800k satır embedding çıkar (batch işleme ile).
   - Clustering + kategori başlıkları üret.
   - Nihai kategori sözlüğünü kaydet.
   - Tüm veriyi etiketleyip export et.

6. **İyileştirme**
   - LLM kategori başlıklarının tutarlılığını gözden geçir.
   - Benzer başlıkları birleştir, gereksizleri temizle.
   - Kategori sözlüğünü finalize et.

---

## 📦 Çıktılar
- **Kategori Sözlüğü Taslağı**: veriden otomatik çıkarılmış.
- **Kategorize Edilmiş Veri**: her kaydın yanında 1+ kategori etiketi.
- **Arayüz**: kullanıcı için basit dashboard.
