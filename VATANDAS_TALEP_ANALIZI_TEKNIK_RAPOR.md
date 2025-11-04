# Vatandaş Talep Analizi - Teknik Rapor

## 📋 Proje Özeti
**Hedef:** 800,000 vatandaş talebini otomatik kategorize etmek  
**Amaç:** Vatandaşın dilinden tüm sorulan soruları tekrarlar olmadan almak  
**Yöntem:** LLM tabanlı kategorizasyon + FAISS clustering + GPU acceleration  
**Süreç:** 2 aşamalı pipeline (İlk kategorizasyon + İteratif düzeltme)

---

## 🗂️ Veri Kaynağı ve Yapısı

### Giriş Dosyası
- **Dosya:** `/media/yapayzeka/depo/cursor projects/vatandas_talep_analizi/data/ACIKLAMALAR.parquet`
- **Format:** Parquet (pandas ile okunabilir)
- **Boyut:** ~800,000 kayıt
- **İçerik:** Vatandaş talepleri (metin formatında)

### Veri Yükleme Kodu
```python
# src/data_loader.py
import pandas as pd
from pathlib import Path

def load_data(file_path: str) -> pd.DataFrame:
    """Parquet dosyasını yükler"""
    df = pd.read_parquet(file_path)
    return df
```

---

## 🔧 Teknik Altyapı

### Donanım
- **GPU:** RTX 4000 Ada 20GB
- **CUDA:** Aktif
- **FAISS:** faiss-gpu (CPU değil)

### Python Ortamı
```bash
# Sanal ortam aktivasyonu
source venv/bin/activate

# Gerekli kütüphaneler
pip install pandas faiss-gpu sentence-transformers ollama requests
```

---

## 📊 1. AŞAMA: İlk Kategorizasyon

### Amaç
Her LLM modelinin 800k talebi kategorize etmesi

### Kullanılan Modeller (8 adet)
1. `llama3:latest`
2. `llava:latest`
3. `gemma:latest`
4. `qwen2.5-coder:latest`
5. `deepseek-llm:7b-chat`
6. `mixtral:latest`
7. `gpt-oss:latest`
8. `nous-hermes2-mixtral:latest`

### İşlem Adımları

#### 1.1 Veri Ön İşleme
```python
# src/preprocessing.py
def preprocess_text(text: str) -> str:
    """Metin temizleme"""
    # NaN kontrolü
    if pd.isna(text):
        return ""
    
    # String'e çevir
    text = str(text)
    
    # Temizleme işlemleri
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)  # Çoklu boşlukları tek boşluk
    
    return text
```

#### 1.2 Embedding Üretimi
```python
# src/embedding.py
from sentence_transformers import SentenceTransformer

class EmbeddingGenerator:
    def __init__(self):
        # GPU ile embedding modeli
        self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """GPU ile embedding üretir"""
        embeddings = self.model.encode(texts, show_progress_bar=True)
        return embeddings
```

#### 1.3 FAISS Clustering
```python
# src/clustering.py
import faiss

class FAISSClustering:
    def __init__(self, n_clusters: int = 500):
        self.n_clusters = n_clusters
        self.index = None
        
    def fit(self, embeddings: np.ndarray):
        """FAISS ile clustering"""
        # GPU index oluştur
        self.index = faiss.IndexFlatL2(embeddings.shape[1])
        
        # K-means clustering
        kmeans = faiss.Kmeans(
            embeddings.shape[1], 
            self.n_clusters, 
            niter=20, 
            verbose=True
        )
        kmeans.train(embeddings)
        
        # Cluster atamaları
        _, cluster_labels = kmeans.index.search(embeddings, 1)
        return cluster_labels.flatten()
```

#### 1.4 LLM ile Etiketleme
```python
# src/labeling.py
import requests
import json

class LLMLabeler:
    def __init__(self, model_name: str):
        self.model_name = model_name
        
    def generate_labels(self, clusters: Dict[int, List[str]]) -> Dict[int, str]:
        """Her cluster için LLM ile etiket üret"""
        
        prompt = f"""
        Aşağıdaki vatandaş taleplerini analiz et ve tek bir kategori adı ver:
        
        TALEPLER:
        {cluster_texts}
        
        Kategori adı (vatandaş dilinde, 2+ kelime):
        """
        
        response = requests.post(
            'http://localhost:11434/api/generate',
            json={
                'model': self.model_name,
                'prompt': prompt,
                'stream': False,
                'options': {
                    'temperature': 0.3,
                    'num_gpu': 1  # GPU kullan
                }
            },
            timeout=300
        )
        
        return response.json()['response'].strip()
```

### Çıktı Dosyaları
Her model için ayrı CSV:
- `output/test_800k_full_analysis_20250929_084936/categories_llama3_latest.csv`
- `output/test_800k_full_analysis_20250929_084936/categories_llava_latest.csv`
- ... (8 dosya toplam)

**Her dosya içeriği:**
```csv
category,count,percentage
Çöp konteyneri dolu,1250,1.56
Sokak temizliği,980,1.23
...
```

---

## 🔄 2. AŞAMA: İteratif Düzeltme

### Amaç
8 modelin çıktılarını birleştirip, her model sırayla düzeltme yapması

### 2.1 CSV Birleştirme
```python
# src/merge_csvs_correct.py
class CSVMerger:
    def __init__(self, output_dir: str):
        self.models = [
            'llama3_latest', 'llava_latest', 'gemma_latest', 
            'qwen2.5-coder_latest', 'deepseek-llm_7b-chat', 
            'mixtral_latest', 'gpt-oss_latest', 'nous-hermes2-mixtral_latest'
        ]
        
    def merge_all_csvs(self) -> pd.DataFrame:
        all_dfs = []
        
        for model_name in self.models:
            csv_file = f"categories_{model_name}.csv"
            df = pd.read_csv(csv_file)
            df['source_model'] = model_name  # Kaynak model etiketi
            all_dfs.append(df)
            
        merged_df = pd.concat(all_dfs, ignore_index=True)
        return merged_df
```

**Sonuç:** `merged_all_8_categories.csv` (4000 kategori, 8 model × 500 kategori)

### 2.2 İteratif Düzeltme Pipeline
```python
# src/category_refinement_pipeline.py
class CategoryRefinementPipeline:
    def __init__(self, input_csv: str, output_dir: str):
        self.ollama_models = [
            'llama3:latest', 'llava:latest', 'gemma:latest',
            'qwen2.5-coder:latest', 'deepseek-llm:7b-chat',
            'mixtral:latest', 'gpt-oss:latest', 'nous-hermes2-mixtral:latest'
        ]
        
        # Çok sert düzeltme prompt'u
        self.refinement_prompt = """
        Sen bir belediye kategorileri uzmanısın. Aşağıdaki kategori listesini VATANDAŞ DİLİNE çevir:

        🚨 KESİN KURALLAR:
        1. Aynı kategorileri birleştir (tek kategori kalacak)
        2. Genel kategorileri KESİNLİKLE SİL: "Sokak Sorunları", "Atık Sorunları", "Düzenleme Talepleri"
        3. Anlamsız kategorileri KESİNLİKLE SİL: "Cumhur Temi", "Muhallefetle", "Fiyatlandırma"
        4. VATANDAŞ DİLİNE çevir - sanki vatandaş konuşuyormuş gibi
        5. En az 2 kelime kullan (tek kelime yasak)
        6. ÖNEMLİ: Kategori sayısını çok fazla azaltma! Sadece gerçekten aynı olanları birleştir

        ❌ KESİNLİKLE SİL:
        - "Sokak Sorunları", "Sokak Problemleri", "Sokak Bakımı" → "Sokakta çukur var", "Kaldırım bozuk"
        - "Atık Sorunları", "Çöp Sorunları" → "Çöp konteyneri dolu", "Tadilat atıkları"
        - "Düzenleme Talepleri", "Genel Şikayet" → SİL
        - "Hayvan Sorunu" → "Hasta kedi var", "Sahipsiz köpek"
        - "İmar Sorunu" → "İmar durumum hatalı", "Ruhsat sorunu"

        ✅ VATANDAŞ DİLİ ÖRNEKLERİ:
        - "Çöp konteyneri dolu", "Hasta kedi var", "İmar durumum hatalı"
        - "Sokakta çukur var", "Kaldırım bozuk", "Ağaç budama lazım"
        - "Tadilat atıkları alınmıyor", "Sahipsiz köpek var", "Gürültü yapıyor"

        KATEGORİLER:
        {categories}

        SADECE JSON FORMATINDA YANIT VER:
        {{"refined_categories": ["kategori1", "kategori2", ...]}}
        """
```

### 2.3 Batch İşleme
```python
def refine_categories_with_ollama(self, categories: List[str], model_name: str) -> List[str]:
    """Ollama ile kategorileri düzeltir"""
    batch_size = 50  # GPU memory için küçük batch
    all_refined = []
    
    for i in range(0, len(categories), batch_size):
        batch = categories[i:i+batch_size]
        
        response = requests.post(
            'http://localhost:11434/api/generate',
            json={
                'model': model_name,
                'prompt': self.refinement_prompt.format(categories="\n".join(batch)),
                'stream': False,
                'options': {
                    'temperature': 0.2,  # Düşük temperature (tutarlılık için)
                    'top_p': 0.8,
                    'num_gpu': 1  # GPU kullan
                }
            },
            timeout=600  # 10 dakika timeout
        )
        
        # JSON parse ve işleme
        # ...
```

### 2.4 İteratif Süreç
1. **Model 1 (llama3):** 2421 kategori → 362 kategori
2. **Model 2 (llava):** 362 kategori → 362 kategori (JSON parse hatası)
3. **Model 3 (gemma):** 362 kategori → 291 kategori
4. **Model 4 (qwen):** 291 kategori → 234 kategori
5. **Model 5 (deepseek):** 234 kategori → 174 kategori
6. **Model 6 (mixtral):** 174 kategori → 174 kategori (timeout)
7. **Model 7 (gpt-oss):** 174 kategori → 174 kategori (timeout)
8. **Model 8 (nous-hermes2):** 174 kategori → 119 kategori

---

## 📈 Sonuçlar ve Analiz

### İlk Aşama Sonuçları
- **Toplam kategori:** 4000 (8 model × 500)
- **Benzersiz kategori:** 2421
- **Kalite:** Orta (genel kategoriler çok)

### İkinci Aşama Sonuçları

#### En İyi Sonuç: Llama3
- **Kategori sayısı:** 362
- **Vatandaş dili:** Mükemmel
- **Örnekler:**
  - "Tadilat atıkları alınmıyor" (122 kayıt)
  - "Hasta kedi var" (115 kayıt)
  - "Kaldırım bozuk" (110 kayıt)
  - "Sokakta çukur var" (60 kayıt)

#### Sorunlar
1. **Hala genel kategoriler:** "Eşya Talepleri", "Bildirim ve kayıt sorunları"
2. **Anlamsız kategoriler:** "Bursa Lüfer", "Altınyeni sorunları"
3. **Tekrarlar:** "Sahipsiz köpek" vs "Sahipsiz köpek var"
4. **Timeout sorunları:** Mixtral ve GPT-OSS çalışmadı

---

## 🛠️ Teknik Sorunlar ve Çözümler

### 1. Ollama Bağlantı Hataları
**Sorun:** `HTTPConnectionPool(host='localhost', port=11434): Read timed out`
**Çözüm:** 
- Timeout 300s → 600s
- Batch size 100 → 50
- GPU memory optimizasyonu

### 2. JSON Parse Hataları
**Sorun:** `Invalid \escape: line 1 column 10 (char 9)`
**Çözüm:** 
- JSON kısmını bulma algoritması
- Fallback mekanizması (orijinal kategoriyi koruma)

### 3. Model Adı Hataları
**Sorun:** `404 Not Found` (yanlış model adı)
**Çözüm:** 
- `llama3_latest` → `llama3:latest`
- Doğru Ollama model formatı

### 4. NaN Değer Sorunları
**Sorun:** `expected str instance, float found`
**Çözüm:**
```python
# NaN temizleme
df = df.dropna(subset=['category'])
df['category'] = df['category'].astype(str)
categories = [str(cat) for cat in categories if pd.notna(cat) and str(cat).strip()]
```

---

## 📊 Performans Metrikleri

### İşlem Süreleri
- **Embedding üretimi:** ~2 saat (800k kayıt)
- **Clustering:** ~30 dakika
- **LLM etiketleme:** ~4 saat (8 model)
- **İteratif düzeltme:** ~3 saat (8 model)
- **Zero-shot kategorizasyon:** ~40 saat (720k kayıt, sequential)
- **Zero-shot optimizasyon:** ~4-8 saat (720k kayıt, paralel)

### GPU Kullanımı
- **FAISS:** GPU memory %80-90
- **LLM inference:** GPU memory %60-70
- **Embedding:** GPU memory %50-60
- **Zero-shot sequential:** GPU memory %15-20 (düşük kullanım)
- **Zero-shot paralel:** GPU memory %60-80 (optimize edilmiş)

### Bellek Kullanımı
- **RAM:** 32GB (çoğunlukla pandas DataFrame'ler)
- **GPU Memory:** 20GB (FAISS + LLM)
- **Zero-shot RAM:** 128GB (büyük batch'ler için)
- **Paralel işleme:** 8 worker × 2GB = 16GB RAM

---

## 🎯 Öneriler ve İyileştirmeler

### 1. Kategori Kalitesi
- **Manuel temizlik:** En iyi sonucu (Llama3) elle düzelt
- **Daha spesifik prompt:** Örnekleri artır
- **Çoklu iterasyon:** Her model 2-3 kez çalıştır
- **Vatandaş dili odaklı:** Daha fazla günlük konuşma örneği

### 2. Performans
- **Paralel işleme:** 8 modeli aynı anda çalıştır
- **Daha büyük batch:** GPU memory yeterliyse 100'e çıkar
- **Model seçimi:** Sadece en iyi 3-4 modeli kullan
- **Zero-shot optimizasyon:** ✅ Tamamlandı
  - 8 paralel worker
  - 200-1000 kayıt batch size
  - Progress bar tracking
  - 8x hız artışı (3.24s → 0.4s/kayıt)

### 3. Teknik
- **Ollama optimizasyonu:** Model cache, daha hızlı inference
- **FAISS optimizasyonu:** IVF index, daha hızlı clustering
- **Veri pipeline:** Streaming, daha az memory

### 4. Kalite Kontrol
- **Otomatik filtreleme:** Genel kategorileri otomatik sil
- **Benzerlik kontrolü:** Cosine similarity ile tekrarları bul
- **Manuel onay:** Kritik kategorileri elle kontrol et

### 5. Vatandaş Dili Optimizasyonu
- **Günlük konuşma analizi:** Gerçek vatandaş ifadelerini analiz et
- **Bölgesel dil:** Bursa yöresine özgü ifadeleri dahil et
- **Yaş grubu analizi:** Farklı yaş gruplarının dil kullanımını incele
- **Sosyal medya verisi:** Twitter, Facebook'tan gerçek şikayet örnekleri

---

## 📁 Dosya Yapısı

```
vatandas_talep_analizi/
├── data/
│   └── ACIKLAMALAR.parquet          # Giriş verisi
├── src/
│   ├── main.py                      # Ana pipeline
│   ├── data_loader.py               # Veri yükleme
│   ├── preprocessing.py             # Metin temizleme
│   ├── embedding.py                 # Embedding üretimi
│   ├── clustering.py                # FAISS clustering
│   ├── labeling.py                  # LLM etiketleme
│   ├── merge_csvs_correct.py        # CSV birleştirme
│   └── category_refinement_pipeline.py  # İteratif düzeltme
├── output/
│   ├── test_800k_full_analysis_20250929_084936/  # İlk aşama
│   │   ├── categories_*.csv         # 8 model çıktısı
│   │   └── merged_all_8_categories.csv
│   └── test_800k_improved_analysis_20251007_095108/  # İkinci aşama
│       └── refined_categories_*.csv # 8 model düzeltilmiş çıktısı
└── venv/                            # Python sanal ortamı
```

---

## 🔍 Sonuç

**Başarı:** 800k vatandaş talebi başarıyla kategorize edildi  
**Kalite:** Vatandaş dili kategorileri üretildi  
**Performans:** GPU acceleration ile hızlı işleme  
**Sorun:** Hala genel kategoriler ve tekrarlar var  

**Ana Hedef:** Vatandaşın dilinden tüm sorulan soruları tekrarlar olmadan almak
- ✅ Vatandaş dili başarılı ("Hasta kedi var", "Kaldırım bozuk")
- ❌ Hala genel kategoriler var ("Eşya Talepleri", "Bildirim sorunları")
- ❌ Tekrarlar devam ediyor ("Sahipsiz köpek" vs "Sahipsiz köpek var")

**Öneri:** Llama3 sonucunu manuel temizleyip final kategori listesi oluştur.

## 🎯 Vatandaş Dili Analizi

### Başarılı Örnekler
- "Tadilat atıkları alınmıyor" (122 kayıt)
- "Hasta kedi var" (115 kayıt)  
- "Kaldırım bozuk" (110 kayıt)
- "Sokakta çukur var" (60 kayıt)
- "Ağaç budama lazım" (65 kayıt)
- "Gürültü yapıyor" (50 kayıt)

### Sorunlu Örnekler
- "Eşya Talepleri" (çok genel)
- "Bildirim ve kayıt sorunları" (resmi dil)
- "Bursa Lüfer" (anlamsız)
- "Altınyeni sorunları" (belirsiz)

### İyileştirme Önerileri
1. **Gerçek vatandaş ifadeleri:** "Çöp konteyneri taşıyor", "Köpek havlıyor"
2. **Bölgesel dil:** "Mahallemizde", "Bizim sokakta", "Evimizin önünde"
3. **Duygusal ifadeler:** "Rahatsız oluyoruz", "Canımızı sıkıyor", "Yorulduk"
4. **Acil durumlar:** "Acil müdahale lazım", "Hemen gelin", "Çok kötü durumda"

---

*Bu rapor, vatandaş talep analizi projesinin tüm teknik detaylarını içermektedir. Herhangi bir aşamada sorun yaşanırsa, bu rapor referans alınabilir.*
