# Vatandaş Talepleri Analiz Yazılımı - Teknik Açıklama

## 📊 Veri Seti Bilgileri
- **Toplam Kayıt Sayısı:** 722,054 vatandaş talebi
- **Veri Formatı:** Parquet dosyası
- **Ana Sütun:** `ACIKLAMA` (vatandaş taleplerinin metin açıklamaları)

## 🏗️ Yazılım Mimarisi

### Modüler Yapı
```
src/
├── main.py              # Ana pipeline kontrolü
├── data_loader.py        # Veri yükleme ve hazırlama
├── preprocessing.py      # Metin temizleme ve işleme
├── embedding.py         # Embedding modeli yönetimi
├── clustering.py        # FAISS + KMeans clustering
├── labeling.py          # LLM ile kategori etiketleme
├── visualization.py     # Streamlit arayüzü
└── utils.py             # Yardımcı fonksiyonlar
```

## 🔄 İşlem Akışı (Pipeline)

### 1. Veri Yükleme (`data_loader.py`)
**Teknoloji:** Pandas, Parquet
**Sınıf:** `DataLoader`

```python
def load_parquet(file_path: str, sample_size: Optional[int] = None) -> pd.DataFrame
```

**Yapılan İşlemler:**
- Parquet dosyasından veri okuma
- İsteğe bağlı örnekleme (sample_size parametresi)
- Veri kalitesi kontrolü
- Boş kayıtları filtreleme

**Çıktı:** Temizlenmiş DataFrame

### 2. Metin Ön İşleme (`preprocessing.py`)
**Teknoloji:** NLTK, Regex, Pandas
**Sınıf:** `TextPreprocessor`

```python
def preprocess_texts(texts: List[str]) -> List[str]
def split_sentences(text: str) -> List[str]
def extract_keywords(text: str) -> List[str]
```

**Yapılan İşlemler:**
- **Metin Temizleme:**
  - Türkçe karakter normalizasyonu
  - Özel karakterlerin temizlenmesi
  - Fazla boşlukların düzeltilmesi
  - Sayı ve tarih formatlarının standartlaştırılması

- **Cümle Bölme:**
  - Uzun metinleri cümlelere ayırma
  - Noktalama işaretlerine göre bölme
  - Minimum/maksimum uzunluk kontrolü

- **Anahtar Kelime Çıkarma:**
  - Stop word'lerin çıkarılması
  - Türkçe kök bulma (stemming)
  - En önemli kelimelerin belirlenmesi

**Çıktı:** Temizlenmiş ve işlenmiş metin listesi

### 3. Embedding Üretimi (`embedding.py`)
**Teknoloji:** Ollama, Sentence-Transformers, OpenAI API
**Sınıf:** `EmbeddingGenerator`

```python
def initialize_model() -> bool
def generate_embedding(text: str) -> np.ndarray
def generate_batch_embeddings(texts: List[str]) -> np.ndarray
```

**Desteklenen Modeller:**
- **Ollama:** `nomic-embed-text:latest`, `all-minilm:latest`
- **Sentence-Transformers:** `all-MiniLM-L6-v2`, `paraphrase-multilingual-MiniLM-L12-v2`
- **OpenAI:** `text-embedding-ada-002`
- **Dummy:** Test amaçlı rastgele vektörler

**Yapılan İşlemler:**
- Model başlatma ve yapılandırma
- Tekil metin embedding üretimi
- Toplu embedding üretimi (batch processing)
- Vektör boyut kontrolü ve normalizasyon

**Çıktı:** Numpy array (n_samples x embedding_dimension)

### 4. Clustering (`clustering.py`)
**Teknoloji:** FAISS, Scikit-learn, CUDA
**Sınıf:** `ClusterAnalyzer`

```python
def perform_clustering(embeddings: np.ndarray, n_clusters: int) -> np.ndarray
def _faiss_kmeans(embeddings: np.ndarray, n_clusters: int) -> np.ndarray
```

**Algoritma Seçimi:**
- **Küçük Veri Setleri (<100K):** Scikit-learn KMeans (CPU)
- **Büyük Veri Setleri (>100K):** FAISS KMeans (GPU)

**Yapılan İşlemler:**
- **GPU Kontrolü:** CUDA desteği kontrolü
- **FAISS Index Oluşturma:** GPU'da hızlı arama indeksi
- **KMeans Clustering:** Embedding'leri gruplara ayırma
- **Cluster Assignment:** Her metni en yakın cluster'a atama
- **Centroid Hesaplama:** Cluster merkezlerinin belirlenmesi

**Çıktı:** Cluster etiketleri (n_samples,)

### 5. Kategori Etiketleme (`labeling.py`)
**Teknoloji:** Ollama, OpenAI API
**Sınıf:** `CategoryLabeler`

```python
def label_all_clusters(cluster_data: Dict) -> Dict
def _generate_category_prompt(cluster_info: Dict) -> str
def _parse_llm_response(response: str) -> Dict
```

**Desteklenen LLM Modelleri:**
- **Ollama:** `mistral:latest`, `llama3:latest`, `gemma:latest`, `mixtral:latest`, `gpt-oss:latest`
- **OpenAI:** `gpt-3.5-turbo`, `gpt-4`

**Yapılan İşlemler:**
- **Cluster Analizi:** Her cluster için temsili metinlerin belirlenmesi
- **Prompt Oluşturma:** LLM için kategori üretim promptu
- **LLM Çağrısı:** Kategori isimlerinin üretilmesi
- **Response Parsing:** LLM yanıtının işlenmesi
- **Kategori Atama:** Her metne kategori etiketinin verilmesi

**Prompt Örneği:**
```
Aşağıdaki vatandaş taleplerini analiz ederek tek bir kategori ismi üret:

Talepler:
- "Sokakta çukur var, araç geçemiyor"
- "Yol bozuk, tamir edilsin"
- "Kaldırım taşları eksik"

Kategori: [LLM burada kategori üretir]
```

**Çıktı:** Kategori etiketli DataFrame

### 6. Sonuç Görselleştirme (`visualization.py`)
**Teknoloji:** Streamlit, Plotly, Pandas
**Sınıf:** `ResultVisualizer`

```python
def create_category_chart(df: pd.DataFrame) -> None
def create_pie_chart(df: pd.DataFrame) -> None
def create_search_interface(df: pd.DataFrame) -> None
```

**Yapılan İşlemler:**
- **Bar Chart:** Kategori dağılımı
- **Pie Chart:** Kategori oranları
- **Arama Arayüzü:** Kategori ve metin arama
- **Veri Export:** CSV/Parquet formatında indirme

## 🚀 Ana Pipeline (`main.py`)
**Sınıf:** `VatandasAnalysisPipeline`

```python
def run_pipeline(data_path: str, enable_multi_label: bool = False) -> Dict
```

**İşlem Sırası:**
1. **Konfigürasyon Yükleme:** Model ve parametre ayarları
2. **Veri Yükleme:** Parquet dosyasından veri okuma
3. **Ön İşleme:** Metin temizleme ve hazırlama
4. **Embedding:** Metinleri vektörlere dönüştürme
5. **Clustering:** Benzer metinleri gruplama
6. **Etiketleme:** LLM ile kategori üretme
7. **Sonuç Döndürme:** İşlenmiş veri ve istatistikler

## ⚙️ Konfigürasyon Sistemi

```python
config = {
    'data': {
        'sample_size': 5000,  # Test için örnekleme
        'min_text_length': 10
    },
    'embedding': {
        'model_type': 'ollama',
        'model_name': 'nomic-embed-text:latest',
        'batch_size': 32
    },
    'clustering': {
        'method': 'kmeans',
        'n_clusters': 20,
        'use_gpu': True
    },
    'labeling': {
        'llm_model': 'ollama',
        'model_name': 'mistral:latest'
    }
}
```

## 🎯 Kategori Oluşturma Süreci

### 1. Embedding Üretimi
- Her vatandaş talebi → 768 boyutlu vektör
- Benzer içerikli talepler → yakın vektörler

### 2. Clustering
- KMeans algoritması ile gruplama
- GPU hızlandırması ile hızlı işlem
- Her grup → bir cluster

### 3. LLM Etiketleme
- Her cluster için temsili metinler seçilir
- LLM'e prompt gönderilir
- LLM kategori ismi üretir
- Tüm cluster üyelerine aynı kategori atanır

### 4. Sonuç
- Her vatandaş talebi → bir kategori
- Kategoriler: "Yol Tamiri", "Aydınlatma", "Çevre Temizliği" vb.

## 📈 Performans Optimizasyonları

### GPU Kullanımı
- **FAISS:** GPU'da hızlı similarity search
- **CUDA:** Paralel işlem hızlandırması
- **VRAM:** 20GB GPU belleği kullanımı

### Batch Processing
- Embedding üretimi toplu olarak
- Bellek verimli işlem
- Paralel LLM çağrıları

### Caching
- Embedding'lerin diskte saklanması
- Cluster sonuçlarının önbelleğe alınması
- Tekrar işlemlerin önlenmesi

## 🔧 Test ve Kalite Kontrolü

### Unit Testler
- Her modül için ayrı test dosyaları
- `tests/` klasöründe test suite
- Mock verilerle test

### Kalite Metrikleri
- **Hız:** Kayıt/saniye
- **VRAM Kullanımı:** GPU bellek takibi
- **Kategori Kalitesi:** LLM çıktı değerlendirmesi
- **Tutarlılık:** Benzer metinlerin aynı kategoride olması

## 📊 Çıktı Formatları

### Parquet Dosyaları
- `results_{model}.parquet`: Tüm sonuçlar
- `final_results.parquet`: Son işlenmiş veri

### JSON Dosyaları
- `categories_{model}.json`: Kategori detayları
- `llm_category_comparison.json`: Model karşılaştırması

### CSV Dosyaları
- `categories_{model}.csv`: Kategori listesi
- `category_dictionary.csv`: Kategori sözlüğü

## 🎨 Streamlit Arayüzü

### Özellikler
- **Dosya Yükleme:** Parquet dosyası seçimi
- **Parametre Ayarları:** Cluster sayısı, model seçimi
- **Gerçek Zamanlı Monitoring:** CPU, RAM, GPU, VRAM
- **Sonuç Görselleştirme:** Grafikler ve tablolar
- **Arama ve Filtreleme:** Kategori ve metin arama
- **Veri Export:** Sonuçları indirme

### Sistem Monitoring
- CPU kullanımı
- RAM kullanımı
- GPU sıcaklığı
- VRAM kullanımı
- İşlem süreleri

## 🔄 Çalışma Akışı Özeti

1. **722,054 vatandaş talebi** → Parquet dosyasından okunur
2. **Metin temizleme** → Türkçe karakterler, özel karakterler düzeltilir
3. **Embedding üretimi** → Her metin 768 boyutlu vektöre dönüştürülür
4. **Clustering** → Benzer metinler gruplandırılır (20 cluster)
5. **LLM etiketleme** → Her grup için kategori ismi üretilir
6. **Sonuç görselleştirme** → Streamlit arayüzünde gösterilir

**Sonuç:** Her vatandaş talebi otomatik olarak anlamlı bir kategoriye atanır ve analiz edilebilir hale gelir.
