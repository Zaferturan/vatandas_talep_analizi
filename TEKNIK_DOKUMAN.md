# TEKNİK DOKÜMANTASYON: VATANDAŞ TALEPLERİ ZERO-SHOT KATEGORİZASYON SİSTEMİ

## 📋 GENEL BAKIŞ

Bu proje, Bursa Nilüfer Belediyesi'ne gelen 720.000 vatandaş talebini **Zero-Shot Learning** yöntemiyle otomatik olarak kategorize etmeyi amaçlamaktadır.

### Temel Yaklaşım
- **Yöntem:** Zero-Shot Classification (Önceden eğitim olmadan sınıflandırma)
- **Model Türü:** Lokal LLM'ler (Ollama üzerinden)
- **İşlem Stratejisi:** Senkron, sıralı işleme (tek kayıt/istek)
- **Hedef:** 720k kayıt için en hızlı ve en kaliteli modeli bulmak

---

## 🏗️ MİMARİ

```
┌─────────────────┐
│  ACIKLAMALAR    │
│  .parquet       │  ← 720k kayıt
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Python Script  │  ← test_top3_models.py
│  (Ana İşlem)    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Ollama API     │  ← HTTP POST (localhost:11434)
│  (LLM Server)   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  GPU Memory     │  ← NVIDIA RTX 4000 Ada (20GB)
│  Model Loading  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  CSV Output     │  ← Kategorize edilmiş sonuçlar
└─────────────────┘
```

---

## 🔧 DONANIM KAYNAKLARI

### GPU [[memory:9119016]]
```
Model: NVIDIA RTX 4000 Ada Generation
VRAM: 20.475 MB (20 GB)
CUDA: 12.9
Driver: 575.57.08
```

**Kullanım:**
- Model yükleme: ~3-8 GB (modele göre değişir)
- İnference sırasında: %40-60 GPU Utilization
- Sistem grafikleri: ~1 GB

### RAM
```
Toplam: 125 GB
Kullanılabilir: ~109 GB
Kullanım: ~8 GB (sistem + script)
```

**Kullanım:**
- Python process: ~2-3 GB
- Pandas DataFrame (10k kayıt): ~50-100 MB
- Ollama server: ~500 MB
- Sistem: ~5 GB

### CPU
```
Thread: 4 (Ollama ayarında)
```

---

## 📦 PYTHON STACK

### Temel Kütüphaneler

```python
pandas==2.x          # Veri yükleme ve işleme
requests==2.x        # Ollama API iletişimi
tqdm==4.x            # İlerleme çubuğu
pathlib              # Dosya yolu yönetimi (stdlib)
time                 # Zaman ölçümü (stdlib)
datetime             # Timestamp (stdlib)
```

### Veri Formatları
- **Input:** Parquet (Apache Arrow tabanlı, sıkıştırılmış)
- **Output:** CSV (UTF-8 encoding)

---

## 🔄 İŞLEM AKIŞI

### 1. Veri Yükleme

```python
df = pd.read_parquet('data/ACIKLAMALAR.parquet')
df = df.dropna(subset=['ACIKLAMA'])
test_df = df.sample(n=10000, random_state=42).reset_index(drop=True)
```

**Neler Oluyor:**
- Parquet dosyası bellekte DataFrame'e yüklenir
- `ACIKLAMA` kolonu boş olan satırlar temizlenir
- Rastgele 10.000 kayıt seçilir (reproducible: `random_state=42`)
- Index sıfırlanır

**Bellek kullanımı:** ~50-100 MB (10k kayıt için)

---

### 2. Prompt Oluşturma

```python
ZERO_SHOT_PROMPT = """Kategori belirle. SADECE kategori adını yaz, başka bir şey yazma!

ÖRNEKLER:
budama atıklarının alınması
inşaat atıklarının alınması
...

KURALLAR:
- Sadece tek satır kategori yaz
- Markdown kullanma (**, -, vb.)

Metin: {text}
Kategori:"""
```

**Prompt Stratejisi:**
1. **Görev tanımı:** "Kategori belirle"
2. **Örnekler:** 28 gerçek kategori örneği (few-shot guidance)
3. **Kurallar:** Format kısıtlamaları
4. **Template:** `{text}` placeholder ile dinamik enjeksiyon

**Prompt Engineering:**
- Temperature: 0.1 (düşük = deterministik çıktı)
- Max tokens: 50 (kısa kategoriler için yeterli)

---

### 3. Model İnference (Ollama API)

```python
response = requests.post(
    'http://localhost:11434/api/generate',
    json={
        'model': model_name,
        'prompt': prompt,
        'stream': False,
        'options': {
            'temperature': 0.1,
            'num_predict': 50,
            'num_gpu': 1,
            'num_thread': 4
        }
    },
    timeout=180
)
```

**API Detayları:**

| Parametre | Değer | Açıklama |
|-----------|-------|----------|
| `endpoint` | `/api/generate` | Ollama inference endpoint |
| `model` | `gemma:latest`, vb. | Model adı |
| `stream` | `False` | Tek seferde tüm yanıt |
| `temperature` | `0.1` | Düşük = tutarlı, yüksek = yaratıcı |
| `num_predict` | `50` | Maksimum token sayısı |
| `num_gpu` | `1` | GPU kullan |
| `num_thread` | `4` | CPU thread sayısı |
| `timeout` | `180` | 3 dakika timeout |

**HTTP Akışı:**
1. Python → HTTP POST → Ollama server
2. Ollama → Model GPU'ya yükle (ilk istek)
3. GPU → İnference çalıştır
4. Ollama → JSON response dön
5. Python → Parse ve kaydet

---

### 4. GPU İşlem Detayları

**Model Yükleme (İlk İstek):**
```
1. Ollama model dosyasını okur (~3-8 GB)
2. CUDA ile GPU VRAM'e yükler
3. KV-cache ve attention matrisleri için buffer ayırır
```

**İnference (Her İstek):**
```
1. Tokenization (CPU)
2. Embedding lookup (GPU)
3. Transformer layers (GPU - paralel)
4. Attention computation (GPU - CUDA kernels)
5. Output projection (GPU)
6. Sampling (CPU/GPU)
7. Detokenization (CPU)
```

**Parallellik:**
- Ollama tek istek = tek GPU inference
- Paralel istekler queue'da bekler
- Bu yüzden single-thread en hızlı (overhead yok)

---

### 5. Veri Kaydetme

```python
results.append({
    'id': idx,
    'model': model_name,
    'original_text': text,
    'category': category,
    'processing_time': round(elapsed, 3),
    'error': ""
})

results_df = pd.DataFrame(results)
results_df.to_csv(output_file, index=False, encoding='utf-8')
```

**Output Format:**

| Kolon | Tip | Açıklama |
|-------|-----|----------|
| `id` | int | DataFrame index |
| `model` | str | Model adı |
| `original_text` | str | Orijinal talep metni |
| `category` | str | LLM tarafından üretilen kategori |
| `processing_time` | float | İşlem süresi (saniye) |
| `error` | str | Hata mesajı (varsa) |

---

## 📊 TEST SONUÇLARI (10.000 KAYIT)

```
Model                               | Ort.Süre     | 720k         | Benzersiz
----------------------------------------------------------------------
qwen2.5:3b                          |      1.087s |        9.1g | 1586
gemma:latest                        |      2.431s |       20.3g | 5262
llama3.2:3b                         |      3.930s |       32.7g | 7799
nous-hermes2-mixtral:latest         |      8.165s |       68.0g | 1770
```

### Metrikler

**1. Ortalama Süre (sn/kayıt):**
- Her bir kaydın işlenme süresi
- Daha düşük = daha hızlı

**2. 720k Tahmini (gün):**
- 720.000 kayıt için toplam süre
- Hesaplama: `(720000 * avg_time) / 86400`

**3. Benzersiz Kategori:**
- Üretilen farklı kategori sayısı
- Çok düşük = aşırı genelleme
- Çok yüksek = aşırı detay

---

## 🎯 PERFORMANS OPTİMİZASYONLARI

### Denenen Yöntemler

#### ❌ 1. Paralel Processing (ThreadPoolExecutor)
```python
with ThreadPoolExecutor(max_workers=4) as executor:
    futures = [executor.submit(process_request, text) for text in texts]
```
**Sonuç:** Başarısız
- Ollama API tek GPU inference yapar
- Paralel istekler queue'da bekler
- Overhead yüzünden daha yavaş (23.5 sn vs 4.5 sn)

#### ❌ 2. vLLM (Batch Inference)
```python
from vllm import LLM
llm = LLM(model="meta-llama/Llama-3.2-3B-Instruct", 
          gpu_memory_utilization=0.6)
```
**Sonuç:** Kısmen başarılı
- HuggingFace gated model sorunları
- GPU memory management gerekli
- Batch processing avantajı var ama model erişimi zor

#### ✅ 3. Single-Thread Senkron İşlem
```python
for text in texts:
    response = requests.post(...)
```
**Sonuç:** En iyi
- Ollama mimarisi için optimize
- Overhead minimum
- Kararlı GPU kullanımı

---

## 🛠️ KURULUM VE ÇALIŞTIRMA

### 1. Gereksinimler

```bash
# Python virtual environment
python3 -m venv venv
source venv/bin/activate

# Kütüphaneler
pip install pandas pyarrow requests tqdm
```

### 2. Ollama Kurulumu

```bash
# Ollama server
curl -fsSL https://ollama.com/install.sh | sh

# Model indirme
ollama pull gemma:latest
ollama pull llama3.2:3b
ollama pull qwen2.5:3b
ollama pull nous-hermes2-mixtral:latest
```

### 3. Test Çalıştırma

```bash
source venv/bin/activate
python src/test_top3_models.py
```

**Çıktı:**
```
output/zero_shot_YYYYMMDD_HHMMSS/
├── zeroshot_gemma_latest.csv
├── zeroshot_llama3.2_3b.csv
├── zeroshot_qwen2.5_3b.csv
└── zeroshot_nous-hermes2-mixtral_latest.csv
```

---

## 🔍 SORUN GİDERME

### GPU Bellek Hatası
```bash
# Ollama'yı yeniden başlat
sudo systemctl restart ollama

# GPU'yu boşalt
pkill -f ollama
nvidia-smi  # Kontrol et
```

### Timeout Hataları
```python
# timeout değerini artır
timeout=180  # 3 dakika
timeout=300  # 5 dakika (büyük modeller için)
```

### Model Yüklenmiyor
```bash
# Model listesini kontrol et
ollama list

# Model yeniden indir
ollama pull <model_name>
```

---

## 📈 GELECEKTEKİ İYİLEŞTİRMELER

1. **Fine-tuning:** Gemma modelini etiketli veriyle eğit
2. **Batch Processing:** Ollama alternatifi (TGI, vLLM) dene
3. **Quantization:** 4-bit quantization ile hızlandırma
4. **Distributed:** Multi-GPU veya multi-node setup
5. **Caching:** Benzer talepler için cache mekanizması

---


---

**Son Güncelleme:** 10 Ekim 2025  
**Proje:** Bursa Nilüfer Belediyesi - Vatandaş Talep Analizi  
**Geliştirici:** Nilüfer Belediyesi Yapay Zeka Bürosu

