PROJE: Vatandaş Talep Analizi - Zero-Shot Kategorizasyon
🎯 HEDEF
720,000 vatandaş talebini tek tek işleyerek, her biri için vatandaş dilinde kategori üretmek.
📊 MEVCUT DURUM
    • Veri: /media/yapayzeka/depo/cursor projects/vatandas_talep_analizi/data/ACIKLAMALAR.parquet 
    • Format: Parquet dosyası, tek kolon: ACIKLAMA 
    • Kayıt sayısı: ~720,000 
    • GPU: RTX 4000 Ada 20GB (CUDA aktif) 
    • Ollama: localhost:11434 (çalışıyor) 
🚀 YENİ YAKLAŞIM: Zero-Shot Classification
Neden Bu Yaklaşım?
    • ✅ Her kayıt için benzersiz kategori 
    • ✅ Vatandaş dili garantili 
    • ✅ Clustering hatası yok 
    • ✅ Tekrarlar sonradan temizlenebilir 
İşlem Akışı
1. Parquet dosyasını oku (720k kayıt)
2. Her kayıt için:
   a. LLM'e gönder
   b. Vatandaş dilinde kategori al
   c. CSV'ye yaz (checkpoint)
3. Tüm kategorileri embedding'e çevir
4. Cosine similarity ile benzerleri grupla
5. Final kategori listesi çıkar
📝 GÖREV: Python Script Yaz
Script Gereksinimleri
1. Dosya Yapısı
src/
├── zero_shot_categorization.py    # Ana script
├── similarity_cleanup.py           # Benzerlik temizliği
└── utils.py                        # Yardımcı fonksiyonlar

output/
└── zero_shot_[timestamp]/
    ├── categories_raw.csv          # Ham kategoriler
    ├── categories_cleaned.csv      # Temizlenmiş
    └── checkpoint_[batch].csv      # Her 10k kayıtta checkpoint
2. Ana Script: zero_shot_categorization.py
Gereksinimler:
    • Parquet dosyasını pandas ile oku 
    • Batch processing (10,000 kayıt/batch) + checkpoint 
    • Her kayıt için Ollama API çağrısı 
    • Progress bar (tqdm) 
    • Error handling (API timeout, JSON parse hatası) 
    • CSV'ye sürekli yaz (memory overflow önleme) 
LLM Prompt:
CATEGORIZATION_PROMPT = """Sen bir vatandaş talep analiz uzmanısın. Aşağıdaki vatandaş talebini oku ve AYNEN vatandaşın söylediği gibi özetle.

KURALLAR:
1. Vatandaşın ne dediğini AYNEN yaz (resmi dil kullanma)
2. En fazla 8 kelime kullan
3. Gereksiz kelimeler atma (örn: "talep", "rica", "gerekmektedir")
4. Asıl sorunu belirt

ÖRNEKLER:
- "Yoldaki çukuru tamir edin aracım zarar gördü" → "Yoldaki çukur aracıma zarar verdi"
- "Budama atıklarının toplanması talebi" → "Budama atıkları toplanmalı"
- "Başıboş köpekler var akşam saldırdılar" → "Başıboş köpekler saldırıyor"
- "3 gündür çöpler toplanmıyor" → "Çöpler 3 gündür alınmıyor"

VATANDAŞ TALEBİ:
{text}

KATEGORİ (sadece kategori adını yaz, başka hiçbir şey yazma):
"""
API Ayarları:
ollama_config = {
    'model': 'llama3.2:latest',  # En hızlı model
    'options': {
        'temperature': 0.1,      # Düşük (tutarlılık için)
        'num_predict': 20,       # Maks 20 token (8 kelime)
        'num_gpu': 1,            # GPU kullan
        'num_thread': 4          # CPU thread
    },
    'timeout': 30                # 30 saniye timeout
}
Batch Processing:
BATCH_SIZE = 10000              # Her 10k kayıtta checkpoint
CHECKPOINT_INTERVAL = 1000      # Her 1k kayıtta progress kaydet
Error Handling:
    • API timeout → 3 kez dene, sonra "HATA: Timeout" yaz 
    • JSON parse hatası → "HATA: Parse Error" yaz 
    • Boş response → "HATA: Boş Cevap" yaz 
    • Hataları ayrı log dosyasına yaz 
3. Benzerlik Temizliği: similarity_cleanup.py
Amaç: Aynı anlamdaki kategorileri birleştir
Algoritma:
1. Tüm kategorileri yükle
2. Sentence-transformers ile embedding oluştur
3. Cosine similarity matris hesapla
4. Similarity > 0.85 olanları grupla
5. Her grupta en sık olanı seç (veya en kısa olanı)
6. Mapping tablosu oluştur
7. Temizlenmiş CSV yaz
Örnek:
"Çöpler 3 gündür alınmıyor" (100 kayıt)
"Çöp 2 haftadır alınmıyor" (50 kayıt)
→ Similarity: 0.91
→ Birleştir: "Çöpler alınmıyor" (150 kayıt)
4. Yardımcı Fonksiyonlar: utils.py
Fonksiyonlar:
    • load_parquet(file_path) → DataFrame döndür 
    • clean_text(text) → NaN kontrolü, strip, normalize 
    • save_checkpoint(data, batch_num) → CSV kaydet 
    • estimate_time_remaining(processed, total, elapsed) → Kalan süre tahmini 
    • create_output_dir() → Timestamp'li klasör oluştur 
🔧 TEKNİK DETAYLAR
Memory Yönetimi
# Tüm veriyi memory'de tutma!
# Batch'ler halinde işle ve CSV'ye yaz

for i in range(0, len(df), BATCH_SIZE):
    batch_df = df.iloc[i:i+BATCH_SIZE]
    
    # Batch işle
    results = process_batch(batch_df)
    
    # CSV'ye append et (header sadece ilk batch'te)
    results.to_csv(output_file, mode='a', header=(i==0))
    
    # Memory'den sil
    del batch_df, results
    gc.collect()
Parallelization
# Ollama tek model instance, parallelization gereksiz
# Sequential işle ama async yapabilirsin (opsiyonel)

# Basit versiyon:
for text in texts:
    category = call_ollama(text)
    
# Async versiyon (daha hızlı):
async def process_texts(texts):
    tasks = [call_ollama_async(text) for text in texts]
    return await asyncio.gather(*tasks)
Progress Tracking
from tqdm import tqdm
import time

total = len(df)
pbar = tqdm(total=total, desc="Kategorilendirme")

for i, row in df.iterrows():
    category = process_row(row)
    pbar.update(1)
    
    # Her 1000 kayıtta istatistik göster
    if i % 1000 == 0:
        elapsed = time.time() - start_time
        remaining = estimate_time_remaining(i, total, elapsed)
        pbar.set_postfix({
            'Hız': f'{i/elapsed:.1f} kayıt/sn',
            'Kalan': f'{remaining:.1f} saat'
        })
📈 BEKLENEN PERFORMANS
Süre Tahmini
720,000 kayıt × 2 saniye/kayıt = 1,440,000 saniye = 400 saat = 16.6 gün
Optimizasyonlar:
    1. llama3.2:latest kullan (en hızlı model) → 0.5 sn/kayıt 
    2. num_predict=20 (sadece 8 kelime) → 0.3 sn/kayıt 
    3. GPU acceleration → 0.2 sn/kayıt 
Optimized tahmin:
720,000 × 0.2 sn = 144,000 sn = 40 saat ≈ 1.6 gün
Kategori Sayısı Tahmini
    • Başlangıç: ~400,000 benzersiz kategori (tahmin) 
    • Benzerlik temizliği sonrası: ~50,000 - 100,000 kategori 
🎨 ÇIKTI FORMATI
categories_raw.csv
id,original_text,category,processing_time,error
1,"Demirci mah... çukurları tamir edin","Yoldaki çukur aracıma zarar verdi",0.23,
2,"Çamlıca Mah... budama atıkları","Budama atıkları toplanmalı",0.19,
...
categories_cleaned.csv
category,count,percentage,similar_to
"Budama atıkları toplanmalı",15234,2.12,
"Başıboş köpekler saldırıyor",8765,1.22,
"Çöpler alınmıyor",7543,1.05,"Çöpler 3 gündür alınmıyor,Çöp toplanmıyor"
...
statistics.json
{
  "total_records": 720000,
  "processed_records": 720000,
  "errors": 342,
  "unique_categories_raw": 425678,
  "unique_categories_cleaned": 67890,
  "processing_time_hours": 38.5,
  "avg_time_per_record": 0.19
}
⚠️ ÖNEMLI NOTLAR
    1. Checkpoint Sistemi ZORUNLU
        ◦ Her 10k kayıtta checkpoint kaydet 
        ◦ Script crash olursa kaldığı yerden devam etsin 
        ◦ checkpoint_[batch_num].csv dosyaları 
    2. Error Handling
        ◦ API timeout'ları logla 
        ◦ JSON parse hataları logla 
        ◦ Hatalı kayıtları atla, devam et 
        ◦ En son error_log.txt oluştur 
    3. Memory Management
        ◦ Tüm veriyi RAM'e yükleme 
        ◦ Batch'ler halinde işle 
        ◦ Her batch sonrası gc.collect() 
    4. Model Seçimi
        ◦ llama3.2:latest en hızlı 
        ◦ llama3:latest daha kaliteli ama yavaş 
        ◦ Test için 1000 kayıt ile her ikisini dene 
🏃 ÇALIŞTIRMA
# 1. Script'i çalıştır
cd /media/yapayzeka/depo/cursor\ projects/vatandas_talep_analizi
source venv/bin/activate

# 2. Ana işlem
python src/zero_shot_categorization.py --batch_size 10000 --model llama3.2:latest

# 3. Benzerlik temizliği
python src/similarity_cleanup.py --input output/zero_shot_[timestamp]/categories_raw.csv

# 4. İstatistikler
python src/generate_statistics.py
✅ BAŞARI KRİTERLERİ
    1. ✅ 720,000 kayıt işlendi 
    2. ✅ Her kayıt için kategori üretildi 
    3. ✅ Kategoriler vatandaş dilinde 
    4. ✅ Checkpoint sistemi çalışıyor 
    5. ✅ Error rate < %1 
    6. ✅ Benzerlik temizliği yapıldı 
    7. ✅ Final kategori sayısı: 50,000 - 100,000 arası 

🔄 CURSOR'A VERECEĞİN PROMPT
Cursor'a şunu söyle:
"Yukarıdaki dokümanı oku ve şu 3 Python script'i yaz:
    1. zero_shot_categorization.py - Ana script (tüm detaylar dokümanda) 
    2. similarity_cleanup.py - Benzerlik temizliği script'i 
    3. utils.py - Yardımcı fonksiyonlar 
Tüm gereksinimleri dokümandaki gibi uygula:
    • Batch processing + checkpoint 
    • Error handling 
    • Progress bar 
    • Memory management 
    • Ollama API kullan (llama3.2:latest) 
    • Output format tam dokümandaki gibi 
Script'ler production-ready olmalı, comment'li ve test edilebilir olmalı."

NOT: Bu dokümandaki TÜM detayları Cursor'a ver. Cursor bu bilgilerle tam çalışan kod yazabilir!
 
