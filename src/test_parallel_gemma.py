import pandas as pd
import requests
import time
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

ZERO_SHOT_PROMPT = """Vatandaş talebini kategorize et. Kısa ve net kategori yaz.

DOĞRU ÖRNEKLER:
"budama atıklarının alınması"
"inşaat atıklarının alınması"  
"kullanılmayan ev eşyalarının alınması"
"çöplerin alınmaması şikayeti"
"çöp konteyneri bakım talebi"
"çöp konteyner yıkama talebi"
"sahipsiz hayvan alınması"
"park bahçe bakımı"
"kaldırım işgali"
"sokaklar kirli"
"sıhhi tesisat arızası"
"ot biçilmesi"
"sosyal yardım talebi"
"hız kesici talebi"
"taşınmaz ile ilgili teknik bilgi talebi"
"engelli aracı tamiri talebi"
"ilaçlama talebi"
"geri dönüşüm poşet/kutu talebi"
"reklam/tabela şikayeti"
"yol bakım/onarım talebi"
"yol sulama aracı talebi"
"yol aydınlatması talebi"
"işletme ruhsatı ile ilgili ihbar"
"personel ile ilgili şikayet"
"komşuların hayvan beslemi ile ilgili şikayet"
"kaçak yapı ihbarı"
"ağaç kesim ihbarı"
"kötü koku şikayeti"
"sandalye talebi"
"maske talebi"
"anlaşılamayan talep"

ÖNEMLİ: Eğer farklı bir sorunsa, yukarıdaki örneklere BENZER ŞEKİLDE yeni kategori oluştur!

Metin: {text}
Kategori:"""

def process_single_record(idx, text, model_name):
    """Tek bir kaydı işle"""
    prompt = ZERO_SHOT_PROMPT.format(text=text)
    
    start_time = time.time()
    try:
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
                    'num_thread': 2
                }
            },
            timeout=180
        )
        
        elapsed = time.time() - start_time
        
        if response.status_code == 200:
            category = response.json()['response'].strip()
            category = category.replace('"', '').strip()
        else:
            category = "ERROR"
            
    except Exception as e:
        elapsed = time.time() - start_time
        category = "ERROR"
    
    return {
        'id': idx,
        'model': model_name,
        'original_text': text,
        'category': category,
        'processing_time': round(elapsed, 3),
        'error': ""
    }

def test_model_parallel(model_name, test_df, output_file, workers=4):
    """Zero-shot test (paralel)"""
    print(f"\n{'='*60}")
    print(f"🔸 TEST: {model_name} ({workers} paralel worker)")
    print(f"{'='*60}\n")
    
    results = []
    
    # Paralel işleme
    with ThreadPoolExecutor(max_workers=workers) as executor:
        # Future'ları oluştur
        futures = {
            executor.submit(process_single_record, idx, row['ACIKLAMA'], model_name): idx
            for idx, row in test_df.iterrows()
        }
        
        # Progress bar ile sonuçları topla
        for future in tqdm(as_completed(futures), total=len(futures), desc=model_name):
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                print(f"❌ Hata: {e}")
    
    # Sonuçları sırala
    results = sorted(results, key=lambda x: x['id'])
    
    # CSV kaydet
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_file, index=False, encoding='utf-8')
    
    # Özet
    avg_time = results_df['processing_time'].mean()
    unique = results_df['category'].nunique()
    days_720k = (720000 * avg_time) / 86400
    
    print(f"\n✅ Kaydedildi: {output_file}")
    print(f"📊 Ortalama: {avg_time:.3f} sn/kayıt")
    print(f"📊 Benzersiz: {unique}")
    print(f"📊 720k: {days_720k:.1f} gün")
    
    return results_df, avg_time, unique

# Ana fonksiyon
def main():
    # Test verisi
    df = pd.read_parquet('data/ACIKLAMALAR.parquet')
    df = df.dropna(subset=['ACIKLAMA'])
    test_df = df.sample(n=100, random_state=42).reset_index(drop=True)
    
    print("✅ 100 kayıt yüklendi\n")
    
    # Output klasörü (timestamp ile)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = Path(f'output/zero_shot_parallel_{timestamp}')
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Test (4 paralel worker)
    model = 'gemma:latest'
    output_file = output_path / f"zeroshot_{model.replace(':', '_')}.csv"
    df_result, avg_time, unique = test_model_parallel(model, test_df, output_file, workers=4)
    
    print("\n✅ TAMAMLANDI!")

if __name__ == "__main__":
    main()

