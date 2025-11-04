import pandas as pd
import requests
import time
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

ZERO_SHOT_PROMPT = """Kategori belirle. SADECE kategori adını yaz, başka bir şey yazma!

ÖRNEKLER:
budama atıklarının alınması
inşaat atıklarının alınması
kullanılmayan ev eşyalarının alınması
çöplerin alınmaması şikayeti
çöp konteyneri bakım talebi
sahipsiz hayvan alınması
park bahçe bakımı
kaldırım işgali
sokaklar kirli
sıhhi tesisat arızası
ot biçilmesi
sosyal yardım talebi
hız kesici talebi
engelli aracı tamiri talebi
ilaçlama talebi
geri dönüşüm poşet/kutu talebi
reklam/tabela şikayeti
yol bakım/onarım talebi
yol sulama aracı talebi
yol aydınlatması talebi
işletme ruhsatı ile ilgili ihbar
personel ile ilgili şikayet
komşuların hayvan beslemi ile ilgili şikayet
kaçak yapı ihbarı
ağaç kesim ihbarı
kötü koku şikayeti
sandalye talebi
maske talebi
anlaşılamayan talep

KURALLAR:
- Sadece tek satır kategori yaz
- Markdown kullanma (**, -, vb.)
- Liste yapma
- Açıklama ekleme

Metin: {text}
Kategori:"""

def test_model_with_checkpoints(model_name, test_df, output_dir, checkpoint_size=10000):
    """Zero-shot test with checkpoint system"""
    print(f"\n{'='*60}")
    print(f"🔸 TEST: {model_name}")
    print(f"📊 Toplam kayıt: {len(test_df):,}")
    print(f"📊 Checkpoint boyutu: {checkpoint_size:,}")
    print(f"📊 Beklenen checkpoint sayısı: {(len(test_df) // checkpoint_size) + 1}")
    print(f"{'='*60}\n")
    
    results = []
    checkpoint_count = 0
    
    for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc=model_name):
        text = row['ACIKLAMA']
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
                        'num_thread': 4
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
        
        results.append({
            'id': idx,
            'category': category
        })
        
        # Checkpoint kontrolü
        if len(results) >= checkpoint_size:
            checkpoint_count += 1
            checkpoint_file = output_dir / f"checkpoint_{checkpoint_count:03d}.csv"
            
            # Checkpoint kaydet
            results_df = pd.DataFrame(results)
            results_df.to_csv(checkpoint_file, index=False, encoding='utf-8')
            
            unique = results_df['category'].nunique()
            print(f"\n✅ Checkpoint {checkpoint_count} kaydedildi: {checkpoint_file}")
            print(f"📊 İşlenen kayıt: {len(results):,}")
            print(f"📊 Benzersiz kategori: {unique}")
            print(f"📊 Kalan kayıt: {len(test_df) - len(results):,}")
            
            # Progress bilgisi
            progress = (len(results) / len(test_df)) * 100
            print(f"📊 İlerleme: {progress:.1f}%")
            print("-" * 50)
    
    # Son checkpoint (kalan kayıtlar)
    if len(results) > 0:
        checkpoint_count += 1
        checkpoint_file = output_dir / f"checkpoint_{checkpoint_count:03d}.csv"
        
        results_df = pd.DataFrame(results)
        results_df.to_csv(checkpoint_file, index=False, encoding='utf-8')
        
        unique = results_df['category'].nunique()
        print(f"\n✅ Final checkpoint kaydedildi: {checkpoint_file}")
        print(f"📊 Toplam işlenen kayıt: {len(results):,}")
        print(f"📊 Benzersiz kategori: {unique}")
    
    # Tüm checkpoint'ları birleştir
    all_checkpoints = list(output_dir.glob("checkpoint_*.csv"))
    if all_checkpoints:
        combined_df = pd.concat([pd.read_csv(f) for f in sorted(all_checkpoints)], ignore_index=True)
        final_file = output_dir / f"zeroshot_{model_name.replace(':', '_').replace('/', '_')}_FINAL.csv"
        combined_df.to_csv(final_file, index=False, encoding='utf-8')
        
        total_unique = combined_df['category'].nunique()
        print(f"\n🎉 TÜM CHECKPOINT'LAR BİRLEŞTİRİLDİ!")
        print(f"✅ Final dosya: {final_file}")
        print(f"📊 Toplam kayıt: {len(combined_df):,}")
        print(f"📊 Toplam benzersiz kategori: {total_unique}")
    
    return len(results), total_unique

def test_model_with_checkpoints_resume(model_name, test_df, output_dir, checkpoint_size=10000, start_id=0):
    """Checkpoint sistemi ile model testi - kaldığı yerden devam"""
    print(f"\n{'='*60}")
    print(f"🔸 TEST: {model_name}")
    print(f"{'='*60}")
    
    results = []
    checkpoint_count = len(list(output_dir.glob("checkpoint_*.csv")))  # Mevcut checkpoint sayısı
    
    # Progress bar
    pbar = tqdm(total=len(test_df), desc=f"{model_name}")
    
    for idx, row in test_df.iterrows():
        try:
            # API çağrısı
            response = requests.post(
                'http://localhost:11434/api/generate',
                json={
                    'model': model_name,
                    'prompt': ZERO_SHOT_PROMPT.format(text=row['ACIKLAMA']),
                    'stream': False,
                    'options': {
                        'num_predict': 50,
                        'temperature': 0.1
                    }
                },
                timeout=180
            )
            
            if response.status_code == 200:
                result = response.json()
                category = result.get('response', '').strip()
                
                # Post-processing
                category = category.replace('**', '').replace('-', '').strip()
                if not category:
                    category = "anlaşılamayan talep"
                
                # Gerçek ID'yi kullan (start_id + idx)
                real_id = start_id + idx
                results.append({
                    'id': real_id,
                    'category': category
                })
            else:
                real_id = start_id + idx
                results.append({
                    'id': real_id,
                    'category': "api_hatasi"
                })
                
        except Exception as e:
            real_id = start_id + idx
            results.append({
                'id': real_id,
                'category': "islem_hatasi"
            })
        
        pbar.update(1)
        
        # Checkpoint kontrolü
        if len(results) >= checkpoint_size:
            checkpoint_count += 1
            checkpoint_file = output_dir / f"checkpoint_{checkpoint_count:05d}.csv"
            
            # Checkpoint kaydet
            results_df = pd.DataFrame(results)
            results_df.to_csv(checkpoint_file, index=False, encoding='utf-8')
            
            unique = results_df['category'].nunique()
            print(f"\n✅ Checkpoint {checkpoint_count} kaydedildi: {checkpoint_file}")
            print(f"📊 İşlenen kayıt: {len(results):,}")
            print(f"📊 Benzersiz kategori: {unique}")
            print(f"📊 Kalan kayıt: {len(test_df) - len(results):,}")
            
            # Progress bilgisi
            progress = (len(results) / len(test_df)) * 100
            print(f"📊 İlerleme: {progress:.1f}%")
            print("-" * 50)
            
            # Results listesini temizle (bellek tasarrufu)
            results = []
    
    pbar.close()
    
    # Son checkpoint (kalan kayıtlar)
    if len(results) > 0:
        checkpoint_count += 1
        checkpoint_file = output_dir / f"checkpoint_{checkpoint_count:05d}.csv"
        
        results_df = pd.DataFrame(results)
        results_df.to_csv(checkpoint_file, index=False, encoding='utf-8')
        
        unique = results_df['category'].nunique()
        print(f"\n✅ Final checkpoint kaydedildi: {checkpoint_file}")
        print(f"📊 Toplam işlenen kayıt: {len(results):,}")
        print(f"📊 Benzersiz kategori: {unique}")
    
    # Tüm checkpoint'ları birleştir
    all_checkpoints = list(output_dir.glob("checkpoint_*.csv"))
    if all_checkpoints:
        combined_df = pd.concat([pd.read_csv(f) for f in sorted(all_checkpoints)], ignore_index=True)
        final_file = output_dir / f"zeroshot_{model_name.replace(':', '_').replace('/', '_')}_FINAL.csv"
        combined_df.to_csv(final_file, index=False, encoding='utf-8')
        
        total_unique = combined_df['category'].nunique()
        print(f"\n🎉 TÜM CHECKPOINT'LAR BİRLEŞTİRİLDİ!")
        print(f"✅ Final dosya: {final_file}")
        print(f"📊 Toplam kayıt: {len(combined_df):,}")
        print(f"📊 Toplam benzersiz kategori: {total_unique}")
    
    return len(test_df), total_unique

# Ana fonksiyon
def main():
    # Test verisi (2024-25 verisi)
    df = pd.read_parquet('data/yz_analiz2024_2025.parquet')
    df = df.dropna(subset=['ACIKLAMA'])
    test_df = df.reset_index(drop=True)  # Tüm veriyi al
    
    print(f"✅ {len(test_df):,} kayıt yüklendi (2024-25 verisi)\n")
    
    # Mevcut checkpoint'tan devam et
    existing_checkpoint = 'output/zero_shot_20251013_165333/checkpoint_20695.csv'
    if Path(existing_checkpoint).exists():
        existing_df = pd.read_csv(existing_checkpoint)
        last_processed_id = existing_df['id'].max()
        start_index = last_processed_id + 1
        
        print(f"🔄 Mevcut checkpoint bulundu: {existing_checkpoint}")
        print(f"📊 Son işlenen ID: {last_processed_id}")
        print(f"📊 Kalan kayıt: {len(test_df) - start_index:,}")
        print(f"📊 Başlangıç indeksi: {start_index}")
        
        # Kalan veriyi al
        remaining_df = test_df.iloc[start_index:].reset_index(drop=True)
        print(f"✅ {len(remaining_df):,} kayıt kaldı\n")
        
        # Mevcut output path'i kullan
        output_path = Path('output/zero_shot_20251013_165333')
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = Path(f'output/zero_shot_{timestamp}')
        output_path.mkdir(parents=True, exist_ok=True)
        remaining_df = test_df
        start_index = 0
    
    # Modeller (2024-25 VERİSİ TESTİ)
    models = [
        'nous-hermes2-mixtral:latest'
    ]
    
    all_results = {}
    
    # Her modeli test et
    for model in models:
        total_processed, unique = test_model_with_checkpoints_resume(model, remaining_df, output_path, checkpoint_size=10000, start_id=start_index)
        
        all_results[model] = {
            'total_processed': total_processed,
            'unique': unique
        }
    
    # Karşılaştırma
    print("\n" + "="*70)
    print("📊 KARŞILAŞTIRMA")
    print("="*70 + "\n")
    
    print(f"{'Model':<35} | {'İşlenen':<10} | {'Benzersiz'}")
    print("-" * 60)
    
    for model, data in all_results.items():
        print(f"{model:<35} | {data['total_processed']:>8,} | {data['unique']}")
    
    print("\n✅ TAMAMLANDI!")

if __name__ == "__main__":
    main()
