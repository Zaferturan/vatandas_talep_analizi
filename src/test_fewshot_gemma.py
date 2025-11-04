"""
Few-Shot GEMMA testi (Ollama)
Etiketlenmiş örneklerle prompt güçlendirilmiş
"""

import pandas as pd
import requests
import time
from pathlib import Path
from tqdm import tqdm
from datetime import datetime

def load_fewshot_prompt():
    """Few-shot prompt'u yükle"""
    with open('src/fewshot_prompt.txt', 'r', encoding='utf-8') as f:
        return f.read()

def test_fewshot_gemma(input_file, output_dir, model='gemma:latest', test_size=100):
    """Few-shot GEMMA ile test"""
    
    print("\n" + "="*60)
    print("🚀 FEW-SHOT GEMMA TESTİ")
    print("="*60)
    
    # 1. Prompt yükle
    print("\n📝 Few-shot prompt yükleniyor...")
    prompt_template = load_fewshot_prompt()
    print(f"✅ Prompt hazır (~{len(prompt_template)} karakter)")
    
    # 2. Test verisi yükle
    print(f"\n📂 Test verisi yükleniyor...")
    if input_file.endswith('.parquet'):
        df = pd.read_parquet(input_file)
        text_col = 'ACIKLAMA'
    else:
        df = pd.read_csv(input_file)
        text_col = 'text' if 'text' in df.columns else 'original_text'
    
    df = df.dropna(subset=[text_col])
    test_df = df.sample(n=min(test_size, len(df)), random_state=42)
    
    print(f"✅ {len(test_df)} kayıt yüklendi")
    
    # 3. Output klasörü
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = Path(f'{output_dir}/fewshot_{timestamp}')
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 4. Test et
    print(f"\n🧪 {model} ile test ediliyor...")
    results = []
    
    for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc=model):
        text = row[text_col].strip()
        
        # Prompt oluştur
        prompt = prompt_template.format(text=text)
        
        # Ollama API çağrısı
        start_time = time.time()
        try:
            response = requests.post(
                'http://localhost:11434/api/generate',
                json={
                    'model': model,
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
            else:
                category = "ERROR"
                
        except Exception as e:
            elapsed = time.time() - start_time
            category = "ERROR"
        
        results.append({
            'id': idx,
            'model': f'{model}_fewshot',
            'original_text': text,
            'category': category,
            'processing_time': round(elapsed, 3),
            'error': ""
        })
    
    # 5. Kaydet
    results_df = pd.DataFrame(results)
    output_file = output_path / f'fewshot_{model.replace(":", "_")}.csv'
    results_df.to_csv(output_file, index=False)
    
    print(f"\n✅ Kaydedildi: {output_file}")
    
    # 6. İstatistikler
    avg_time = results_df['processing_time'].mean()
    unique_cats = results_df['category'].nunique()
    days_720k = (720000 * avg_time) / 86400
    
    print(f"📊 Ortalama: {avg_time:.3f} sn/kayıt")
    print(f"📊 Benzersiz: {unique_cats}")
    print(f"📊 720k: {days_720k:.1f} gün")
    
    return output_file

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Few-shot GEMMA testi')
    parser.add_argument(
        '--input', '-i',
        default='data/ACIKLAMALAR.parquet',
        help='Test dosyası (parquet veya CSV)'
    )
    parser.add_argument(
        '--output', '-o',
        default='output',
        help='Çıktı klasörü'
    )
    parser.add_argument(
        '--model', '-m',
        default='gemma:latest',
        help='Ollama model'
    )
    parser.add_argument(
        '--test_size', '-n',
        type=int,
        default=100,
        help='Test kayıt sayısı'
    )
    
    args = parser.parse_args()
    
    test_fewshot_gemma(
        args.input,
        args.output,
        args.model,
        args.test_size
    )





