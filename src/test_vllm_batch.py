"""
vLLM ile batch inference - GPU'da çok daha hızlı
"""

import pandas as pd
import time
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from vllm import LLM, SamplingParams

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
sosyal yardım talebi
hız kesici talebi
engelli aracı tamiri talebi
ilaçlama talebi
anlaşılamayan talep

KURALLAR:
- Sadece tek satır kategori yaz
- Markdown kullanma
- Liste yapma

Metin: {text}
Kategori:"""

def test_vllm_batch(model_name, test_df, output_dir, batch_size=32):
    """vLLM ile batch processing"""
    
    print("\n" + "="*60)
    print(f"🚀 vLLM BATCH TEST: {model_name}")
    print(f"   Batch size: {batch_size}")
    print("="*60 + "\n")
    
    # 1. vLLM model yükle
    print("📦 Model yükleniyor (GPU)...")
    start_load = time.time()
    
    llm = LLM(
        model=model_name,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.6,
        max_model_len=1024,
        dtype='float16'
    )
    
    load_time = time.time() - start_load
    print(f"✅ Model yüklendi ({load_time:.1f} saniye)\n")
    
    # 2. Sampling params
    sampling_params = SamplingParams(
        temperature=0.1,
        max_tokens=50,
        stop=['\n']
    )
    
    # 3. Prompt'ları hazırla
    print("📝 Prompt'lar hazırlanıyor...")
    prompts = []
    for _, row in test_df.iterrows():
        text = row['ACIKLAMA']
        prompt = ZERO_SHOT_PROMPT.format(text=text)
        prompts.append(prompt)
    
    print(f"✅ {len(prompts)} prompt hazır\n")
    
    # 4. Batch inference
    print("🔥 Batch inference başlıyor...")
    start_time = time.time()
    
    outputs = llm.generate(prompts, sampling_params)
    
    elapsed = time.time() - start_time
    
    print(f"\n✅ Inference tamamlandı: {elapsed:.1f} saniye")
    print(f"📊 Hız: {elapsed/len(prompts):.3f} sn/kayıt")
    
    # 5. Sonuçları topla
    print("\n📊 Sonuçlar kaydediliyor...")
    results = []
    
    for idx, (row, output) in enumerate(zip(test_df.iterrows(), outputs)):
        category = output.outputs[0].text.strip()
        category = category.replace('"', '').strip()
        
        results.append({
            'id': row[0],
            'model': f'{model_name}_vllm',
            'original_text': row[1]['ACIKLAMA'],
            'category': category,
            'processing_time': elapsed / len(prompts),
            'error': ""
        })
    
    # 6. CSV kaydet
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = Path(f'{output_dir}/vllm_{timestamp}')
    output_path.mkdir(parents=True, exist_ok=True)
    
    results_df = pd.DataFrame(results)
    output_file = output_path / f"vllm_{model_name.replace('/', '_')}.csv"
    results_df.to_csv(output_file, index=False, encoding='utf-8')
    
    # 7. Özet
    avg_time = elapsed / len(prompts)
    unique = results_df['category'].nunique()
    days_720k = (720000 * avg_time) / 86400
    
    print(f"\n✅ Kaydedildi: {output_file}")
    print(f"📊 Ortalama: {avg_time:.3f} sn/kayıt")
    print(f"📊 Benzersiz: {unique}")
    print(f"📊 720k: {days_720k:.1f} gün")
    
    return results_df, avg_time, unique

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='vLLM batch inference testi')
    parser.add_argument('--model', '-m', default='google/gemma-2b-it', help='HuggingFace model')
    parser.add_argument('--input', '-i', default='data/ACIKLAMALAR.parquet', help='Parquet dosyası')
    parser.add_argument('--output', '-o', default='output', help='Çıktı klasörü')
    parser.add_argument('--test_size', '-n', type=int, default=100, help='Test kayıt sayısı')
    parser.add_argument('--batch_size', '-b', type=int, default=32, help='Batch boyutu')
    
    args = parser.parse_args()
    
    # Test verisi yükle
    df = pd.read_parquet(args.input)
    df = df.dropna(subset=['ACIKLAMA'])
    test_df = df.sample(n=args.test_size, random_state=42).reset_index(drop=True)
    
    print(f"✅ {args.test_size} kayıt yüklendi\n")
    
    # Test
    test_vllm_batch(args.model, test_df, args.output, args.batch_size)

