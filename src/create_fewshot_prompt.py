"""
Etiketlenmiş örneklerden Few-Shot prompt oluştur
Ollama GEMMA:latest için optimize edilmiş
"""

import pandas as pd
from collections import Counter

def create_fewshot_prompt(csv_path, max_examples=30):
    """
    Etiketlenmiş CSV'den few-shot prompt oluştur
    Her kategoriden dengeli örnekler seç
    """
    
    print("📂 Etiketli veri yükleniyor...")
    df = pd.read_csv(csv_path)
    
    # Duplicate'leri temizle
    df = df.drop_duplicates(subset=['original_text'], keep='first')
    
    print(f"✅ {len(df)} benzersiz kayıt yüklendi")
    
    # Kategori dağılımı
    category_counts = Counter(df['suggestion'])
    print(f"\n📊 {len(category_counts)} benzersiz kategori")
    
    # En sık kategorilerden dengeli seçim
    selected_examples = []
    
    # Her kategoriden max 2 örnek
    for category, count in category_counts.most_common():
        category_examples = df[df['suggestion'] == category].head(2)
        selected_examples.append(category_examples)
        
        if len(selected_examples) * 2 >= max_examples:
            break
    
    examples_df = pd.concat(selected_examples).head(max_examples)
    
    print(f"✅ {len(examples_df)} örnek seçildi (dengeli)")
    
    # Few-shot prompt oluştur
    prompt_template = """Vatandaşın sorununu MAKSIMUM 6 KELİME ile özetle.

DOĞRU ÖRNEKLER:
{examples}

ŞİMDİ SEN YAP:
Metin: {text}
Sorun:"""
    
    # Örnekleri formatla
    example_texts = []
    for _, row in examples_df.iterrows():
        text = row['original_text'].strip()[:200]  # İlk 200 karakter
        category = row['suggestion'].strip()
        example_texts.append(f'Metin: "{text}"\nSorun: {category}')
    
    examples_str = '\n\n'.join(example_texts)
    
    # Prompt'u kaydet
    prompt_file = 'src/fewshot_prompt.txt'
    with open(prompt_file, 'w', encoding='utf-8') as f:
        f.write(prompt_template.replace('{examples}', examples_str))
    
    print(f"\n✅ Few-shot prompt kaydedildi: {prompt_file}")
    
    # İstatistikler
    print("\n📊 PROMPT İSTATİSTİKLERİ:")
    print(f"- Toplam örnek: {len(examples_df)}")
    print(f"- Farklı kategori: {examples_df['suggestion'].nunique()}")
    print(f"- Prompt uzunluğu: ~{len(prompt_template.replace('{examples}', examples_str))} karakter")
    
    print("\nÖRNEK KATEGORİLER:")
    for cat, count in Counter(examples_df['suggestion']).most_common(10):
        print(f"  - {cat}: {count} örnek")
    
    return prompt_template.replace('{examples}', examples_str)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Few-shot prompt oluştur')
    parser.add_argument(
        '--input', '-i',
        default='output/zero_shot_20251009_164134/corrected_gemma_latest.csv',
        help='Etiketlenmiş CSV dosyası'
    )
    parser.add_argument(
        '--max_examples', '-n',
        type=int,
        default=30,
        help='Maksimum örnek sayısı'
    )
    
    args = parser.parse_args()
    
    create_fewshot_prompt(args.input, args.max_examples)





