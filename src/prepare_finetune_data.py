"""
GEMMA Fine-tuning için veri hazırlama scripti
Etiketlenmiş CSV'yi JSONL formatına çevirir
"""

import pandas as pd
import json
from pathlib import Path
from sklearn.model_selection import train_test_split

def prepare_training_data(csv_path, output_dir):
    """Etiketlenmiş CSV'yi fine-tuning formatına çevir"""
    
    print("📂 Veri yükleniyor...")
    df = pd.read_csv(csv_path)
    
    # Duplicate kayıtları temizle (aynı text için farklı suggestion'lar varsa)
    # İlk suggestion'ı al
    df = df.drop_duplicates(subset=['original_text'], keep='first')
    
    print(f"✅ {len(df)} benzersiz kayıt yüklendi")
    
    # Train/validation split
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
    
    print(f"📊 Train: {len(train_df)}, Validation: {len(val_df)}")
    
    # Output klasörü
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # JSONL formatına çevir (Gemma instruction format)
    def create_training_example(row):
        """Gemma için instruction format"""
        instruction = f"""Vatandaşın sorununu MAKSIMUM 6 KELİME ile özetle.

Metin: {row['original_text'].strip()}
Sorun:"""
        
        response = row['suggestion'].strip()
        
        return {
            "instruction": instruction,
            "output": response
        }
    
    # Train data
    train_file = output_path / "train.jsonl"
    with open(train_file, 'w', encoding='utf-8') as f:
        for _, row in train_df.iterrows():
            example = create_training_example(row)
            f.write(json.dumps(example, ensure_ascii=False) + '\n')
    
    print(f"✅ Train data kaydedildi: {train_file}")
    
    # Validation data
    val_file = output_path / "validation.jsonl"
    with open(val_file, 'w', encoding='utf-8') as f:
        for _, row in val_df.iterrows():
            example = create_training_example(row)
            f.write(json.dumps(example, ensure_ascii=False) + '\n')
    
    print(f"✅ Validation data kaydedildi: {val_file}")
    
    # İstatistikler
    print("\n📊 DATASET İSTATİSTİKLERİ:")
    print(f"- Toplam kayıt: {len(df)}")
    print(f"- Train: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
    print(f"- Validation: {len(val_df)} ({len(val_df)/len(df)*100:.1f}%)")
    print(f"\n📊 KATEGORİ DAĞILIMI:")
    category_counts = df['suggestion'].value_counts()
    print(f"- Benzersiz kategori: {len(category_counts)}")
    print(f"\nEn sık 10 kategori:")
    for cat, count in category_counts.head(10).items():
        print(f"  {cat}: {count}")
    
    return train_file, val_file

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Fine-tuning için veri hazırla')
    parser.add_argument(
        '--input', '-i',
        default='output/zero_shot_20251009_164134/corrected_gemma_latest.csv',
        help='Etiketlenmiş CSV dosyası'
    )
    parser.add_argument(
        '--output', '-o',
        default='data/finetune',
        help='Çıktı klasörü'
    )
    
    args = parser.parse_args()
    
    prepare_training_data(args.input, args.output)





