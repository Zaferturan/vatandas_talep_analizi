#!/usr/bin/env python3
"""
CSV Birleştirme Scripti
8 modelin çıktılarını tek bir CSV'de birleştirir.
"""

import pandas as pd
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

def merge_all_csvs():
    """Tüm CSV dosyalarını birleştirir"""
    
    # CSV dosya adları
    csv_files = [
        'categories_llama3_latest.csv',
        'categories_llava_latest.csv', 
        'categories_gemma_latest.csv',
        'categories_qwen2.5-coder_latest.csv',
        'categories_deepseek-llm_7b-chat.csv',
        'categories_mixtral_latest.csv',
        'categories_gpt-oss_latest.csv',
        'categories_nous-hermes2-mixtral_latest.csv'
    ]
    
    output_dir = Path("output/test_800k_full_analysis_20250929_084936")
    
    logger.info("=== CSV DOSYALARINI BİRLEŞTİRİYOR ===")
    
    all_dfs = []
    for csv_file in csv_files:
        csv_path = output_dir / csv_file
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            df['source_model'] = csv_file.replace('categories_', '').replace('.csv', '')
            all_dfs.append(df)
            logger.info(f"Yüklendi: {csv_file} ({len(df)} kategori)")
        else:
            logger.warning(f"Dosya bulunamadı: {csv_path}")
    
    if not all_dfs:
        raise ValueError("Hiç CSV dosyası bulunamadı!")
    
    # Birleştir
    merged_df = pd.concat(all_dfs, ignore_index=True)
    
    # NaN değerleri temizle
    merged_df = merged_df.dropna(subset=['category'])
    merged_df['category'] = merged_df['category'].astype(str)
    
    logger.info(f"Toplam {len(merged_df)} kategori birleştirildi")
    
    # Kaydet
    output_file = output_dir / "merged_all_categories.csv"
    merged_df.to_csv(output_file, index=False, encoding='utf-8')
    
    logger.info(f"Birleştirilmiş CSV kaydedildi: {output_file}")
    
    # Özet bilgi
    logger.info(f"Toplam kayıt: {len(merged_df)}")
    logger.info(f"Benzersiz kategori: {merged_df['category'].nunique()}")
    logger.info(f"Model sayısı: {merged_df['source_model'].nunique()}")
    
    return merged_df

def main():
    """Ana fonksiyon"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('merge_csvs.log'),
            logging.StreamHandler()
        ]
    )
    
    merged_df = merge_all_csvs()
    
    # İlk 10 kategoriyi göster
    logger.info("\nİlk 10 kategori:")
    for i, category in enumerate(merged_df['category'].value_counts().head(10).index):
        count = merged_df['category'].value_counts().head(10).iloc[i]
        logger.info(f"{i+1}. {category} ({count} kayıt)")

if __name__ == "__main__":
    main()






