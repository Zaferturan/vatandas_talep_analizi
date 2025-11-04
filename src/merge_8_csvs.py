#!/usr/bin/env python3
"""
8 CSV Dosyasını Birleştirme Scripti
Tüm modellerin çıktılarını tek dosyada birleştirir.
"""

import pandas as pd
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

def merge_all_8_csvs():
    """8 CSV dosyasını doğru şekilde birleştirir"""
    
    # CSV dosya adları ve model adları (8 dosya)
    csv_files = [
        ('categories_llama3_latest.csv', 'llama3_latest'),
        ('categories_llava_latest.csv', 'llava_latest'), 
        ('categories_gemma_latest.csv', 'gemma_latest'),
        ('categories_qwen2.5-coder_latest.csv', 'qwen2.5-coder_latest'),
        ('categories_deepseek-llm_7b-chat.csv', 'deepseek-llm_7b-chat'),
        ('categories_mixtral_latest.csv', 'mixtral_latest'),
        ('categories_gpt-oss_latest.csv', 'gpt-oss_latest'),
        ('categories_nous-hermes2-mixtral_latest.csv', 'nous-hermes2-mixtral_latest')
    ]
    
    output_dir = Path("output/test_800k_full_analysis_20250929_084936")
    
    logger.info("=== 8 CSV DOSYASINI BİRLEŞTİRİYOR ===")
    
    all_dfs = []
    total_categories = 0
    
    for csv_file, model_name in csv_files:
        csv_path = output_dir / csv_file
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            df['source_model'] = model_name
            all_dfs.append(df)
            logger.info(f"Yüklendi: {csv_file} ({len(df)} kategori) -> {model_name}")
            total_categories += len(df)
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
    logger.info(f"Beklenen: {total_categories} kategori")
    
    # Kaydet
    output_file = output_dir / "merged_all_8_categories.csv"
    merged_df.to_csv(output_file, index=False, encoding='utf-8')
    
    logger.info(f"Birleştirilmiş CSV kaydedildi: {output_file}")
    
    # Özet bilgi
    logger.info(f"Toplam kayıt: {len(merged_df)}")
    logger.info(f"Benzersiz kategori: {merged_df['category'].nunique()}")
    logger.info(f"Model sayısı: {merged_df['source_model'].nunique()}")
    
    # Model bazında sayım
    logger.info("\nModel bazında kategori sayıları:")
    for model in merged_df['source_model'].unique():
        count = len(merged_df[merged_df['source_model'] == model])
        logger.info(f"- {model}: {count} kategori")
    
    # İlk 10 kategoriyi göster
    logger.info("\nİlk 10 kategori:")
    for i, category in enumerate(merged_df['category'].value_counts().head(10).index):
        count = merged_df['category'].value_counts().head(10).iloc[i]
        logger.info(f"{i+1}. {category} ({count} kayıt)")
    
    return merged_df

def main():
    """Ana fonksiyon"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('merge_8_csvs.log'),
            logging.StreamHandler()
        ]
    )
    
    merged_df = merge_all_8_csvs()

if __name__ == "__main__":
    main()






