#!/usr/bin/env python3
"""
Kategori Düzeltme Modülü
8 modelin çıktılarını birleştirip, her modelin diğer modellerin çıktılarını düzeltmesini sağlar.
"""

import pandas as pd
import logging
import requests
import json
from pathlib import Path
from typing import Dict, List, Tuple
import time
from collections import Counter

logger = logging.getLogger(__name__)

class CategoryRefinementPipeline:
    """Kategori düzeltme pipeline'ı"""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        
        # CSV dosya adları (gerçek dosya adları)
        self.csv_files = [
            'categories_llama3_latest.csv',
            'categories_llava_latest.csv', 
            'categories_gemma_latest.csv',
            'categories_qwen2.5-coder_latest.csv',
            'categories_deepseek-llm_7b-chat.csv',
            'categories_mixtral_latest.csv',
            'categories_gpt-oss_latest.csv',
            'categories_nous-hermes2-mixtral_latest.csv'
        ]
        
        # Ollama model adları
        self.ollama_models = [
            'llama3:latest',
            'llava:latest', 
            'gemma:latest',
            'qwen2.5-coder:latest',
            'deepseek-llm:7b-chat',
            'mixtral:latest',
            'gpt-oss:latest',
            'nous-hermes2-mixtral:latest'
        ]
        
        # Kategori düzeltme prompt'u
        self.refinement_prompt = """
Sen bir belediye kategorileri uzmanısın. Aşağıdaki kategori listesini analiz et ve her kategoriyi düzelt:

GÖREV:
1. Genel kategorileri spesifik hale getir (örn: "Çöp sorunu" → "Çöp konteyneri dolu")
2. Vatandaş diline uygun hale getir
3. Anlamsız kategorileri temizle
4. En az 2 kelime kullan (tek kelime yasak)

ÖRNEKLER:
❌ YASAK: "Çöp", "Hayvan", "İmar", "Sokak sorunu", "Genel Şikayet"
✅ İYİ: "Çöp konteyneri dolu", "Hasta kedi var", "İmar durumum hatalı", "Sokakta çukur var"

KATEGORİLER:
{categories}

SADECE JSON FORMATINDA YANIT VER:
{{"refined_categories": ["kategori1", "kategori2", ...]}}
"""

    def merge_all_csvs(self) -> pd.DataFrame:
        """Tüm CSV dosyalarını birleştirir"""
        logger.info("CSV dosyalarını birleştiriyor...")
        
        all_dfs = []
        for csv_file in self.csv_files:
            csv_path = self.output_dir / csv_file
            if csv_path.exists():
                df = pd.read_csv(csv_path)
                df['source_model'] = csv_file.replace('categories_', '').replace('.csv', '')
                all_dfs.append(df)
                logger.info(f"Yüklendi: {csv_file} ({len(df)} kategori)")
            else:
                logger.warning(f"Dosya bulunamadı: {csv_path}")
        
        if not all_dfs:
            raise ValueError("Hiç CSV dosyası bulunamadı!")
        
        merged_df = pd.concat(all_dfs, ignore_index=True)
        logger.info(f"Toplam {len(merged_df)} kategori birleştirildi")
        
        return merged_df

    def refine_categories_with_ollama(self, categories: List[str], model_name: str) -> List[str]:
        """Ollama ile kategorileri düzeltir"""
        try:
            prompt = self.refinement_prompt.format(categories="\n".join(categories))
            
            response = requests.post(
                'http://localhost:11434/api/generate',
                json={
                    'model': model_name,
                    'prompt': prompt,
                    'stream': False,
                    'options': {
                        'temperature': 0.3,
                        'top_p': 0.9
                    }
                },
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                response_text = result['response']
                
                # JSON parse et
                try:
                    # JSON kısmını bul
                    json_start = response_text.find('{')
                    json_end = response_text.rfind('}') + 1
                    if json_start != -1 and json_end != -1:
                        json_text = response_text[json_start:json_end]
                        parsed = json.loads(json_text)
                        return parsed.get('refined_categories', categories)
                except:
                    pass
                
                # JSON parse edilemezse, satır satır al
                lines = response_text.strip().split('\n')
                refined = []
                for line in lines:
                    line = line.strip()
                    if line and not line.startswith('#') and not line.startswith('{') and not line.startswith('}'):
                        # Tırnak işaretlerini temizle
                        line = line.strip('"').strip("'").strip()
                        if line and len(line.split()) >= 2:  # En az 2 kelime
                            refined.append(line)
                
                return refined if refined else categories
            else:
                logger.error(f"Ollama hatası: {response.status_code}")
                return categories
                
        except Exception as e:
            logger.error(f"Ollama bağlantı hatası: {e}")
            return categories

    def run_refinement_pipeline(self):
        """Ana düzeltme pipeline'ını çalıştırır"""
        logger.info("=== KATEGORİ DÜZELTME PİPELİNE BAŞLIYOR ===")
        
        # 1. CSV'leri birleştir
        merged_df = self.merge_all_csvs()
        
        # 2. Her model sırayla düzeltme yapar
        current_df = merged_df.copy()
        
        for i, (csv_file, model_name) in enumerate(zip(self.csv_files, self.ollama_models)):
            logger.info(f"\n=== MODEL {i+1}/8: {model_name} ===")
            
            # Kategorileri al ve NaN değerleri temizle
            categories = current_df['category'].dropna().unique().tolist()
            # String olmayan değerleri filtrele
            categories = [str(cat) for cat in categories if pd.notna(cat) and str(cat).strip()]
            logger.info(f"Düzeltilecek kategori sayısı: {len(categories)}")
            
            # Ollama ile düzelt
            refined_categories = self.refine_categories_with_ollama(categories, model_name)
            
            # Düzeltilmiş kategorileri uygula
            category_mapping = dict(zip(categories, refined_categories))
            current_df['category'] = current_df['category'].map(category_mapping)
            
            # Sonuçları kaydet
            output_file = self.output_dir / f"refined_categories_{model_name.replace(':', '_').replace('/', '_')}.csv"
            
            # Count ve percentage hesapla
            category_stats = current_df['category'].value_counts()
            total_count = len(current_df)
            
            result_data = []
            for category, count in category_stats.items():
                percentage = (count / total_count) * 100
                result_data.append({
                    'category': category,
                    'count': count,
                    'percentage': round(percentage, 1)
                })
            
            result_df = pd.DataFrame(result_data)
            result_df = result_df.sort_values('count', ascending=False)
            result_df.to_csv(output_file, index=False, encoding='utf-8')
            
            logger.info(f"Kaydedildi: {output_file}")
            logger.info(f"Toplam kategori: {len(result_df)}")
            
            # Kısa bekleme
            time.sleep(2)
        
        logger.info("\n=== TÜM MODELLER TAMAMLANDI ===")

def main():
    """Ana fonksiyon"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('category_refinement.log'),
            logging.StreamHandler()
        ]
    )
    
    output_dir = "output/test_800k_full_analysis_20250929_084936"
    pipeline = CategoryRefinementPipeline(output_dir)
    pipeline.run_refinement_pipeline()

if __name__ == "__main__":
    main()