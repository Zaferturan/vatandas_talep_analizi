#!/usr/bin/env python3
"""
Kategori Düzeltme Pipeline'ı
4,000 kategorili birleşik CSV'yi her model sırayla işler.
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
    
    def __init__(self, input_csv: str, output_dir: str):
        self.input_csv = Path(input_csv)
        self.output_dir = Path(output_dir)
        
        # Ollama model adları (sıralı)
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
        
        # Kategori düzeltme prompt'u - ÇOK DAHA SERT
        self.refinement_prompt = """
Sen bir belediye kategorileri uzmanısın. Aşağıdaki kategori listesini VATANDAŞ DİLİNE çevir:

🚨 KESİN KURALLAR:
1. Aynı kategorileri birleştir (tek kategori kalacak)
2. Genel kategorileri KESİNLİKLE SİL: "Sokak Sorunları", "Atık Sorunları", "Düzenleme Talepleri", "Genel Şikayet", "Çeşitli Talepler", "İmar Sorunu", "Çöp Sorunu", "Hayvan Sorunu"
3. Anlamsız kategorileri KESİNLİKLE SİL: "Cumhur Temi", "Muhallefetle", "Fiyatlandırma", "Satış", "Ticaret"
4. VATANDAŞ DİLİNE çevir - sanki vatandaş konuşuyormuş gibi
5. En az 2 kelime kullan (tek kelime yasak)
6. ÖNEMLİ: Kategori sayısını çok fazla azaltma! Sadece gerçekten aynı olanları birleştir

❌ KESİNLİKLE SİL:
- "Sokak Sorunları", "Sokak Problemleri", "Sokak Bakımı" → "Sokakta çukur var", "Kaldırım bozuk"
- "Atık Sorunları", "Çöp Sorunları" → "Çöp konteyneri dolu", "Tadilat atıkları"
- "Düzenleme Talepleri", "Genel Şikayet" → SİL
- "Hayvan Sorunu" → "Hasta kedi var", "Sahipsiz köpek"
- "İmar Sorunu" → "İmar durumum hatalı", "Ruhsat sorunu"

✅ VATANDAŞ DİLİ ÖRNEKLERİ:
- "Çöp konteyneri dolu", "Hasta kedi var", "İmar durumum hatalı"
- "Sokakta çukur var", "Kaldırım bozuk", "Ağaç budama lazım"
- "Tadilat atıkları alınmıyor", "Sahipsiz köpek var", "Gürültü yapıyor"

KATEGORİLER:
{categories}

SADECE JSON FORMATINDA YANIT VER:
{{"refined_categories": ["kategori1", "kategori2", ...]}}
"""

    def load_input_csv(self) -> pd.DataFrame:
        """Giriş CSV'sini yükler"""
        logger.info(f"Giriş CSV yükleniyor: {self.input_csv}")
        df = pd.read_csv(self.input_csv)
        
        # NaN değerleri temizle
        df = df.dropna(subset=['category'])
        df['category'] = df['category'].astype(str)
        
        logger.info(f"Toplam {len(df)} kategori yüklendi")
        logger.info(f"Benzersiz kategori: {df['category'].nunique()}")
        
        return df

    def refine_categories_with_ollama(self, categories: List[str], model_name: str) -> List[str]:
        """Ollama ile kategorileri düzeltir"""
        try:
            # Kategorileri batch'ler halinde işle (GPU memory için)
            batch_size = 50
            all_refined = []
            
            for i in range(0, len(categories), batch_size):
                batch = categories[i:i+batch_size]
                logger.info(f"Batch {i//batch_size + 1}: {len(batch)} kategori işleniyor...")
                
                prompt = self.refinement_prompt.format(categories="\n".join(batch))
                
                response = requests.post(
                    'http://localhost:11434/api/generate',
                    json={
                        'model': model_name,
                        'prompt': prompt,
                        'stream': False,
                        'options': {
                            'temperature': 0.2,
                            'top_p': 0.8,
                            'num_gpu': 1  # GPU kullan
                        }
                    },
                    timeout=600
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
                            refined = parsed.get('refined_categories', batch)
                            
                            # En az 2 kelime kontrolü
                            filtered = []
                            for cat in refined:
                                if isinstance(cat, str) and len(cat.split()) >= 2:
                                    filtered.append(cat.strip())
                            
                            all_refined.extend(filtered if filtered else batch)
                        else:
                            all_refined.extend(batch)
                    except Exception as e:
                        logger.warning(f"JSON parse hatası: {e}")
                        all_refined.extend(batch)
                else:
                    logger.error(f"Ollama hatası: {response.status_code}")
                    all_refined.extend(batch)
                
                # Batch'ler arası bekleme
                time.sleep(2)
            
            logger.info(f"Toplam orijinal: {len(categories)}, Toplam düzeltilmiş: {len(all_refined)}")
            return all_refined
                
        except Exception as e:
            logger.error(f"Ollama bağlantı hatası: {e}")
            return categories

    def run_refinement_pipeline(self):
        """Ana düzeltme pipeline'ını çalıştırır"""
        logger.info("=== KATEGORİ DÜZELTME PİPELİNE BAŞLIYOR ===")
        
        # 1. Giriş CSV'sini yükle
        current_df = self.load_input_csv()
        
        # 2. Her model sırayla düzeltme yapar
        for i, model_name in enumerate(self.ollama_models):
            logger.info(f"\n=== MODEL {i+1}/8: {model_name} ===")
            
            # Kategorileri al ve temizle
            categories = current_df['category'].dropna().unique().tolist()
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
            logger.info(f"En çok tekrar: {result_df.iloc[0]['category']} ({result_df.iloc[0]['count']} kayıt)")
            
            # Kısa bekleme
            time.sleep(3)
        
        logger.info("\n=== TÜM MODELLER TAMAMLANDI ===")

def main():
    """Ana fonksiyon"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('category_refinement_pipeline.log'),
            logging.StreamHandler()
        ]
    )
    
    input_csv = "output/test_800k_full_analysis_20250929_084936/merged_all_8_categories.csv"
    output_dir = "output/test_800k_improved_analysis_20251007_095108"
    
    pipeline = CategoryRefinementPipeline(input_csv, output_dir)
    pipeline.run_refinement_pipeline()

if __name__ == "__main__":
    main()