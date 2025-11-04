#!/usr/bin/env python3
"""
Tek Model Kategori Düzeltme Testi
4,000 satırlık CSV'deki TÜM kategorileri düzeltir (sayıyı azaltmaz).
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

class SingleModelRefinement:
    """Tek model ile kategori düzeltme"""
    
    def __init__(self, input_csv: str, output_dir: str, model_name: str):
        self.input_csv = Path(input_csv)
        self.output_dir = Path(output_dir)
        self.model_name = model_name
        
        # Kategori düzeltme prompt'u
        self.refinement_prompt = """
Sen bir belediye kategorileri uzmanısın. Aşağıdaki kategori listesindeki HER KATEGORİYİ ayrı ayrı düzelt:

GÖREV:
1. Her kategoriyi tek tek al ve düzelt
2. Genel kategorileri spesifik hale getir (örn: "Çöp sorunu" → "Çöp konteyneri dolu")
3. Vatandaş diline uygun hale getir
4. Anlamsız kategorileri temizle
5. En az 2 kelime kullan (tek kelime yasak)
6. ÖNEMLİ: AYNI SAYIDA KATEGORİ DÖNDÜR! Birleştirme yapma!

ÖRNEKLER:
❌ YASAK: "Çöp", "Hayvan", "İmar", "Sokak sorunu", "Genel Şikayet", "Çeşitli Talepler"
✅ İYİ: "Çöp konteyneri dolu", "Hasta kedi var", "İmar durumum hatalı", "Sokakta çukur var"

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

    def refine_categories_with_ollama(self, categories: List[str]) -> List[str]:
        """Ollama ile kategorileri düzeltir"""
        try:
            prompt = self.refinement_prompt.format(categories="\n".join(categories))
            
            response = requests.post(
                'http://localhost:11434/api/generate',
                json={
                    'model': self.model_name,
                    'prompt': prompt,
                    'stream': False,
                    'options': {
                        'temperature': 0.3,
                        'top_p': 0.9
                    }
                },
                timeout=180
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
                        refined = parsed.get('refined_categories', categories)
                        
                        # En az 2 kelime kontrolü
                        filtered = []
                        for cat in refined:
                            if isinstance(cat, str) and len(cat.split()) >= 2:
                                filtered.append(cat.strip())
                        
                        logger.info(f"Orijinal: {len(categories)}, Düzeltilmiş: {len(filtered)}")
                        return filtered if filtered else categories
                except Exception as e:
                    logger.warning(f"JSON parse hatası: {e}")
                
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
                
                logger.info(f"Orijinal: {len(categories)}, Düzeltilmiş: {len(refined)}")
                return refined if refined else categories
            else:
                logger.error(f"Ollama hatası: {response.status_code}")
                return categories
                
        except Exception as e:
            logger.error(f"Ollama bağlantı hatası: {e}")
            return categories

    def run_refinement(self):
        """Tek model ile düzeltme yapar"""
        logger.info(f"=== TEK MODEL DÜZELTME: {self.model_name} ===")
        
        # 1. Giriş CSV'sini yükle
        df = self.load_input_csv()
        
        # 2. Kategorileri al
        categories = df['category'].dropna().unique().tolist()
        categories = [str(cat) for cat in categories if pd.notna(cat) and str(cat).strip()]
        logger.info(f"Düzeltilecek kategori sayısı: {len(categories)}")
        
        # 3. Kategorileri küçük gruplar halinde işle (50'şer 50'şer)
        batch_size = 50
        all_refined_categories = []
        category_mapping = {}
        
        for i in range(0, len(categories), batch_size):
            batch = categories[i:i+batch_size]
            logger.info(f"İşleniyor: {i+1}-{min(i+batch_size, len(categories))} / {len(categories)}")
            
            # Ollama ile düzelt
            refined_batch = self.refine_categories_with_ollama(batch)
            
            # Mapping oluştur
            for orig, refined in zip(batch, refined_batch):
                category_mapping[orig] = refined
            
            all_refined_categories.extend(refined_batch)
            
            # Kısa bekleme
            time.sleep(2)
        
        # 4. Düzeltilmiş kategorileri uygula
        df['category'] = df['category'].map(category_mapping)
        
        # 5. Sonuçları kaydet
        output_file = self.output_dir / f"refined_categories_{self.model_name.replace(':', '_').replace('/', '_')}.csv"
        
        # Count ve percentage hesapla
        category_stats = df['category'].value_counts()
        total_count = len(df)
        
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
        
        # Özet
        logger.info(f"\n=== ÖZET ===")
        logger.info(f"Orijinal kategori sayısı: {len(categories)}")
        logger.info(f"Düzeltilmiş kategori sayısı: {len(result_df)}")
        logger.info(f"Kategori sayısı değişimi: {len(result_df) - len(categories)}")

def main():
    """Ana fonksiyon"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('single_model_refinement.log'),
            logging.StreamHandler()
        ]
    )
    
    input_csv = "output/test_800k_full_analysis_20250929_084936/merged_all_categories_correct.csv"
    output_dir = "output/test_800k_full_analysis_20250929_084936"
    model_name = "nous-hermes2-mixtral:latest"  # En iyi model
    
    refinement = SingleModelRefinement(input_csv, output_dir, model_name)
    refinement.run_refinement()

if __name__ == "__main__":
    main()
