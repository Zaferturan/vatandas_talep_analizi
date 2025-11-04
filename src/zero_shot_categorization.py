#!/usr/bin/env python3
"""
Zero-Shot Kategorizasyon - Ana Script
720,000 vatandaş talebini her biri için ayrı ayrı kategori üretir.
"""

import pandas as pd
import requests
import json
import time
import logging
import gc
import argparse
from pathlib import Path
from typing import List, Dict, Tuple
from tqdm import tqdm
import numpy as np
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# Yardımcı modüller
from utils import (
    load_parquet, clean_text, save_checkpoint, 
    estimate_time_remaining, create_output_dir, setup_logging
)

# Konfigürasyon
CATEGORIZATION_PROMPT = """SADECE SORUNU YAZ. 5-8 KELİME.

🚫 BU KELİMELERİ KULLANIRSAN HATA YAPMIŞ OLURSUN:
talep, talebi, rica, istek, başvuru, şikayet, müracaat, 
gerekmektedir, gerekiyor, kategori, vatandaş, sorun

❌ YANLIŞ ÖRNEKLER (YAPMA!):
- "Budama atıklarının alınması talebi" ❌
- "Çöplerin alınması talebi" ❌
- "Ağaç dikilmek talebi" ❌

✅ DOĞRU ÖRNEKLER (BU ŞEKİLDE YAZ):
- "Budama atıkları alınmalı" ✅
- "Çöpler toplanmıyor" ✅
- "Ağaç dikilmeli" ✅

Metin: {text}

Cevap (sadece 5-8 kelime, yukarıdaki yasak kelimeleri kullanma):"""

OLLAMA_CONFIG = {
    'model': 'qwen2.5:3b',     # Test modeli
    'options': {
        'temperature': 0.1,      # Düşük (tutarlılık için)
        'num_predict': 20,       # Maks 20 token (8 kelime)
        'num_gpu': 1,           # GPU kullan
        'num_thread': 4         # CPU thread
    },
    'timeout': 30               # 30 saniye timeout
}

BATCH_SIZE = 500                # Her 500 kayıtta checkpoint (daha sık kaydet)
CHECKPOINT_INTERVAL = 100       # Her 100 kayıtta progress kaydet
PARALLEL_WORKERS = 1            # Tek worker (güvenli)

class ZeroShotCategorizer:
    """Zero-shot kategorizasyon sınıfı"""
    
    def __init__(self, input_file: str, output_dir: str = None):
        self.input_file = Path(input_file)
        self.output_dir = Path(output_dir) if output_dir else Path("output/model_comparison_final")
        
        # Logging setup
        self.logger = setup_logging(self.output_dir / "zero_shot.log")
        
        # İstatistikler
        self.stats = {
            'total_records': 0,
            'processed_records': 0,
            'errors': 0,
            'start_time': None,
            'last_checkpoint': 0
        }
        
        # Output dosyaları
        self.raw_categories_file = self.output_dir / "categories_raw.csv"
        self.error_log_file = self.output_dir / "error_log.txt"
        
        self.logger.info(f"Zero-Shot Categorizer başlatıldı")
        self.logger.info(f"Giriş dosyası: {self.input_file}")
        self.logger.info(f"Çıkış klasörü: {self.output_dir}")
    
    def load_data(self) -> pd.DataFrame:
        """Parquet dosyasını yükler"""
        self.logger.info("Veri yükleniyor...")
        
        # Dosya formatına göre yükle (parquet veya csv)
        if str(self.input_file).endswith('.parquet'):
            df = load_parquet(str(self.input_file))
            text_column = 'ACIKLAMA'
        else:
            import pandas as pd
            df = pd.read_csv(str(self.input_file))
            text_column = 'text' if 'text' in df.columns else 'ACIKLAMA'
        
        # NaN değerleri temizle
        df = df.dropna(subset=[text_column])
        df[text_column] = df[text_column].apply(clean_text)
        
        # Boş metinleri filtrele
        df = df[df[text_column].str.len() > 10]
        
        # ACIKLAMA sütunu olarak standartlaştır
        if text_column != 'ACIKLAMA':
            df['ACIKLAMA'] = df[text_column]
        
        self.stats['total_records'] = len(df)
        self.logger.info(f"Toplam {len(df)} kayıt yüklendi")
        
        return df
    
    def call_ollama(self, text: str, port: int = 11434) -> Tuple[str, float, str]:
        """Ollama API çağrısı yapar"""
        start_time = time.time()
        
        try:
            prompt = CATEGORIZATION_PROMPT.format(text=text)
            
            response = requests.post(
                f'http://localhost:{port}/api/generate',
                json={
                    'model': OLLAMA_CONFIG['model'],
                    'prompt': prompt,
                    'stream': False,
                    'options': OLLAMA_CONFIG['options']
                },
                timeout=OLLAMA_CONFIG['timeout']
            )
            
            processing_time = time.time() - start_time
            
            if response.status_code == 200:
                result = response.json()
                category = result['response'].strip()
                
                # Kategori temizleme
                category = category.replace('"', '').replace('\n', ' ').strip()
                
                # Çok uzun kategorileri kısalt
                words = category.split()
                if len(words) > 8:
                    category = ' '.join(words[:8])
                
                return category, processing_time, ""
            else:
                error_msg = f"API Error: {response.status_code}"
                return "HATA: API Error", processing_time, error_msg
                
        except requests.exceptions.Timeout:
            processing_time = time.time() - start_time
            error_msg = "Timeout after 30 seconds"
            return "HATA: Timeout", processing_time, error_msg
            
        except Exception as e:
            processing_time = time.time() - start_time
            error_msg = f"Unexpected error: {str(e)}"
            return "HATA: Unexpected Error", processing_time, error_msg
    
    def process_text_batch(self, texts: List[str], batch_num: int) -> List[Tuple[str, float, str]]:
        """Paralel olarak metin batch'ini işler"""
        results = []
        
        # Progress bar
        pbar = tqdm(total=len(texts), desc=f"Batch {batch_num}", leave=False)
        
        # Tek port (bağlantı sorunları nedeniyle)
        ports = [11434]
        
        with ThreadPoolExecutor(max_workers=PARALLEL_WORKERS) as executor:
            # Tüm metinleri paralel olarak işle (farklı port'larda)
            future_to_text = {
                executor.submit(self.call_ollama, text, ports[i % len(ports)]): text 
                for i, text in enumerate(texts)
            }
            
            # Sonuçları topla
            for future in as_completed(future_to_text):
                try:
                    result = future.result()
                    results.append(result)
                    pbar.update(1)  # Progress bar güncelle
                except Exception as e:
                    # Hata durumunda varsayılan değer
                    results.append(("HATA: Future Error", 0.0, str(e)))
                    pbar.update(1)
        
        pbar.close()
        return results
    
    def process_batch(self, batch_df: pd.DataFrame, batch_num: int) -> pd.DataFrame:
        """Bir batch'i paralel olarak işler"""
        self.logger.info(f"Batch {batch_num}: {len(batch_df)} kayıt paralel işleniyor...")
        
        # Metinleri listeye çevir
        texts = batch_df['ACIKLAMA'].tolist()
        indices = batch_df.index.tolist()
        
        # Paralel işleme
        batch_results = self.process_text_batch(texts, batch_num)
        
        # Sonuçları DataFrame'e çevir
        results = []
        for i, (category, processing_time, error) in enumerate(batch_results):
            result = {
                'id': indices[i],
                'original_text': texts[i],
                'category': category,
                'processing_time': round(processing_time, 3),
                'error': error
            }
            results.append(result)
            
            # Error log
            if error:
                self.stats['errors'] += 1
                with open(self.error_log_file, 'a', encoding='utf-8') as f:
                    f.write(f"ID: {indices[i]}, Error: {error}, Text: {texts[i][:100]}...\n")
            
            # Progress güncelle
            self.stats['processed_records'] += 1
        
        # İstatistik güncelle
        elapsed = time.time() - self.stats['start_time']
        remaining = estimate_time_remaining(
            self.stats['processed_records'], 
            self.stats['total_records'], 
            elapsed
        )
        
        self.logger.info(f"Batch {batch_num} tamamlandı: {len(results)} kayıt")
        self.logger.info(f"Hız: {self.stats['processed_records']/elapsed:.1f} kayıt/sn, "
                        f"Kalan: {remaining:.1f} saat, Hata: {self.stats['errors']}")
        
        # Batch sonuçlarını DataFrame'e çevir
        batch_results_df = pd.DataFrame(results)
        
        # CSV'ye append et (header sadece ilk batch'te)
        header = (batch_num == 1)
        batch_results_df.to_csv(self.raw_categories_file, mode='a', 
                               header=header, index=False)
        
        return batch_results_df
    
    def run_categorization(self):
        """Ana kategorizasyon sürecini çalıştırır"""
        self.logger.info("=== ZERO-SHOT KATEGORİZASYON BAŞLIYOR ===")
        self.stats['start_time'] = time.time()
        
        # Veri yükle
        df = self.load_data()
        
        # Output dosyasını başlat
        if self.raw_categories_file.exists():
            self.raw_categories_file.unlink()
        
        # Error log dosyasını başlat
        if self.error_log_file.exists():
            self.error_log_file.unlink()
        
        # Batch'ler halinde işle
        total_batches = (len(df) + BATCH_SIZE - 1) // BATCH_SIZE
        
        for batch_num in range(1, total_batches + 1):
            start_idx = (batch_num - 1) * BATCH_SIZE
            end_idx = min(start_idx + BATCH_SIZE, len(df))
            
            batch_df = df.iloc[start_idx:end_idx].copy()
            
            # Batch işle
            batch_results = self.process_batch(batch_df, batch_num)
            
            # Checkpoint kaydet
            checkpoint_file = self.output_dir / f"checkpoint_{batch_num:03d}.csv"
            batch_results.to_csv(checkpoint_file, index=False)
            
            # Memory temizle
            del batch_df, batch_results
            gc.collect()
            
            # İstatistik güncelle
            self.stats['last_checkpoint'] = batch_num
            
            # Batch arası kısa bekleme
            time.sleep(1)
        
        # Final istatistikler
        self.save_statistics()
        
        self.logger.info("=== ZERO-SHOT KATEGORİZASYON TAMAMLANDI ===")
    
    def save_statistics(self):
        """İstatistikleri kaydeder"""
        elapsed_time = time.time() - self.stats['start_time']
        
        stats = {
            'total_records': self.stats['total_records'],
            'processed_records': self.stats['processed_records'],
            'errors': self.stats['errors'],
            'error_rate': round(self.stats['errors'] / self.stats['processed_records'] * 100, 2),
            'processing_time_hours': round(elapsed_time / 3600, 2),
            'avg_time_per_record': round(elapsed_time / self.stats['processed_records'], 3),
            'records_per_second': round(self.stats['processed_records'] / elapsed_time, 2),
            'last_checkpoint': self.stats['last_checkpoint']
        }
        
        # JSON olarak kaydet
        stats_file = self.output_dir / "statistics.json"
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        
        # Log'a yazdır
        self.logger.info("=== İSTATİSTİKLER ===")
        for key, value in stats.items():
            self.logger.info(f"{key}: {value}")
        
        return stats

def main():
    """Ana fonksiyon"""
    parser = argparse.ArgumentParser(description='Zero-Shot Kategorizasyon')
    parser.add_argument('--input', '-i', 
                       default='data/ACIKLAMALAR.parquet',
                       help='Giriş parquet dosyası')
    parser.add_argument('--output', '-o',
                       help='Çıkış klasörü (opsiyonel)')
    parser.add_argument('--batch_size', '-b',
                       type=int, default=1000,
                       help='Batch boyutu')
    parser.add_argument('--workers', '-w',
                       type=int, default=8,
                       help='Paralel worker sayısı')
    parser.add_argument('--model', '-m',
                       default='llama3:latest',
                       help='Ollama model adı')
    
    args = parser.parse_args()
    
    # Categorizer oluştur ve çalıştır
    categorizer = ZeroShotCategorizer(args.input, args.output)
    
    # Batch size'ı güncelle
    global BATCH_SIZE, PARALLEL_WORKERS
    BATCH_SIZE = args.batch_size
    PARALLEL_WORKERS = args.workers
    
    # Model'i güncelle
    OLLAMA_CONFIG['model'] = args.model
    
    categorizer.run_categorization()

if __name__ == "__main__":
    main()
