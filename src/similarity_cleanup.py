#!/usr/bin/env python3
"""
Benzerlik Temizliği - Cosine Similarity ile Benzer Kategorileri Birleştir
"""

import pandas as pd
import numpy as np
import json
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Set
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
import argparse
from collections import defaultdict

# Yardımcı modüller
from utils import setup_logging

class SimilarityCleaner:
    """Benzerlik temizliği sınıfı"""
    
    def __init__(self, input_file: str, output_dir: str = None, similarity_threshold: float = 0.85):
        self.input_file = Path(input_file)
        self.output_dir = Path(output_dir) if output_dir else self.input_file.parent
        self.similarity_threshold = similarity_threshold
        
        # Logging setup
        self.logger = setup_logging(self.output_dir / "similarity_cleanup.log")
        
        # Output dosyaları
        self.cleaned_categories_file = self.output_dir / "categories_cleaned.csv"
        self.mapping_file = self.output_dir / "category_mapping.json"
        self.similarity_stats_file = self.output_dir / "similarity_statistics.json"
        
        self.logger.info(f"Similarity Cleaner başlatıldı")
        self.logger.info(f"Giriş dosyası: {self.input_file}")
        self.logger.info(f"Benzerlik eşiği: {similarity_threshold}")
    
    def load_categories(self) -> pd.DataFrame:
        """Ham kategorileri yükler"""
        self.logger.info("Ham kategoriler yükleniyor...")
        
        df = pd.read_csv(self.input_file)
        
        # Hata kategorilerini filtrele
        df = df[~df['category'].str.startswith('HATA:', na=False)]
        
        # Boş kategorileri filtrele
        df = df[df['category'].str.len() > 2]
        
        self.logger.info(f"Toplam {len(df)} geçerli kategori yüklendi")
        
        return df
    
    def generate_embeddings(self, categories: List[str]) -> np.ndarray:
        """Kategoriler için embedding üretir"""
        self.logger.info("Embedding'ler üretiliyor...")
        
        # GPU ile sentence transformer
        model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        
        # Batch'ler halinde embedding üret
        batch_size = 1000
        embeddings = []
        
        for i in tqdm(range(0, len(categories), batch_size), desc="Embedding üretimi"):
            batch = categories[i:i+batch_size]
            batch_embeddings = model.encode(batch, show_progress_bar=False)
            embeddings.append(batch_embeddings)
        
        # Tüm embedding'leri birleştir
        all_embeddings = np.vstack(embeddings)
        
        self.logger.info(f"Embedding boyutu: {all_embeddings.shape}")
        
        return all_embeddings
    
    def find_similar_groups(self, categories: List[str], embeddings: np.ndarray) -> Dict[int, List[int]]:
        """Benzer kategorileri gruplar"""
        self.logger.info("Benzer kategoriler bulunuyor...")
        
        # Cosine similarity matrisi hesapla
        similarity_matrix = cosine_similarity(embeddings)
        
        # Benzerlik eşiğinin üstündeki kategorileri bul
        similar_pairs = []
        for i in range(len(categories)):
            for j in range(i + 1, len(categories)):
                if similarity_matrix[i][j] > self.similarity_threshold:
                    similar_pairs.append((i, j, similarity_matrix[i][j]))
        
        self.logger.info(f"{len(similar_pairs)} benzer çift bulundu")
        
        # Union-Find algoritması ile grupları bul
        parent = list(range(len(categories)))
        
        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]
        
        def union(x, y):
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py
        
        # Benzer çiftleri birleştir
        for i, j, similarity in similar_pairs:
            union(i, j)
        
        # Grupları oluştur
        groups = defaultdict(list)
        for i in range(len(categories)):
            groups[find(i)].append(i)
        
        # Tek elemanlı grupları filtrele
        similar_groups = {k: v for k, v in groups.items() if len(v) > 1}
        
        self.logger.info(f"{len(similar_groups)} benzer grup bulundu")
        
        return similar_groups
    
    def select_best_category(self, group_indices: List[int], categories: List[str], 
                           category_counts: Dict[str, int]) -> str:
        """Grup içinde en iyi kategoriyi seçer"""
        group_categories = [categories[i] for i in group_indices]
        
        # En sık olan kategoriyi seç
        best_category = max(group_categories, key=lambda x: category_counts.get(x, 0))
        
        # Eğer aynı sıklıkta ise en kısa olanı seç
        max_count = category_counts.get(best_category, 0)
        candidates = [cat for cat in group_categories if category_counts.get(cat, 0) == max_count]
        
        if len(candidates) > 1:
            best_category = min(candidates, key=len)
        
        return best_category
    
    def create_mapping(self, categories: List[str], similar_groups: Dict[int, List[int]], 
                      category_counts: Dict[str, int]) -> Dict[str, str]:
        """Kategori mapping'i oluşturur"""
        self.logger.info("Kategori mapping'i oluşturuluyor...")
        
        mapping = {}
        
        # Benzer gruplar için mapping
        for group_indices in similar_groups.values():
            best_category = self.select_best_category(group_indices, categories, category_counts)
            
            for idx in group_indices:
                original_category = categories[idx]
                if original_category != best_category:
                    mapping[original_category] = best_category
        
        # Tek kalan kategoriler için kendilerini map et
        for category in categories:
            if category not in mapping:
                mapping[category] = category
        
        self.logger.info(f"Mapping oluşturuldu: {len(mapping)} kategori")
        
        return mapping
    
    def apply_mapping(self, df: pd.DataFrame, mapping: Dict[str, str]) -> pd.DataFrame:
        """Mapping'i uygular"""
        self.logger.info("Mapping uygulanıyor...")
        
        # Kategori mapping'i uygula
        df['cleaned_category'] = df['category'].map(mapping)
        
        # Temizlenmiş kategorilerin sayısını hesapla
        cleaned_counts = df['cleaned_category'].value_counts()
        
        # Sonuç DataFrame'i oluştur
        result_data = []
        for category, count in cleaned_counts.items():
            # Orijinal kategorileri bul
            original_categories = df[df['cleaned_category'] == category]['category'].unique()
            similar_to = [cat for cat in original_categories if cat != category]
            
            percentage = (count / len(df)) * 100
            
            result_data.append({
                'category': category,
                'count': count,
                'percentage': round(percentage, 2),
                'similar_to': ','.join(similar_to) if similar_to else ''
            })
        
        result_df = pd.DataFrame(result_data)
        result_df = result_df.sort_values('count', ascending=False)
        
        self.logger.info(f"Temizlenmiş kategori sayısı: {len(result_df)}")
        
        return result_df
    
    def save_statistics(self, original_count: int, cleaned_count: int, 
                       similar_groups: Dict[int, List[int]], mapping: Dict[str, str]):
        """İstatistikleri kaydeder"""
        stats = {
            'original_categories': original_count,
            'cleaned_categories': cleaned_count,
            'reduction_percentage': round((1 - cleaned_count / original_count) * 100, 2),
            'similar_groups': len(similar_groups),
            'mapped_categories': len([k for k, v in mapping.items() if k != v]),
            'similarity_threshold': self.similarity_threshold
        }
        
        # JSON olarak kaydet
        with open(self.similarity_stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        
        # Log'a yazdır
        self.logger.info("=== BENZERLİK İSTATİSTİKLERİ ===")
        for key, value in stats.items():
            self.logger.info(f"{key}: {value}")
        
        return stats
    
    def run_cleanup(self):
        """Ana temizlik sürecini çalıştırır"""
        self.logger.info("=== BENZERLİK TEMİZLİĞİ BAŞLIYOR ===")
        
        # Ham kategorileri yükle
        df = self.load_categories()
        original_count = df['category'].nunique()
        
        # Kategori sayılarını hesapla
        category_counts = df['category'].value_counts().to_dict()
        categories = list(category_counts.keys())
        
        self.logger.info(f"Orijinal benzersiz kategori sayısı: {original_count}")
        
        # Embedding'ler üret
        embeddings = self.generate_embeddings(categories)
        
        # Benzer grupları bul
        similar_groups = self.find_similar_groups(categories, embeddings)
        
        # Mapping oluştur
        mapping = self.create_mapping(categories, similar_groups, category_counts)
        
        # Mapping'i uygula
        cleaned_df = self.apply_mapping(df, mapping)
        
        # Sonuçları kaydet
        cleaned_df.to_csv(self.cleaned_categories_file, index=False, encoding='utf-8')
        
        # Mapping'i kaydet
        with open(self.mapping_file, 'w', encoding='utf-8') as f:
            json.dump(mapping, f, indent=2, ensure_ascii=False)
        
        # İstatistikleri kaydet
        self.save_statistics(original_count, len(cleaned_df), similar_groups, mapping)
        
        self.logger.info("=== BENZERLİK TEMİZLİĞİ TAMAMLANDI ===")
        
        return cleaned_df, mapping

def main():
    """Ana fonksiyon"""
    parser = argparse.ArgumentParser(description='Benzerlik Temizliği')
    parser.add_argument('--input', '-i', 
                       help='Ham kategoriler CSV dosyası')
    parser.add_argument('--output', '-o',
                       help='Çıkış klasörü (opsiyonel)')
    parser.add_argument('--threshold', '-t',
                       type=float, default=0.85,
                       help='Benzerlik eşiği (0.0-1.0)')
    
    args = parser.parse_args()
    
    if not args.input:
        # Varsayılan dosya bul
        output_dirs = list(Path('output').glob('zero_shot_*'))
        if output_dirs:
            latest_dir = max(output_dirs, key=lambda x: x.stat().st_mtime)
            args.input = latest_dir / "categories_raw.csv"
        else:
            print("Hata: Giriş dosyası bulunamadı!")
            return
    
    # Cleaner oluştur ve çalıştır
    cleaner = SimilarityCleaner(args.input, args.output, args.threshold)
    cleaner.run_cleanup()

if __name__ == "__main__":
    main()





