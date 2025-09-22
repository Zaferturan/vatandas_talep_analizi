"""
Multi-label fonksiyonları için unit testler
"""

import pytest
import pandas as pd
import sys
import os

# src klasörünü path'e ekle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from preprocessing import TextPreprocessor
from main import VatandasAnalysisPipeline


class TestMultiLabel:
    """Multi-label testleri"""
    
    def setup_method(self):
        """Test setup"""
        self.preprocessor = TextPreprocessor()
    
    def test_extract_category_signals(self):
        """Kategori sinyalleri çıkarma testi"""
        text = "Sokakta çukur var, ayrıca park temizliği gerekli"
        signals = self.preprocessor._extract_category_signals(text)
        
        # Yol ve park sinyalleri bulunmalı
        assert 'yol_sokak' in signals
        assert 'park_yeşil' in signals
        assert 'sokak' in signals['yol_sokak']
        assert 'park' in signals['park_yeşil']
    
    def test_prepare_chunk_texts(self):
        """Öbek hazırlama testi"""
        chunks = ["Sokakta çukur var büyük", "Aydınlatma sorunu var", "a"]  # Son çok kısa
        prepared = self.preprocessor._prepare_chunk_texts(chunks)
        
        assert len(prepared) == 2  # Kısa öbek filtrelenmeli
        assert all(len(chunk.split()) >= 3 for chunk in prepared)
    
    def test_create_multi_label_dataset(self):
        """Multi-label dataset oluşturma testi"""
        # Test DataFrame
        df = pd.DataFrame({
            'ID': [1, 2],
            'ACIKLAMA': [
                'Sokakta çukur var, ayrıca park temizliği gerekli',
                'Sadece aydınlatma sorunu'
            ]
        })
        
        # Multi-label özelliklerle işle
        processed_df = self.preprocessor.preprocess_dataframe(df, enable_multi_label=True)
        
        # Multi-label dataset oluştur
        ml_df = self.preprocessor.create_multi_label_dataset(processed_df)
        
        # Kontroller
        assert len(ml_df) > len(df)  # Daha fazla satır olmalı (öbekler)
        assert 'original_id' in ml_df.columns
        assert 'chunk_text' in ml_df.columns
        assert 'category_signals' in ml_df.columns
    
    def test_merge_multi_label_results(self):
        """Multi-label sonuçları birleştirme testi"""
        # Mock multi-label sonuçları
        ml_results = pd.DataFrame({
            'original_id': [1, 1, 2, 2, 2],
            'chunk_id': [0, 1, 0, 1, 2],
            'category_name': ['Yol Sorunları', 'Park Temizliği', 'Aydınlatma', 'Su Sorunu', 'Temizlik'],
            'confidence_score': [0.9, 0.8, 0.95, 0.7, 0.85],
            'original_text': ['Text 1', 'Text 1', 'Text 2', 'Text 2', 'Text 2']
        })
        
        # Birleştir
        merged_df = self.preprocessor.merge_multi_label_results(ml_results)
        
        # Kontroller
        assert len(merged_df) == 2  # 2 orijinal kayıt
        assert 'categories' in merged_df.columns
        assert 'category_count' in merged_df.columns
        assert 'all_categories' in merged_df.columns
        
        # ID 1: 2 kategori, ID 2: 3 kategori
        id1_row = merged_df[merged_df['ID'] == 1].iloc[0]
        id2_row = merged_df[merged_df['ID'] == 2].iloc[0]
        
        assert id1_row['category_count'] == 2
        assert id2_row['category_count'] == 3
    
    def test_multi_label_pipeline_integration(self):
        """Multi-label pipeline entegrasyon testi"""
        # Test DataFrame
        test_data = pd.DataFrame({
            'ID': [1, 2, 3],
            'ACIKLAMA': [
                'Sokakta çukur var, ayrıca park temizliği gerekli',
                'Aydınlatma sorunu mevcut ve çöp kutusu eksik',
                'Sadece yol bozukluğu'
            ]
        })
        
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.parquet', delete=False) as tmp:
            try:
                test_data.to_parquet(tmp.name, index=False)
                
                # Multi-label konfigürasyonu
                config = {
                    'data': {'sample_size': 3, 'text_column': 'ACIKLAMA', 'enable_multi_label': True},
                    'embedding': {'model_type': 'dummy', 'model_name': 'mistral', 'batch_size': 4},
                    'clustering': {'method': 'kmeans', 'n_clusters': 2, 'index_type': 'flat'},
                    'labeling': {'llm_model': 'dummy', 'model_name': 'mistral'},
                    'output': {'save_embeddings': False, 'save_clusters': False, 'output_dir': '/tmp/test'}
                }
                
                # Pipeline çalıştır
                pipeline = VatandasAnalysisPipeline(config=config)
                results = pipeline.run_pipeline(tmp.name)
                
                # Sonuçları kontrol et
                assert 'multi_label_stats' in results
                ml_stats = results['multi_label_stats']
                
                assert ml_stats['original_records'] == 3
                assert ml_stats['total_chunks'] > 3  # Öbekler oluşmuş olmalı
                
            finally:
                os.unlink(tmp.name)
    
    def test_category_signals_empty_text(self):
        """Boş metin kategori sinyalleri testi"""
        signals = self.preprocessor._extract_category_signals("")
        assert signals == {}
        
        signals_none = self.preprocessor._extract_category_signals(None)
        assert signals_none == {}
    
    def test_multi_label_features_dataframe(self):
        """Multi-label özellikler DataFrame testi"""
        df = pd.DataFrame({
            'ACIKLAMA': ['Sokak çukur, park temizlik', 'Sadece aydınlatma']
        })
        
        # Multi-label özelliklerle işle
        processed_df = self.preprocessor.preprocess_dataframe(df, enable_multi_label=True)
        
        # Yeni sütunlar eklenmeli
        expected_columns = ['chunk_texts', 'chunk_keywords', 'category_signals']
        for col in expected_columns:
            assert col in processed_df.columns
        
        # İlk satırda çoklu sinyaller olmalı
        assert len(processed_df.iloc[0]['category_signals']) > 0
