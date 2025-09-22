"""
Pipeline entegrasyon testi
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import os
import sys

# src klasörünü path'e ekle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from main import VatandasAnalysisPipeline


class TestPipelineIntegration:
    """Pipeline entegrasyon testleri"""
    
    def setup_method(self):
        """Test setup"""
        # Test konfigürasyonu
        self.config = {
            'data': {
                'sample_size': 50,  # Küçük test için
                'text_column': 'ACIKLAMA'
            },
            'embedding': {
                'model_type': 'dummy',
                'model_name': 'mistral',
                'batch_size': 10
            },
            'clustering': {
                'method': 'kmeans',
                'n_clusters': 3,
                'index_type': 'flat'
            },
            'labeling': {
                'llm_model': 'dummy',
                'model_name': 'mistral'
            },
            'output': {
                'save_embeddings': False,  # Test için kaydetme
                'save_clusters': False,
                'output_dir': '/tmp/test_output'
            }
        }
    
    def test_full_pipeline_small_data(self):
        """Küçük veri ile tam pipeline testi"""
        # Test verisi oluştur
        test_data = pd.DataFrame({
            'ID': range(1, 21),
            'ACIKLAMA': [
                f'Sokakta çukur var {i}' if i % 3 == 0 
                else f'Aydınlatma sorunu {i}' if i % 3 == 1
                else f'Park temizliği gerekli {i}'
                for i in range(1, 21)
            ]
        })
        
        with tempfile.NamedTemporaryFile(suffix='.parquet', delete=False) as tmp:
            try:
                # Test verisini kaydet
                test_data.to_parquet(tmp.name, index=False)
                
                # Pipeline'ı çalıştır
                pipeline = VatandasAnalysisPipeline(config=self.config)
                results = pipeline.run_pipeline(tmp.name, enable_multi_label=False)
                
                # Sonuçları kontrol et
                assert 'data_info' in results
                assert 'preprocessing_stats' in results
                assert 'embedding_info' in results
                assert 'cluster_stats' in results
                assert 'category_labels' in results
                
                # Veri bilgileri
                assert results['data_info']['total_rows'] <= 50
                
                # Cluster bilgileri
                assert results['cluster_stats']['n_clusters'] <= 3
                
                # Kategori bilgileri
                assert len(results['category_labels']) > 0
                
            finally:
                os.unlink(tmp.name)
    
    def test_pipeline_components_initialization(self):
        """Pipeline bileşenlerinin başlatılması testi"""
        pipeline = VatandasAnalysisPipeline(config=self.config)
        
        # Bileşenlerin var olduğunu kontrol et
        assert pipeline.data_loader is not None
        assert pipeline.preprocessor is not None
        assert pipeline.embedder is not None
        assert pipeline.cluster_analyzer is not None
        assert pipeline.labeler is not None
        assert pipeline.system_monitor is not None
        assert pipeline.timer is not None
    
    def test_pipeline_config(self):
        """Pipeline konfigürasyonu testi"""
        pipeline = VatandasAnalysisPipeline(config=self.config)
        
        # Konfigürasyon değerlerini kontrol et
        assert pipeline.config['data']['sample_size'] == 50
        assert pipeline.config['embedding']['model_type'] == 'dummy'
        assert pipeline.config['clustering']['method'] == 'kmeans'
        assert pipeline.config['labeling']['llm_model'] == 'dummy'
    
    def test_pipeline_error_handling(self):
        """Pipeline hata yönetimi testi"""
        pipeline = VatandasAnalysisPipeline(config=self.config)
        
        # Var olmayan dosya ile test
        with pytest.raises(Exception):  # FileNotFoundError veya başka hata
            pipeline.run_pipeline('nonexistent_file.parquet')
    
    def test_pipeline_with_minimal_data(self):
        """Minimal veri ile pipeline testi"""
        # Çok küçük test verisi
        test_data = pd.DataFrame({
            'ID': [1, 2],
            'ACIKLAMA': ['Test metin 1', 'Test metin 2']
        })
        
        with tempfile.NamedTemporaryFile(suffix='.parquet', delete=False) as tmp:
            try:
                test_data.to_parquet(tmp.name, index=False)
                
                # Minimal konfigürasyon
                minimal_config = self.config.copy()
                minimal_config['clustering']['n_clusters'] = 2
                minimal_config['data']['sample_size'] = 2  # Çok küçük sample
                
                pipeline = VatandasAnalysisPipeline(config=minimal_config)
                results = pipeline.run_pipeline(tmp.name, enable_multi_label=False)
                
                # Temel sonuçların var olduğunu kontrol et
                assert results is not None
                assert 'data_info' in results
                
            finally:
                os.unlink(tmp.name)
