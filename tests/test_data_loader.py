"""
Data loader modülü için unit testler
"""

import pytest
import pandas as pd
import tempfile
import os
from pathlib import Path
import sys

# src klasörünü path'e ekle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from data_loader import DataLoader


class TestDataLoader:
    """DataLoader sınıfı testleri"""
    
    def setup_method(self):
        """Test setup"""
        self.data_loader = DataLoader()
        
        # Test verisi oluştur
        self.test_data = pd.DataFrame({
            'ACIKLAMA': [
                'Test açıklama 1',
                'Test açıklama 2', 
                'Test açıklama 3',
                'Test açıklama 4',
                'Test açıklama 5'
            ]
        })
    
    def test_load_parquet(self):
        """Parquet yükleme testi"""
        with tempfile.NamedTemporaryFile(suffix='.parquet', delete=False) as tmp:
            # Test parquet dosyası oluştur
            self.test_data.to_parquet(tmp.name, index=False)
            
            try:
                # Dosyayı yükle
                df = self.data_loader.load_parquet(tmp.name)
                
                # Kontroller
                assert len(df) == 5
                assert 'ID' in df.columns
                assert 'ACIKLAMA' in df.columns
                assert self.data_loader.data is not None
                
            finally:
                os.unlink(tmp.name)
    
    def test_load_parquet_with_sample(self):
        """Parquet örneklem yükleme testi"""
        with tempfile.NamedTemporaryFile(suffix='.parquet', delete=False) as tmp:
            self.test_data.to_parquet(tmp.name, index=False)
            
            try:
                # 3 satır örneklem al
                df = self.data_loader.load_parquet(tmp.name, sample_size=3)
                
                assert len(df) == 3
                assert 'ID' in df.columns
                
            finally:
                os.unlink(tmp.name)
    
    def test_load_csv(self):
        """CSV yükleme testi"""
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False, mode='w', encoding='utf-8') as tmp:
            # Test CSV dosyası oluştur
            self.test_data.to_csv(tmp.name, index=False)
            
            try:
                # Dosyayı yükle
                df = self.data_loader.load_csv(tmp.name)
                
                # Kontroller
                assert len(df) == 5
                assert 'ID' in df.columns
                assert 'ACIKLAMA' in df.columns
                
            finally:
                os.unlink(tmp.name)
    
    def test_create_batches(self):
        """Batch oluşturma testi"""
        # Önce veri yükle
        with tempfile.NamedTemporaryFile(suffix='.parquet', delete=False) as tmp:
            self.test_data.to_parquet(tmp.name, index=False)
            
            try:
                self.data_loader.load_parquet(tmp.name)
                
                # Batch'leri test et
                batches = list(self.data_loader.create_batches(batch_size=2))
                
                assert len(batches) == 3  # 5 satır, 2'şerli batch = 3 batch
                assert len(batches[0]) == 2
                assert len(batches[1]) == 2
                assert len(batches[2]) == 1
                
            finally:
                os.unlink(tmp.name)
    
    def test_get_sample_data(self):
        """Örnek veri testi"""
        with tempfile.NamedTemporaryFile(suffix='.parquet', delete=False) as tmp:
            self.test_data.to_parquet(tmp.name, index=False)
            
            try:
                self.data_loader.load_parquet(tmp.name)
                sample = self.data_loader.get_sample_data(3)
                
                assert len(sample) == 3
                assert 'ACIKLAMA' in sample.columns
                
            finally:
                os.unlink(tmp.name)
    
    def test_get_data_info(self):
        """Veri bilgisi testi"""
        with tempfile.NamedTemporaryFile(suffix='.parquet', delete=False) as tmp:
            self.test_data.to_parquet(tmp.name, index=False)
            
            try:
                self.data_loader.load_parquet(tmp.name)
                info = self.data_loader.get_data_info()
                
                assert info['total_rows'] == 5
                assert 'ACIKLAMA' in info['columns']
                assert 'ID' in info['columns']
                assert info['file_path'] == tmp.name
                
            finally:
                os.unlink(tmp.name)
    
    def test_file_not_found(self):
        """Dosya bulunamadı testi"""
        with pytest.raises(FileNotFoundError):
            self.data_loader.load_parquet('nonexistent_file.parquet')
    
    def test_no_data_error(self):
        """Veri yüklenmeden işlem yapma testi"""
        # Yeni data_loader instance'ı oluştur (setup_method'daki contamination'ı önlemek için)
        clean_loader = DataLoader()
        
        with pytest.raises(ValueError):
            list(clean_loader.create_batches())  # Iterator'ı consume et
        
        with pytest.raises(ValueError):
            clean_loader.get_sample_data()
        
        with pytest.raises(ValueError):
            clean_loader.get_data_info()
