"""
Veri yükleme modülü - Parquet/CSV okuma, batch işleme
Bursa Nilüfer Belediyesi
"""

import pandas as pd
from typing import Optional, Iterator
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class DataLoader:
    """Veri yükleme ve batch işleme sınıfı"""
    
    def __init__(self):
        self.data = None
        self.file_path = None
    
    def load_parquet(self, file_path: str, sample_size: Optional[int] = None) -> pd.DataFrame:
        """Parquet dosyasını yükler"""
        try:
            logger.info(f"Parquet dosyası yükleniyor: {file_path}")
            
            # Dosya kontrolü
            if not Path(file_path).exists():
                raise FileNotFoundError(f"Dosya bulunamadı: {file_path}")
            
            # Parquet dosyasını yükle
            df = pd.read_parquet(file_path)
            
            # ID sütunu yoksa ekle
            if 'ID' not in df.columns:
                df.reset_index(inplace=True)
                df.rename(columns={'index': 'ID'}, inplace=True)
            
            # Örnek boyutu belirtilmişse
            if sample_size and sample_size < len(df):
                df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
                logger.info(f"Örneklem alındı: {sample_size} satır")
            
            self.data = df
            self.file_path = file_path
            
            logger.info(f"Veri yüklendi: {len(df)} satır, {len(df.columns)} sütun")
            return df
            
        except Exception as e:
            logger.error(f"Parquet yükleme hatası: {e}")
            raise
    
    def load_csv(self, file_path: str, sample_size: Optional[int] = None, encoding: str = 'utf-8') -> pd.DataFrame:
        """CSV dosyasını yükler"""
        try:
            logger.info(f"CSV dosyası yükleniyor: {file_path}")
            
            # Dosya kontrolü
            if not Path(file_path).exists():
                raise FileNotFoundError(f"Dosya bulunamadı: {file_path}")
            
            # CSV dosyasını yükle
            df = pd.read_csv(file_path, encoding=encoding)
            
            # ID sütunu yoksa ekle
            if 'ID' not in df.columns:
                df.reset_index(inplace=True)
                df.rename(columns={'index': 'ID'}, inplace=True)
            
            # Örnek boyutu belirtilmişse
            if sample_size and sample_size < len(df):
                df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
                logger.info(f"Örneklem alındı: {sample_size} satır")
            
            self.data = df
            self.file_path = file_path
            
            logger.info(f"Veri yüklendi: {len(df)} satır, {len(df.columns)} sütun")
            return df
            
        except Exception as e:
            logger.error(f"CSV yükleme hatası: {e}")
            raise
    
    def create_batches(self, batch_size: int = 1000) -> Iterator[pd.DataFrame]:
        """Veriyi batch'lere böler"""
        if self.data is None:
            raise ValueError("Önce veri yüklenmelidir")
        
        total_rows = len(self.data)
        logger.info(f"Batch işleme başlıyor: {total_rows} satır, batch boyutu: {batch_size}")
        
        for start_idx in range(0, total_rows, batch_size):
            end_idx = min(start_idx + batch_size, total_rows)
            batch = self.data.iloc[start_idx:end_idx].copy()
            
            logger.debug(f"Batch hazırlandı: {start_idx}-{end_idx} ({len(batch)} satır)")
            yield batch
    
    def get_sample_data(self, n: int = 10) -> pd.DataFrame:
        """Örnek veri döner"""
        if self.data is None:
            raise ValueError("Önce veri yüklenmelidir")
        
        return self.data.head(n)
    
    def get_data_info(self) -> dict:
        """Veri bilgilerini döner"""
        if self.data is None:
            raise ValueError("Önce veri yüklenmelidir")
        
        return {
            'total_rows': len(self.data),
            'columns': self.data.columns.tolist(),
            'file_path': self.file_path,
            'memory_usage': self.data.memory_usage(deep=True).sum(),
            'null_counts': self.data.isnull().sum().to_dict()
        }
    
    def save_sample_dataset(self, output_path: str, sample_size: int = 10000):
        """Test için küçük dataset kaydeder"""
        if self.data is None:
            raise ValueError("Önce veri yüklenmelidir")
        
        sample_data = self.data.sample(n=min(sample_size, len(self.data)), random_state=42)
        sample_data.to_parquet(output_path, index=False)
        
        logger.info(f"Test dataset kaydedildi: {output_path} ({len(sample_data)} satır)")
