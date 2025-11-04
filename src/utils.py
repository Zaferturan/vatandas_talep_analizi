"""
Yardımcı fonksiyonlar - logger, timer, sistem bilgisi
Bursa Nilüfer Belediyesi
"""

import logging
import time
import psutil
from typing import Dict, List, Optional
from datetime import datetime

# GPU monitoring
try:
    import pynvml
    pynvml.nvmlInit()
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    pynvml = None
except Exception as e:
    GPU_AVAILABLE = False
    pynvml = None


class Logger:
    """Logging sınıfı"""
    
    def __init__(self, log_level: str = "INFO", name: str = "vatandas_analiz"):
        self.logger = logging.getLogger(name)
        
        # Log level ayarla
        level = getattr(logging, log_level.upper(), logging.INFO)
        self.logger.setLevel(level)
        
        # Handler yoksa ekle
        if not self.logger.handlers:
            # Console handler
            console_handler = logging.StreamHandler()
            console_handler.setLevel(level)
            
            # Formatter
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            console_handler.setFormatter(formatter)
            
            self.logger.addHandler(console_handler)
    
    def info(self, message: str):
        """Info log"""
        self.logger.info(message)
    
    def error(self, message: str):
        """Error log"""
        self.logger.error(message)
    
    def debug(self, message: str):
        """Debug log"""
        self.logger.debug(message)
    
    def warning(self, message: str):
        """Warning log"""
        self.logger.warning(message)


class Timer:
    """Zaman ölçüm sınıfı"""
    
    def __init__(self):
        self.start_time = None
        self.end_time = None
    
    def start(self):
        """Zamanlayıcıyı başlatır"""
        self.start_time = time.time()
        self.end_time = None
    
    def stop(self) -> float:
        """Zamanlayıcıyı durdurur ve süreyi döner"""
        if self.start_time is None:
            raise ValueError("Timer henüz başlatılmamış")
        
        self.end_time = time.time()
        elapsed_time = self.end_time - self.start_time
        return elapsed_time
    
    def elapsed(self) -> float:
        """Başlangıçtan itibaren geçen süreyi döner (timer'ı durdurmadan)"""
        if self.start_time is None:
            raise ValueError("Timer henüz başlatılmamış")
        
        current_time = time.time()
        return current_time - self.start_time
    
    def reset(self):
        """Timer'ı sıfırlar"""
        self.start_time = None
        self.end_time = None


class SystemMonitor:
    """Sistem kaynak monitörü"""
    
    @staticmethod
    def get_system_info() -> Dict:
        """Sistem bilgilerini döner"""
        try:
            memory = psutil.virtual_memory()
            disk = psutil.disk_usage('/')
            
            system_info = {
                'cpu_count': psutil.cpu_count(),
                'cpu_percent': psutil.cpu_percent(interval=1),
                'memory_total': memory.total,
                'memory_available': memory.available,
                'memory_percent': memory.percent,
                'memory_used': memory.used,
                'disk_total': disk.total,
                'disk_used': disk.used,
                'disk_percent': (disk.used / disk.total) * 100,
                'timestamp': datetime.now().isoformat()
            }
            
            # GPU bilgilerini ekle
            gpu_info = SystemMonitor.get_gpu_info()
            if gpu_info:
                system_info.update(gpu_info)
            
            return system_info
        except Exception as e:
            return {
                'error': str(e),
                'cpu_percent': 0.0,
                'memory_percent': 0.0,
                'timestamp': datetime.now().isoformat()
            }
    
    @staticmethod
    def get_memory_usage() -> Dict:
        """Bellek kullanımını döner"""
        try:
            memory = psutil.virtual_memory()
            
            return {
                'total': memory.total,
                'available': memory.available,
                'percent': memory.percent,
                'used': memory.used,
                'free': memory.free,
                'active': getattr(memory, 'active', 0),
                'inactive': getattr(memory, 'inactive', 0),
                'buffers': getattr(memory, 'buffers', 0),
                'cached': getattr(memory, 'cached', 0),
                'shared': getattr(memory, 'shared', 0)
            }
        except Exception as e:
            return {'error': str(e)}
    
    @staticmethod
    def get_cpu_usage() -> float:
        """CPU kullanımını döner"""
        try:
            return psutil.cpu_percent(interval=1)
        except Exception:
            return 0.0
    
    @staticmethod
    def get_disk_usage(path: str = '/') -> Dict:
        """Disk kullanımını döner"""
        try:
            disk = psutil.disk_usage(path)
            
            return {
                'total': disk.total,
                'used': disk.used,
                'free': disk.free,
                'percent': (disk.used / disk.total) * 100
            }
        except Exception as e:
            return {'error': str(e)}
    
    @staticmethod
    def get_process_info() -> Dict:
        """Mevcut process bilgilerini döner"""
        try:
            process = psutil.Process()
            
            return {
                'pid': process.pid,
                'name': process.name(),
                'cpu_percent': process.cpu_percent(),
                'memory_percent': process.memory_percent(),
                'memory_info': process.memory_info()._asdict(),
                'create_time': process.create_time(),
                'status': process.status()
            }
        except Exception as e:
            return {'error': str(e)}
    
    @classmethod
    def log_system_status(cls, logger: logging.Logger):
        """Sistem durumunu loglar"""
        try:
            info = cls.get_system_info()
            logger.info(f"Sistem durumu - CPU: {info['cpu_percent']:.1f}%, "
                       f"RAM: {info['memory_percent']:.1f}%, "
                       f"Disk: {info.get('disk_percent', 0):.1f}%")
        except Exception as e:
            logger.warning(f"Sistem durumu alınamadı: {e}")
    
    @staticmethod
    def get_gpu_info() -> Optional[Dict]:
        """GPU ve VRAM bilgilerini döner"""
        if not GPU_AVAILABLE:
            return None
        
        try:
            gpu_info = {
                'gpu_available': True,
                'gpu_count': pynvml.nvmlDeviceGetCount(),
                'gpus': []
            }
            
            total_vram_used = 0
            total_vram_total = 0
            
            for i in range(gpu_info['gpu_count']):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                
                # GPU adı
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode('utf-8')
                
                # VRAM bilgileri
                memory_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                
                # GPU kullanımı
                try:
                    gpu_util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    gpu_percent = gpu_util.gpu
                except:
                    gpu_percent = 0
                
                # Sıcaklık
                try:
                    temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                except:
                    temp = 0
                
                gpu_data = {
                    'gpu_id': i,
                    'name': name,
                    'memory_total': memory_info.total,
                    'memory_used': memory_info.used,
                    'memory_free': memory_info.free,
                    'memory_percent': (memory_info.used / memory_info.total) * 100,
                    'gpu_percent': gpu_percent,
                    'temperature': temp
                }
                
                gpu_info['gpus'].append(gpu_data)
                total_vram_used += memory_info.used
                total_vram_total += memory_info.total
            
            # Toplam VRAM bilgileri
            gpu_info.update({
                'vram_total': total_vram_total,
                'vram_used': total_vram_used,
                'vram_free': total_vram_total - total_vram_used,
                'vram_percent': (total_vram_used / total_vram_total) * 100 if total_vram_total > 0 else 0
            })
            
            return gpu_info
            
        except Exception as e:
            return {
                'gpu_available': False,
                'error': str(e)
            }
    
    @staticmethod
    def get_vram_usage() -> Dict:
        """VRAM kullanımını döner"""
        gpu_info = SystemMonitor.get_gpu_info()
        
        if not gpu_info or not gpu_info.get('gpu_available'):
            return {'error': 'GPU bulunamadı'}
        
        return {
            'total': gpu_info['vram_total'],
            'used': gpu_info['vram_used'],
            'free': gpu_info['vram_free'],
            'percent': gpu_info['vram_percent']
        }
    
    @classmethod
    def log_gpu_status(cls, logger: logging.Logger):
        """GPU durumunu loglar"""
        gpu_info = cls.get_gpu_info()
        
        if gpu_info and gpu_info.get('gpu_available'):
            logger.info(f"GPU durumu - VRAM: {gpu_info['vram_percent']:.1f}%, "
                       f"GPU: {gpu_info['gpus'][0]['gpu_percent']:.1f}%, "
                       f"Sıcaklık: {gpu_info['gpus'][0]['temperature']}°C")
        else:
            logger.warning("GPU bilgisi alınamadı")


def format_bytes(bytes_value: int) -> str:
    """Byte değerini okunabilir formata çevirir"""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_value < 1024.0:
            return f"{bytes_value:.1f} {unit}"
        bytes_value /= 1024.0
    return f"{bytes_value:.1f} PB"


def format_duration(seconds: float) -> str:
    """Saniye değerini okunabilir süre formatına çevirir"""
    if seconds < 60:
        return f"{seconds:.1f} saniye"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f} dakika"
    else:
        hours = seconds / 3600
        return f"{hours:.1f} saat"


# Zero-shot kategorizasyon için yeni fonksiyonlar
import pandas as pd
from pathlib import Path
import gc


def load_parquet(file_path: str) -> pd.DataFrame:
    """Parquet dosyasını yükler"""
    return pd.read_csv(file_path) if file_path.endswith('.csv') else pd.read_parquet(file_path)


def clean_text(text: str) -> str:
    """Metin temizleme"""
    if pd.isna(text):
        return ""
    
    text = str(text)
    text = text.strip()
    
    # Çoklu boşlukları tek boşluk yap
    import re
    text = re.sub(r'\s+', ' ', text)
    
    return text


def save_checkpoint(data: pd.DataFrame, batch_num: int, output_dir: Path):
    """Checkpoint kaydet"""
    checkpoint_file = output_dir / f"checkpoint_{batch_num:03d}.csv"
    data.to_csv(checkpoint_file, index=False)


def estimate_time_remaining(processed: int, total: int, elapsed: float) -> float:
    """Kalan süre tahmini (saat)"""
    if processed == 0:
        return 0.0
    
    rate = processed / elapsed  # kayıt/saniye
    remaining = (total - processed) / rate  # saniye
    return remaining / 3600  # saat


def create_output_dir() -> Path:
    """Timestamp'li çıkış klasörü oluştur"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(f"output/zero_shot_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def setup_logging(log_file: Path) -> logging.Logger:
    """Logging setup"""
    logger = logging.getLogger('zero_shot')
    logger.setLevel(logging.INFO)
    
    # Handler yoksa ekle
    if not logger.handlers:
        # File handler
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
    
    return logger
