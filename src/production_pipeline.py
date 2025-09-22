#!/usr/bin/env python3
"""
Production Pipeline - Tam veri işleme (722k satır)
Bursa Nilüfer Belediyesi
"""

import logging
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import time
from datetime import datetime

from main import VatandasAnalysisPipeline
from utils import SystemMonitor, format_bytes, format_duration

# Production logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('production_analiz.log'),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)


class ProductionPipeline:
    """Production veri işleme pipeline'ı"""
    
    def __init__(self):
        self.batch_size = 5000  # Bellek dostu batch boyutu
        self.embedding_batch_size = 100  # Embedding için küçük batch
        self.max_clusters = 100  # Maximum cluster sayısı
        
        # Production konfigürasyonu
        self.config = {
            'data': {
                'sample_size': None,  # Tüm veri
                'text_column': 'ACIKLAMA',
                'enable_multi_label': False  # İlk aşamada standart
            },
            'embedding': {
                'model_type': 'dummy',  # Production'da ollama kullanılabilir
                'model_name': 'mistral',
                'batch_size': self.embedding_batch_size
            },
            'clustering': {
                'method': 'kmeans',
                'n_clusters': None,  # Otomatik belirleme
                'index_type': 'ivf'  # Hızlı index
            },
            'labeling': {
                'llm_model': 'dummy',  # Production'da ollama
                'model_name': 'mistral'
            },
            'output': {
                'save_embeddings': True,
                'save_clusters': True,
                'output_dir': '../production_output'
            }
        }
        
        self.system_monitor = SystemMonitor()
    
    def run_full_analysis(self, data_path: str) -> dict:
        """Tam veri analizi çalıştırır"""
        logger.info("=== PRODUCTION VERİ ANALİZİ BAŞLATIYOR ===")
        logger.info(f"Veri yolu: {data_path}")
        
        start_time = time.time()
        
        try:
            # 1. Veri boyutunu kontrol et
            logger.info("1. VERİ BOYUTU KONTROLÜ")
            data_info = self._check_data_size(data_path)
            
            # 2. Bellek ve sistem kontrolü
            logger.info("2. SİSTEM KAYNAK KONTROLÜ")
            self._check_system_resources(data_info)
            
            # 3. Batch işleme stratejisi
            logger.info("3. BATCH STRATEJİSİ BELİRLEME")
            batch_strategy = self._determine_batch_strategy(data_info)
            
            # 4. Pipeline'ı çalıştır
            logger.info("4. PRODUCTION PIPELINE")
            results = self._run_batch_pipeline(data_path, batch_strategy)
            
            # 5. Sonuçları birleştir ve kaydet
            logger.info("5. SONUÇLARI BİRLEŞTİR VE KAYDET")
            final_results = self._consolidate_results(results)
            
            total_time = time.time() - start_time
            logger.info(f"=== PRODUCTION ANALİZ TAMAMLANDI ({format_duration(total_time)}) ===")
            
            return final_results
            
        except Exception as e:
            logger.error(f"Production pipeline hatası: {e}")
            raise
    
    def _check_data_size(self, data_path: str) -> dict:
        """Veri boyutunu kontrol eder"""
        try:
            # Parquet dosya bilgilerini al
            file_size = Path(data_path).stat().st_size
            
            # Tam veriyi oku (parquet nrows desteklemiyor)
            full_df = pd.read_parquet(data_path)
            
            # İlk 1000 satırı sample olarak al
            sample_df = full_df.head(1000)
            total_rows = len(full_df)
            
            data_info = {
                'file_path': data_path,
                'file_size_bytes': file_size,
                'file_size_mb': file_size / (1024 * 1024),
                'total_rows': total_rows,
                'columns': full_df.columns.tolist(),
                'estimated_memory_mb': (full_df.memory_usage(deep=True).sum()) / (1024 * 1024),
                'avg_text_length': full_df['ACIKLAMA'].str.len().mean()
            }
            
            logger.info(f"Veri analizi:")
            logger.info(f"  - Dosya boyutu: {format_bytes(file_size)}")
            logger.info(f"  - Toplam satır: {total_rows:,}")
            logger.info(f"  - Tahmini bellek: {data_info['estimated_memory_mb']:.1f} MB")
            logger.info(f"  - Ortalama metin uzunluğu: {data_info['avg_text_length']:.0f} karakter")
            
            return data_info
            
        except Exception as e:
            logger.error(f"Veri boyutu kontrolü hatası: {e}")
            raise
    
    def _check_system_resources(self, data_info: dict):
        """Sistem kaynaklarını kontrol eder"""
        sys_info = self.system_monitor.get_system_info()
        
        # Bellek kontrolü
        available_memory_gb = sys_info['memory_available'] / (1024**3)
        required_memory_gb = data_info['estimated_memory_mb'] / 1024
        
        logger.info(f"Sistem kaynakları:")
        logger.info(f"  - Mevcut RAM: {available_memory_gb:.1f} GB")
        logger.info(f"  - Gerekli RAM: {required_memory_gb:.1f} GB")
        logger.info(f"  - CPU çekirdek: {sys_info['cpu_count']}")
        
        # Uyarılar
        if required_memory_gb > available_memory_gb * 0.8:
            logger.warning("⚠️  Bellek yetersiz olabilir, batch boyutunu küçültün")
        
        if data_info['total_rows'] > 100000:
            logger.info("💡 Büyük veri seti, batch işleme önerilir")
    
    def _determine_batch_strategy(self, data_info: dict) -> dict:
        """Batch işleme stratejisini belirler"""
        total_rows = data_info['total_rows']
        
        # Bellek durumuna göre batch boyutu ayarla
        sys_info = self.system_monitor.get_system_info()
        available_memory_gb = sys_info['memory_available'] / (1024**3)
        
        if available_memory_gb > 8:
            batch_size = 10000
        elif available_memory_gb > 4:
            batch_size = 5000
        else:
            batch_size = 2000
        
        # Batch sayısını hesapla
        n_batches = (total_rows + batch_size - 1) // batch_size
        
        strategy = {
            'batch_size': batch_size,
            'n_batches': n_batches,
            'embedding_batch_size': min(100, batch_size // 10),
            'use_ivf_index': total_rows > 50000,  # Büyük veri için IVF
            'save_intermediate': n_batches > 5  # Ara sonuçları kaydet
        }
        
        logger.info(f"Batch stratejisi:")
        logger.info(f"  - Batch boyutu: {batch_size:,}")
        logger.info(f"  - Toplam batch: {n_batches}")
        logger.info(f"  - Embedding batch: {strategy['embedding_batch_size']}")
        logger.info(f"  - FAISS index: {'IVF' if strategy['use_ivf_index'] else 'Flat'}")
        
        return strategy
    
    def _run_batch_pipeline(self, data_path: str, batch_strategy: dict) -> dict:
        """Batch pipeline çalıştırır"""
        logger.info("Batch pipeline başlıyor...")
        
        # Output klasörünü hazırla
        output_dir = Path(self.config['output']['output_dir'])
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Pipeline'ı başlat
        pipeline = VatandasAnalysisPipeline(config=self.config)
        
        # Tam veriyi yükle
        from data_loader import DataLoader
        data_loader = DataLoader()
        full_df = data_loader.load_parquet(data_path)
        
        logger.info(f"Tam veri yüklendi: {len(full_df)} satır")
        
        # Batch'lere böl
        all_embeddings = []
        all_processed_data = []
        
        batch_size = batch_strategy['batch_size']
        n_batches = batch_strategy['n_batches']
        
        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(full_df))
            
            logger.info(f"Batch {batch_idx + 1}/{n_batches} işleniyor ({start_idx}-{end_idx})")
            
            # Batch verisi
            batch_df = full_df.iloc[start_idx:end_idx].copy()
            
            # Batch pipeline
            batch_results = self._process_batch(pipeline, batch_df, batch_idx)
            
            # Sonuçları biriktir
            all_embeddings.append(batch_results['embeddings'])
            all_processed_data.append(batch_results['processed_data'])
            
            # Sistem durumunu logla
            if batch_idx % 5 == 0:  # Her 5 batch'te
                sys_info = self.system_monitor.get_system_info()
                logger.info(f"Sistem durumu: CPU {sys_info['cpu_percent']:.1f}%, "
                           f"RAM {sys_info['memory_percent']:.1f}%")
        
        # Tüm sonuçları birleştir
        logger.info("Batch sonuçları birleştiriliyor...")
        
        # Embeddings'i birleştir
        combined_embeddings = np.vstack(all_embeddings)
        logger.info(f"Birleştirilmiş embeddings: {combined_embeddings.shape}")
        
        # DataFrame'leri birleştir
        combined_df = pd.concat(all_processed_data, ignore_index=True)
        logger.info(f"Birleştirilmiş veri: {len(combined_df)} satır")
        
        # Clustering (tüm veri üzerinde)
        logger.info("Final clustering başlıyor...")
        final_results = self._perform_final_clustering(combined_df, combined_embeddings, pipeline)
        
        return final_results
    
    def _process_batch(self, pipeline, batch_df: pd.DataFrame, batch_idx: int) -> dict:
        """Tek batch'i işler"""
        # Preprocessing
        processed_df = pipeline.preprocessor.preprocess_dataframe(batch_df)
        
        # Embedding
        texts = processed_df['cleaned_text'].tolist()
        embeddings = pipeline.embedder.generate_batch_embeddings(
            texts, 
            batch_size=self.embedding_batch_size
        )
        
        # Ara sonuçları kaydet (büyük batch'ler için)
        if batch_idx % 10 == 0:
            batch_output_dir = Path(self.config['output']['output_dir']) / 'batches'
            batch_output_dir.mkdir(parents=True, exist_ok=True)
            
            # Embedding'i kaydet
            embedding_path = batch_output_dir / f'embeddings_batch_{batch_idx}.npy'
            np.save(embedding_path, embeddings)
            
            # Processed data'yı kaydet
            data_path = batch_output_dir / f'processed_batch_{batch_idx}.parquet'
            processed_df.to_parquet(data_path, index=False)
        
        return {
            'embeddings': embeddings,
            'processed_data': processed_df
        }
    
    def _perform_final_clustering(self, combined_df: pd.DataFrame, 
                                combined_embeddings: np.ndarray, 
                                pipeline) -> dict:
        """Final clustering işlemini gerçekleştirir"""
        logger.info("Final clustering ve labeling...")
        
        # FAISS index (IVF for large data)
        index_type = 'ivf' if len(combined_embeddings) > 50000 else 'flat'
        pipeline.cluster_analyzer.build_faiss_index(combined_embeddings, index_type=index_type)
        
        # Optimal cluster sayısını belirle
        n_samples = len(combined_embeddings)
        optimal_clusters = min(self.max_clusters, max(20, n_samples // 1000))
        
        logger.info(f"Clustering parametreleri: {optimal_clusters} cluster, {index_type} index")
        
        # Clustering
        labels = pipeline.cluster_analyzer.perform_clustering(
            combined_embeddings, 
            n_clusters=optimal_clusters
        )
        
        # DataFrame'e cluster bilgilerini ekle
        clustered_df = pipeline.cluster_analyzer.create_cluster_dataframe(combined_df)
        
        # Labeling
        logger.info("Kategori etiketleme başlıyor...")
        pipeline.labeler.initialize_llm()
        cluster_labels = pipeline.labeler.label_all_clusters(clustered_df)
        
        # Final DataFrame
        cluster_to_label = {cluster_id: info['label'] for cluster_id, info in cluster_labels.items()}
        clustered_df['category_name'] = clustered_df['cluster_id'].map(cluster_to_label)
        
        # Sonuçları hazırla
        final_results = {
            'processed_data': clustered_df,
            'embeddings': combined_embeddings,
            'cluster_labels': cluster_labels,
            'cluster_stats': pipeline.cluster_analyzer.get_cluster_statistics(),
            'category_summary': pipeline.labeler.get_category_summary()
        }
        
        return final_results
    
    def _consolidate_results(self, batch_results: dict) -> dict:
        """Batch sonuçlarını birleştirir"""
        logger.info("Sonuçlar birleştiriliyor...")
        
        # Final sonuçları hazırla
        final_results = {
            'processed_data': batch_results['processed_data'],
            'embeddings': batch_results['embeddings'],
            'cluster_labels': batch_results['cluster_labels'],
            'cluster_stats': batch_results['cluster_stats'],
            'category_summary': batch_results['category_summary'],
            'production_info': {
                'total_batches_processed': getattr(self, '_total_batches', 0),
                'processing_time': time.time() - getattr(self, '_start_time', time.time()),
                'data_size': len(batch_results['processed_data'])
            }
        }
        
        return final_results
    
    def save_production_results(self, results: dict):
        """Production sonuçlarını kaydeder"""
        logger.info("Production sonuçları kaydediliyor...")
        
        output_dir = Path(self.config['output']['output_dir'])
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Ana sonuçlar
        main_output = output_dir / 'vatandas_talepleri_kategorize_edilmis.parquet'
        results['processed_data'].to_parquet(main_output, index=False)
        logger.info(f"Ana sonuçlar kaydedildi: {main_output}")
        
        # Embeddings
        embeddings_output = output_dir / 'full_embeddings.npy'
        np.save(embeddings_output, results['embeddings'])
        logger.info(f"Embeddings kaydedildi: {embeddings_output}")
        
        # Kategori sözlüğü
        category_output = output_dir / 'nihai_kategori_sozlugu.json'
        pipeline = VatandasAnalysisPipeline(config=self.config)
        pipeline.labeler.category_dict = results['cluster_labels']
        pipeline.labeler.save_category_dictionary(str(category_output), format='json')
        
        # CSV versiyonu
        csv_output = output_dir / 'nihai_kategori_sozlugu.csv'
        pipeline.labeler.save_category_dictionary(str(csv_output), format='csv')
        
        # Özet rapor
        self._create_final_report(results, output_dir)
        
        logger.info("Tüm production sonuçları kaydedildi")
    
    def _create_final_report(self, results: dict, output_dir: Path):
        """Final rapor oluşturur"""
        report_path = output_dir / 'production_rapor.txt'
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("# VATANDAŞ TALEPLERİ ANALİZ RAPORU\n")
            f.write("# Bursa Nilüfer Belediyesi\n")
            f.write(f"# Tarih: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Veri özeti
            f.write("## VERİ ÖZETİ\n")
            f.write(f"- Toplam kayıt: {len(results['processed_data']):,}\n")
            f.write(f"- Toplam kategori: {results['cluster_stats']['n_clusters']}\n")
            f.write(f"- Ortalama kategori boyutu: {results['cluster_stats']['avg_cluster_size']:.1f}\n\n")
            
            # Kategori listesi
            f.write("## KATEGORİ LİSTESİ\n")
            for cluster_id, info in results['cluster_labels'].items():
                f.write(f"{cluster_id}. {info['label']} ({info['size']} öğe)\n")
            
            f.write(f"\n## DOSYA KONUMLARI\n")
            f.write(f"- Ana sonuçlar: vatandas_talepleri_kategorize_edilmis.parquet\n")
            f.write(f"- Kategori sözlüğü: nihai_kategori_sozlugu.json\n")
            f.write(f"- Embeddings: full_embeddings.npy\n")
        
        logger.info(f"Final rapor oluşturuldu: {report_path}")


def main():
    """Ana production fonksiyonu"""
    # Veri yolu
    data_path = "../data/ACIKLAMALAR.parquet"
    
    if not Path(data_path).exists():
        logger.error(f"Veri dosyası bulunamadı: {data_path}")
        return 1
    
    try:
        # Production pipeline
        production = ProductionPipeline()
        results = production.run_full_analysis(data_path)
        
        # Sonuçları kaydet
        production.save_production_results(results)
        
        logger.info("🎉 Production analiz başarıyla tamamlandı!")
        
        # Özet bilgiler
        print("\n=== PRODUCTION SONUÇLARI ===")
        print(f"İşlenen veri: {len(results['processed_data']):,} kayıt")
        print(f"Oluşan kategori: {results['cluster_stats']['n_clusters']}")
        print(f"Çıktı klasörü: {Path('../production_output').absolute()}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Production hatası: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
