#!/usr/bin/env python3
"""
Ana akış kontrolü - Vatandaş Talepleri Analiz Yazılımı
Bursa Nilüfer Belediyesi
"""

import logging
import sys
from pathlib import Path
import pandas as pd
import numpy as np

from data_loader import DataLoader
from preprocessing import TextPreprocessor
from embedding import EmbeddingGenerator
from clustering import ClusterAnalyzer
from labeling import CategoryLabeler
from postprocessing import CategoryPostProcessor
from utils import Logger, Timer, SystemMonitor

# Logging konfigürasyonu
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('vatandas_analiz.log'),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)


class VatandasAnalysisPipeline:
    """Ana pipeline sınıfı"""
    
    def __init__(self, config: dict = None):
        self.config = config or self._get_default_config()
        
        # Modülleri başlat
        self.data_loader = DataLoader()
        self.preprocessor = TextPreprocessor()
        self.embedder = EmbeddingGenerator(
            model_type=self.config['embedding']['model_type'],
            model_name=self.config['embedding']['model_name']
        )
        self.cluster_analyzer = ClusterAnalyzer(
            method=self.config['clustering']['method']
        )
        self.labeler = CategoryLabeler(
            llm_model=self.config['labeling']['llm_model'],
            model_name=self.config['labeling']['model_name']
        )
        
        # Post-processing pipeline
        self.postprocessor = CategoryPostProcessor()
        
        # Sistem monitörü
        self.system_monitor = SystemMonitor()
        self.timer = Timer()
        
        # Sonuçlar
        self.results = {}
    
    def _get_default_config(self) -> dict:
        """Varsayılan konfigürasyon"""
        return {
            'data': {
                'data_file': 'data/ACIKLAMALAR.parquet',  # Tam veri dosyası
                'text_column': 'ACIKLAMA',
                'enable_multi_label': False  # Multi-label desteği
            },
            'embedding': {
                'model_type': 'ollama',  # dummy/ollama/openai/sentence-transformers
                'model_name': 'nomic-embed-text:latest',
                'batch_size': 32
            },
            'clustering': {
                'method': 'kmeans',  # kmeans/hdbscan
                'n_clusters': None,  # Otomatik belirleme
                'index_type': 'flat'  # flat/ivf
            },
            'labeling': {
                'llm_model': 'ollama',  # dummy/ollama/openai
                'model_name': 'nous-hermes2-mixtral:latest'  # Eksik dosyayı oluştur
            },
            'output': {
                'save_embeddings': True,
                'save_clusters': True,
                'output_dir': 'output/test_800k_full_analysis_20250929_084936'
            }
        }
    
    def run_pipeline(self, data_path: str, enable_multi_label: bool = None) -> dict:
        """Ana pipeline işlemini çalıştırır"""
        logger.info("=== Vatandaş Talepleri Analiz Pipeline Başlatılıyor ===")
        
        # Multi-label ayarını güncelle
        if enable_multi_label is not None:
            self.config['data']['enable_multi_label'] = enable_multi_label
        
        multi_label_mode = self.config['data']['enable_multi_label']
        logger.info(f"Multi-label modu: {'Aktif' if multi_label_mode else 'Pasif'}")
        
        self.timer.start()
        
        try:
            # 1. Veri yükleme
            logger.info("1. VERİ YÜKLEME")
            df = self._load_data(data_path)
            
            # 2. Ön işleme
            logger.info("2. ÖN İŞLEME")
            processed_df = self._preprocess_data(df)
            
            # 3. Embedding üretme
            logger.info("3. EMBEDDING ÜRETME")
            embeddings = self._generate_embeddings(processed_df)
            
            # 4. Multi-label işleme (eğer aktifse)
            if self.config['data']['enable_multi_label']:
                logger.info("4. MULTI-LABEL İŞLEME")
                final_df = self._perform_multi_label_processing(processed_df, embeddings)
            else:
                # 4. Clustering (standart mod)
                logger.info("4. CLUSTERING")
                clustered_df = self._perform_clustering(processed_df, embeddings)
                
                # 5. Kategori etiketleme
                logger.info("5. KATEGORİ ETİKETLEME")
                final_df = self._perform_labeling(clustered_df)
            
            # 6. Sonuçları kaydet
            logger.info("6. SONUÇLARI KAYDET")
            self._save_results(final_df, embeddings)
            
            # 7. Özet rapor
            total_time = self.timer.stop()
            self._generate_summary_report(final_df, total_time)
            
            # Final DataFrame'i results'a ekle
            self.results['final_df'] = final_df
            self.results['total_time'] = total_time
            
            logger.info("=== Pipeline Başarıyla Tamamlandı ===")
            return self.results
            
        except Exception as e:
            logger.error(f"Pipeline hatası: {e}")
            raise
    
    def _load_data(self, data_path: str) -> pd.DataFrame:
        """Veri yükleme adımı"""
        logger.info(f"Veri yükleniyor: {data_path}")
        
        # Sistem durumunu logla
        sys_info = self.system_monitor.get_system_info()
        logger.info(f"Sistem durumu: CPU: {sys_info['cpu_percent']:.1f}%, "
                   f"RAM: {sys_info['memory_percent']:.1f}%")
        
        # Tam veriyi yükle (sample_size yok)
        df = self.data_loader.load_parquet(
            data_path,
            sample_size=None  # Tam veriyi yükle
        )
        
        # Veri bilgilerini kaydet
        data_info = self.data_loader.get_data_info()
        self.results['data_info'] = data_info
        
        logger.info(f"Veri yüklendi: {len(df)} satır")
        return df
    
    def _preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ön işleme adımı"""
        logger.info("Metin ön işleme başlıyor...")
        
        # Ön işleme yap
        processed_df = self.preprocessor.preprocess_dataframe(
            df, 
            text_column=self.config['data']['text_column'],
            enable_multi_label=self.config['data']['enable_multi_label']
        )
        
        # İstatistikleri kaydet
        preprocessing_stats = self.preprocessor.get_preprocessing_stats(processed_df)
        self.results['preprocessing_stats'] = preprocessing_stats
        
        logger.info(f"Ön işleme tamamlandı. Ortalama kelime sayısı: {preprocessing_stats['avg_word_count']:.1f}")
        return processed_df
    
    def _generate_embeddings(self, processed_df: pd.DataFrame) -> np.ndarray:
        """Embedding üretme adımı"""
        logger.info("Embedding modeli başlatılıyor...")
        
        # Modeli başlat
        self.embedder.initialize_model()
        embedding_info = self.embedder.get_embedding_info()
        self.results['embedding_info'] = embedding_info
        
        logger.info(f"Embedding modeli hazır: {embedding_info['model_type']} "
                   f"({embedding_info['embedding_dim']} boyut)")
        
        # Temizlenmiş metinlerden embedding üret
        texts = processed_df['cleaned_text'].tolist()
        embeddings = self.embedder.generate_batch_embeddings(
            texts, 
            batch_size=self.config['embedding']['batch_size']
        )
        
        logger.info(f"Embeddings oluşturuldu: {embeddings.shape}")
        
        # Kaydet
        if self.config['output']['save_embeddings']:
            output_dir = Path(self.config['output']['output_dir'])
            output_dir.mkdir(parents=True, exist_ok=True)
            
            embedding_path = output_dir / 'embeddings.npy'
            self.embedder.save_embeddings(embeddings, str(embedding_path))
        
        return embeddings
    
    def _perform_clustering(self, processed_df: pd.DataFrame, embeddings: np.ndarray) -> pd.DataFrame:
        """Clustering adımı"""
        logger.info("Clustering başlıyor...")
        
        # FAISS index oluştur
        self.cluster_analyzer.build_faiss_index(
            embeddings, 
            index_type=self.config['clustering']['index_type']
        )
        
        # Clustering yap
        labels = self.cluster_analyzer.perform_clustering(
            embeddings,
            n_clusters=self.config['clustering']['n_clusters']
        )
        
        # DataFrame'e cluster bilgilerini ekle
        clustered_df = self.cluster_analyzer.create_cluster_dataframe(processed_df)
        
        # İstatistikleri kaydet
        cluster_stats = self.cluster_analyzer.get_cluster_statistics()
        self.results['cluster_stats'] = cluster_stats
        
        silhouette_str = f"{cluster_stats['silhouette_score']:.3f}" if cluster_stats['silhouette_score'] is not None else "N/A"
        logger.info(f"Clustering tamamlandı: {cluster_stats['n_clusters']} cluster, "
                   f"Silhouette score: {silhouette_str}")
        
        # Kaydet
        if self.config['output']['save_clusters']:
            output_dir = Path(self.config['output']['output_dir'])
            cluster_path = output_dir / 'clusters.pkl'
            self.cluster_analyzer.save_clusters(str(cluster_path))
        
        return clustered_df
    
    def _perform_labeling(self, clustered_df: pd.DataFrame) -> pd.DataFrame:
        """Kategori etiketleme adımı"""
        logger.info("Kategori etiketleme başlıyor...")
        
        # LLM'i başlat
        self.labeler.initialize_llm()
        
        # Cluster'ları etiketle
        cluster_labels = self.labeler.label_all_clusters(clustered_df)
        
        # Kategori bilgilerini sonuçlara ekle
        self.results['category_labels'] = cluster_labels
        self.results['category_summary'] = self.labeler.get_category_summary()
        
        # DataFrame'e kategori adlarını ekle
        labeled_df = clustered_df.copy()
        cluster_to_label = {cluster_id: info['label'] for cluster_id, info in cluster_labels.items()}
        labeled_df['category_name'] = labeled_df['cluster_id'].map(cluster_to_label)
        
        logger.info(f"Kategori etiketleme tamamlandı: {len(cluster_labels)} kategori")
        
        # Kategori sözlüğünü kaydet
        if self.config['output']['save_clusters']:
            output_dir = Path(self.config['output']['output_dir'])
            
            # JSON formatında kaydet
            json_path = output_dir / 'category_dictionary.json'
            self.labeler.save_category_dictionary(str(json_path), format='json')
            
            # CSV formatında da kaydet (model adıyla)
            model_name = self.config['labeling']['model_name'].replace(':', '_').replace('/', '_')
            csv_path = output_dir / f'categories_{model_name}.csv'
            self.labeler.save_category_dictionary(str(csv_path), format='csv')
        
        return labeled_df
    
    def _perform_multi_label_processing(self, processed_df: pd.DataFrame, embeddings: np.ndarray) -> pd.DataFrame:
        """Multi-label işleme adımı"""
        logger.info("Multi-label dataset oluşturuluyor...")
        
        # Multi-label dataset oluştur
        multi_label_df = self.preprocessor.create_multi_label_dataset(processed_df)
        
        logger.info(f"Multi-label dataset: {len(processed_df)} → {len(multi_label_df)} öbek")
        
        # Her öbek için embedding üret
        chunk_texts = multi_label_df['chunk_text'].tolist()
        chunk_embeddings = self.embedder.generate_batch_embeddings(chunk_texts)
        
        logger.info(f"Öbek embeddings oluşturuldu: {chunk_embeddings.shape}")
        
        # Öbekleri cluster'la
        self.cluster_analyzer.build_faiss_index(chunk_embeddings)
        chunk_labels = self.cluster_analyzer.perform_clustering(chunk_embeddings)
        
        # Cluster bilgilerini ekle
        multi_label_df['cluster_id'] = chunk_labels
        multi_label_df['cluster_size'] = pd.Series(chunk_labels).map(
            pd.Series(chunk_labels).value_counts()
        )
        
        # Öbek cluster'larını etiketle
        chunk_cluster_labels = self.labeler.label_all_clusters(multi_label_df)
        
        # Kategori adlarını ekle
        cluster_to_label = {cluster_id: info['label'] for cluster_id, info in chunk_cluster_labels.items()}
        multi_label_df['category_name'] = multi_label_df['cluster_id'].map(cluster_to_label)
        
        # Güven skorları ekle (basit versiyon)
        multi_label_df['confidence_score'] = 1.0  # Gelecekte geliştirilebilir
        
        # Sonuçları birleştir
        final_df = self.preprocessor.merge_multi_label_results(multi_label_df)
        
        # Multi-label istatistikleri
        multi_label_stats = {
            'original_records': len(processed_df),
            'total_chunks': len(multi_label_df),
            'avg_chunks_per_record': len(multi_label_df) / len(processed_df),
            'multi_category_records': len(final_df[final_df['category_count'] > 1]),
            'avg_categories_per_record': final_df['category_count'].mean()
        }
        
        self.results['multi_label_stats'] = multi_label_stats
        self.results['chunk_cluster_labels'] = chunk_cluster_labels
        
        logger.info(f"Multi-label işleme tamamlandı: {multi_label_stats['multi_category_records']} "
                   f"kayıt birden fazla kategoriye sahip")
        
        return final_df
    
    def _save_results(self, final_df: pd.DataFrame, embeddings: np.ndarray):
        """Sonuçları kaydetme adımı"""
        output_dir = Path(self.config['output']['output_dir'])
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Final DataFrame'i kaydet
        output_path = output_dir / 'final_results.parquet'
        final_df.to_parquet(output_path, index=False)
        logger.info(f"Final sonuçlar kaydedildi: {output_path}")
        
        # Kategori örnekleri (multi-label veya standart)
        if self.config['data']['enable_multi_label']:
            # Multi-label sonuçları
            category_samples = {}
            for idx, row in final_df.head(10).iterrows():
                category_samples[int(row['ID'])] = {
                    'categories': row['categories'],
                    'category_count': row['category_count'],
                    'original_text': row['original_text']
                }
        else:
            # Standart cluster örnekleri
            category_samples = {}
            if 'cluster_id' in final_df.columns:
                for cluster_id in final_df['cluster_id'].unique():
                    if cluster_id >= 0:  # Noise points hariç
                        cluster_data = final_df[final_df['cluster_id'] == cluster_id]
                        category_name = cluster_data['category_name'].iloc[0] if 'category_name' in cluster_data.columns else f"Cluster {cluster_id}"
                        samples = cluster_data.head(5).to_dict('records')
                        category_samples[int(cluster_id)] = {
                            'category_name': category_name,
                            'samples': samples
                        }
        
        self.results['category_samples'] = category_samples
    
    def _generate_summary_report(self, final_df: pd.DataFrame, total_time: float):
        """Özet rapor oluşturma"""
        logger.info("=== ÖZET RAPOR ===")
        logger.info(f"Toplam süre: {total_time:.2f} saniye")
        logger.info(f"İşlenen veri: {len(final_df)} satır")
        
        # Multi-label veya standart mod raporu
        if self.config['data']['enable_multi_label']:
            # Multi-label raporu
            if 'multi_label_stats' in self.results:
                ml_stats = self.results['multi_label_stats']
                logger.info(f"Multi-label modu aktif:")
                logger.info(f"  Toplam öbek: {ml_stats['total_chunks']}")
                logger.info(f"  Çoklu kategorili kayıt: {ml_stats['multi_category_records']}")
                logger.info(f"  Ortalama kategori/kayıt: {ml_stats['avg_categories_per_record']:.1f}")
            
            # Kategori dağılımı
            if 'all_categories' in final_df.columns:
                all_categories = []
                for categories_str in final_df['all_categories']:
                    if pd.notna(categories_str):
                        all_categories.extend(categories_str.split(', '))
                
                from collections import Counter
                category_counts = Counter(all_categories)
                logger.info("En sık kategoriler:")
                for category, count in category_counts.most_common(5):
                    logger.info(f"  {category}: {count} atama")
        else:
            # Standart mod raporu
            if 'cluster_stats' in self.results:
                cluster_stats = self.results['cluster_stats']
                logger.info(f"Oluşan kategori sayısı: {cluster_stats['n_clusters']}")
                logger.info(f"Ortalama kategori boyutu: {cluster_stats['avg_cluster_size']:.1f}")
            
            # Kategori dağılımı
            if 'category_name' in final_df.columns:
                category_sizes = final_df['category_name'].value_counts()
                logger.info("Kategori dağılımı:")
                for category_name, size in category_sizes.head(5).items():
                    logger.info(f"  {category_name}: {size} öğe")
        
        # Sistem kaynakları
        final_sys_info = self.system_monitor.get_system_info()
        logger.info(f"Final sistem durumu: CPU: {final_sys_info['cpu_percent']:.1f}%, "
                   f"RAM: {final_sys_info['memory_percent']:.1f}%")


def main():
    """Ana fonksiyon"""
    # Varsayılan veri yolu
    default_data_path = "data/ACIKLAMALAR.parquet"
    
    # Pipeline'ı çalıştır
    pipeline = VatandasAnalysisPipeline()
    
    try:
        results = pipeline.run_pipeline(default_data_path)
        logger.info("Pipeline başarıyla tamamlandı!")
        
        # Temel sonuçları göster
        print("\n=== SONUÇLAR ===")
        print(f"İşlenen veri: {results['data_info']['total_rows']} satır")
        print(f"Cluster sayısı: {results['cluster_stats']['n_clusters']}")
        print(f"Silhouette score: {results['cluster_stats']['silhouette_score']:.3f}")
        
    except Exception as e:
        logger.error(f"Pipeline hatası: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
