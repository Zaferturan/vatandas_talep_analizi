"""
Clustering modülü - FAISS + KMeans/HDBSCAN
Bursa Nilüfer Belediyesi
"""

import numpy as np
import faiss
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from typing import Optional, Dict, List, Tuple
import pandas as pd
import logging
import pickle
from pathlib import Path

logger = logging.getLogger(__name__)

try:
    from sklearn.cluster import HDBSCAN
    HDBSCAN_AVAILABLE = True
except ImportError:
    HDBSCAN_AVAILABLE = False
    logger.warning("HDBSCAN bulunamadı. Sadece KMeans kullanılabilir.")


class ClusterAnalyzer:
    """Clustering analiz sınıfı"""
    
    def __init__(self, method: str = "kmeans", use_gpu: bool = None):
        self.method = method.lower()
        self.index = None
        self.cluster_model = None
        self.labels = None
        self.embeddings = None
        self.n_clusters = None
        
        # GPU kullanımını otomatik belirle
        if use_gpu is None:
            # GPU varsa ve FAISS GPU desteği varsa kullan
            try:
                import faiss
                self.use_gpu = hasattr(faiss, 'StandardGpuResources')
            except:
                self.use_gpu = False
        else:
            self.use_gpu = use_gpu
        
        logger.info(f"Clustering modu: {'GPU' if self.use_gpu else 'CPU'}")
        
        # Clustering parametreleri - Ultra spesifik kategoriler için optimize edildi
        self.kmeans_params = {
            'random_state': 42,
            'n_init': 30,  # Çok daha fazla başlangıç noktası
            'max_iter': 800  # Çok daha fazla iterasyon
        }
        
        self.hdbscan_params = {
            'min_cluster_size': 3,  # Vatandaş dili için optimize edildi
            'min_samples': 2,  # Vatandaş dili için optimize edildi
            'cluster_selection_epsilon': 0.02  # Vatandaş dili için optimize edildi
        }
    
    def build_faiss_index(self, embeddings: np.ndarray, index_type: str = "flat"):
        """FAISS index oluşturur"""
        if embeddings.size == 0:
            raise ValueError("Boş embedding array'i")
        
        # Embeddings'i kontrol et ve dönüştür
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)
        
        # 2D array'e dönüştür
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        
        dimension = embeddings.shape[1]
        n_vectors = embeddings.shape[0]
        
        logger.info(f"FAISS index oluşturuluyor: {n_vectors} vektör, {dimension} boyut")
        
        # Index tipini seç
        if index_type == "flat":
            # Brute force, tam doğruluk
            cpu_index = faiss.IndexFlatIP(dimension)  # Inner Product (cosine similarity için)
        elif index_type == "ivf":
            # Inverted File, hızlı ama yaklaşık
            nlist = min(100, max(1, n_vectors // 10))  # Cluster sayısı
            quantizer = faiss.IndexFlatIP(dimension)
            cpu_index = faiss.IndexIVFFlat(quantizer, dimension, nlist)
            
            # Train et
            cpu_index.train(embeddings)
        else:
            raise ValueError(f"Desteklenmeyen index tipi: {index_type}")
        
        # GPU'ya taşı (mümkünse)
        if self.use_gpu:
            try:
                if hasattr(faiss, 'StandardGpuResources'):
                    res = faiss.StandardGpuResources()
                    self.index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
                    logger.info("FAISS index GPU'ya taşındı")
                else:
                    self.index = cpu_index
                    logger.warning("FAISS GPU desteği bulunamadı, CPU kullanılıyor")
            except Exception as e:
                self.index = cpu_index
                logger.warning(f"GPU'ya taşıma başarısız: {e}, CPU kullanılıyor")
        else:
            self.index = cpu_index
        
        # Vektörleri ekle
        self.index.add(embeddings)
        self.embeddings = embeddings
        
        logger.info(f"FAISS index hazır: {self.index.ntotal} vektör")
        return self.index
    
    def perform_clustering(self, embeddings: np.ndarray, n_clusters: Optional[int] = None) -> np.ndarray:
        """Clustering işlemini gerçekleştirir"""
        if embeddings.size == 0:
            raise ValueError("Boş embedding array'i")
        
        # 2D array'e dönüştür
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        
        n_samples = embeddings.shape[0]
        
        # Otomatik cluster sayısı belirleme
        if n_clusters is None:
            n_clusters = self._estimate_optimal_clusters(embeddings)
        
        # Minimum cluster sayısını kontrol et
        n_clusters = max(2, min(n_clusters, n_samples // 2))
        
        logger.info(f"Clustering başlıyor: {self.method}, {n_clusters} cluster, {n_samples} örnek")
        
        if self.method == "kmeans":
            if self.use_gpu and n_samples > 100000:
                # GPU KMeans (FAISS) - sadece çok büyük veri setleri için
                logger.info("GPU KMeans kullanılıyor (FAISS) - büyük veri seti")
                self.labels = self._faiss_kmeans(embeddings, n_clusters)
            else:
                # CPU KMeans (sklearn) - küçük/orta veri setleri için
                logger.info("CPU KMeans kullanılıyor (sklearn) - optimal performans")
                self.cluster_model = KMeans(n_clusters=n_clusters, **self.kmeans_params)
                self.labels = self.cluster_model.fit_predict(embeddings)
            
        elif self.method == "hdbscan" and HDBSCAN_AVAILABLE:
            self.cluster_model = HDBSCAN(**self.hdbscan_params)
            self.labels = self.cluster_model.fit_predict(embeddings)
            
            # Noise points (-1) sayısını kontrol et
            n_noise = np.sum(self.labels == -1)
            logger.info(f"HDBSCAN noise points: {n_noise}/{n_samples}")
            
        else:
            logger.warning(f"Desteklenmeyen method: {self.method}, KMeans kullanılıyor")
            self.method = "kmeans"
            self.cluster_model = KMeans(n_clusters=n_clusters, **self.kmeans_params)
            self.labels = self.cluster_model.fit_predict(embeddings)
        
        self.embeddings = embeddings
        self.n_clusters = len(np.unique(self.labels[self.labels >= 0]))  # -1'leri say
        
        logger.info(f"Clustering tamamlandı: {self.n_clusters} cluster oluştu")
        return self.labels
    
    def _faiss_kmeans(self, embeddings: np.ndarray, n_clusters: int) -> np.ndarray:
        """FAISS GPU KMeans implementasyonu"""
        try:
            # FAISS KMeans trainer
            d = embeddings.shape[1]
            kmeans = faiss.Kmeans(d, n_clusters, niter=self.kmeans_params.get('max_iter', 300), verbose=False)
            
            # GPU'ya taşı
            res = faiss.StandardGpuResources()
            kmeans_gpu = faiss.Kmeans(d, n_clusters, niter=self.kmeans_params.get('max_iter', 300), verbose=False)
            kmeans_gpu.train(embeddings)
            
            # Cluster assignment
            _, labels = kmeans_gpu.assign(embeddings)
            
            # Centroid'leri sakla
            self.cluster_model = kmeans_gpu
            
            return labels
            
        except Exception as e:
            logger.warning(f"FAISS KMeans hatası: {e}. CPU KMeans'e geçiliyor.")
            # Fallback to CPU
            kmeans = KMeans(n_clusters=n_clusters, **self.kmeans_params)
            self.labels = kmeans.fit_predict(embeddings)
            self.cluster_model = kmeans
            return self.labels
    
    def _estimate_optimal_clusters(self, embeddings: np.ndarray) -> int:
        """Optimal cluster sayısını tahmin eder - İyileştirilmiş küme sayısı"""
        n_samples = embeddings.shape[0]
        
        # İyileştirilmiş küme sayısı hesaplama
        if n_samples < 50:
            return max(8, n_samples // 4)  # Küçük veri setleri için
        elif n_samples < 500:
            return max(20, n_samples // 6)  # Orta veri setleri için
        elif n_samples < 1000:
            return max(80, n_samples // 12)  # 1000 kayıt için ~80 küme
        elif n_samples < 5000:
            return max(250, min(350, n_samples // 15))  # 5000 kayıt için 300-350 küme
        else:
            return max(300, min(500, n_samples // 20))  # Büyük veri setleri için
    
    def find_similar_texts(self, query_embedding: np.ndarray, k: int = 10) -> List[Dict]:
        """Benzer metinleri bulur"""
        if self.index is None:
            raise ValueError("FAISS index oluşturulmamış")
        
        # Query embedding'i kontrol et
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        if query_embedding.dtype != np.float32:
            query_embedding = query_embedding.astype(np.float32)
        
        # Arama yap
        k = min(k, self.index.ntotal)
        distances, indices = self.index.search(query_embedding, k)
        
        results = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            results.append({
                'index': int(idx),
                'distance': float(distance),
                'similarity': float(distance),  # Inner Product için
                'rank': i + 1
            })
        
        return results
    
    def get_cluster_statistics(self) -> Dict:
        """Cluster istatistiklerini döner"""
        if self.labels is None:
            raise ValueError("Clustering henüz yapılmamış")
        
        unique_labels, counts = np.unique(self.labels, return_counts=True)
        
        # Silhouette score hesapla (çok büyük dataset'ler için sample al)
        silhouette = None
        if self.embeddings is not None and len(self.embeddings) < 10000:
            try:
                if len(unique_labels) > 1:
                    silhouette = silhouette_score(self.embeddings, self.labels)
            except Exception as e:
                logger.warning(f"Silhouette score hesaplanamadı: {e}")
        
        # Cluster boyut istatistikleri
        valid_counts = counts[unique_labels >= 0]  # Noise points hariç
        
        stats = {
            'n_clusters': len(unique_labels[unique_labels >= 0]),
            'n_samples': len(self.labels),
            'n_noise': np.sum(self.labels == -1) if -1 in unique_labels else 0,
            'cluster_sizes': {int(label): int(count) for label, count in zip(unique_labels, counts)},
            'avg_cluster_size': float(np.mean(valid_counts)) if len(valid_counts) > 0 else 0,
            'min_cluster_size': int(np.min(valid_counts)) if len(valid_counts) > 0 else 0,
            'max_cluster_size': int(np.max(valid_counts)) if len(valid_counts) > 0 else 0,
            'silhouette_score': float(silhouette) if silhouette is not None else None,
            'method': self.method
        }
        
        return stats
    
    def get_cluster_samples(self, cluster_id: int, n_samples: int = 10) -> List[int]:
        """Belirtilen cluster'dan örnek indeksler döner"""
        if self.labels is None:
            raise ValueError("Clustering henüz yapılmamış")
        
        cluster_indices = np.where(self.labels == cluster_id)[0]
        
        if len(cluster_indices) == 0:
            return []
        
        # Rastgele örnek seç
        n_samples = min(n_samples, len(cluster_indices))
        selected_indices = np.random.choice(cluster_indices, n_samples, replace=False)
        
        return selected_indices.tolist()
    
    def save_clusters(self, file_path: str):
        """Cluster sonuçlarını kaydeder"""
        if self.labels is None:
            raise ValueError("Clustering henüz yapılmamış")
        
        try:
            # Klasör oluştur
            Path(file_path).parent.mkdir(parents=True, exist_ok=True)
            
            # Cluster bilgilerini kaydet
            cluster_data = {
                'labels': self.labels,
                'method': self.method,
                'n_clusters': self.n_clusters,
                'statistics': self.get_cluster_statistics()
            }
            
            with open(file_path, 'wb') as f:
                pickle.dump(cluster_data, f)
            
            logger.info(f"Cluster sonuçları kaydedildi: {file_path}")
            
        except Exception as e:
            logger.error(f"Cluster kaydetme hatası: {e}")
            raise
    
    def load_clusters(self, file_path: str):
        """Cluster sonuçlarını yükler"""
        try:
            with open(file_path, 'rb') as f:
                cluster_data = pickle.load(f)
            
            self.labels = cluster_data['labels']
            self.method = cluster_data['method']
            self.n_clusters = cluster_data['n_clusters']
            
            logger.info(f"Cluster sonuçları yüklendi: {file_path}")
            
        except Exception as e:
            logger.error(f"Cluster yükleme hatası: {e}")
            raise
    
    def create_cluster_dataframe(self, original_df: pd.DataFrame) -> pd.DataFrame:
        """Orijinal DataFrame'e cluster bilgilerini ekler"""
        if self.labels is None:
            raise ValueError("Clustering henüz yapılmamış")
        
        if len(self.labels) != len(original_df):
            raise ValueError("Label sayısı DataFrame satır sayısıyla uyuşmuyor")
        
        # Kopya oluştur
        clustered_df = original_df.copy()
        clustered_df['cluster_id'] = self.labels
        
        # Cluster istatistiklerini ekle
        cluster_sizes = pd.Series(self.labels).value_counts().to_dict()
        clustered_df['cluster_size'] = clustered_df['cluster_id'].map(cluster_sizes)
        
        return clustered_df
