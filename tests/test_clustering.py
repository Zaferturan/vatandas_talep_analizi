"""
Clustering modülü için unit testler
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

# src klasörünü path'e ekle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from clustering import ClusterAnalyzer


class TestClusterAnalyzer:
    """ClusterAnalyzer sınıfı testleri"""
    
    def setup_method(self):
        """Test setup"""
        self.cluster_analyzer = ClusterAnalyzer(method='kmeans')
    
    def test_build_faiss_index(self):
        """FAISS index testi"""
        # Test embeddings oluştur
        embeddings = np.random.rand(10, 5).astype(np.float32)
        
        # FAISS index oluştur
        index = self.cluster_analyzer.build_faiss_index(embeddings)
        
        assert index is not None
        assert index.ntotal == 10
        assert self.cluster_analyzer.embeddings is not None
    
    def test_perform_clustering(self):
        """Clustering testi"""
        # Test embeddings
        embeddings = np.random.rand(20, 5).astype(np.float32)
        
        # Clustering yap
        labels = self.cluster_analyzer.perform_clustering(embeddings, n_clusters=3)
        
        assert len(labels) == 20
        assert len(np.unique(labels)) <= 3  # En fazla 3 cluster
        assert self.cluster_analyzer.labels is not None
    
    def test_get_cluster_statistics(self):
        """Cluster istatistikleri testi"""
        embeddings = np.random.rand(15, 5).astype(np.float32)
        self.cluster_analyzer.perform_clustering(embeddings, n_clusters=3)
        
        stats = self.cluster_analyzer.get_cluster_statistics()
        
        expected_keys = ['n_clusters', 'n_samples', 'cluster_sizes', 'avg_cluster_size']
        for key in expected_keys:
            assert key in stats
        
        assert stats['n_samples'] == 15
        assert stats['n_clusters'] <= 3
    
    def test_find_similar_texts(self):
        """Benzer metin bulma testi"""
        embeddings = np.random.rand(10, 5).astype(np.float32)
        self.cluster_analyzer.build_faiss_index(embeddings)
        
        query_embedding = embeddings[0]  # İlk embedding'i query olarak kullan
        results = self.cluster_analyzer.find_similar_texts(query_embedding, k=3)
        
        assert len(results) == 3
        assert all('index' in r for r in results)
        assert all('similarity' in r for r in results)
        # İlk sonuç en yüksek similarity'ye sahip olmalı
        assert results[0]['similarity'] >= results[1]['similarity']
    
    def test_create_cluster_dataframe(self):
        """Cluster DataFrame oluşturma testi"""
        # Test DataFrame
        df = pd.DataFrame({
            'ID': [1, 2, 3, 4],
            'text': ['a', 'b', 'c', 'd']
        })
        
        # Mock clustering
        embeddings = np.random.rand(4, 5).astype(np.float32)
        self.cluster_analyzer.perform_clustering(embeddings, n_clusters=2)
        
        # DataFrame oluştur
        clustered_df = self.cluster_analyzer.create_cluster_dataframe(df)
        
        assert 'cluster_id' in clustered_df.columns
        assert 'cluster_size' in clustered_df.columns
        assert len(clustered_df) == 4
