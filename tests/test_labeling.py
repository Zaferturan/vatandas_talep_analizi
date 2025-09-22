"""
Labeling modülü için unit testler
"""

import pytest
import pandas as pd
import sys
import os

# src klasörünü path'e ekle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from labeling import CategoryLabeler


class TestCategoryLabeler:
    """CategoryLabeler sınıfı testleri"""
    
    def setup_method(self):
        """Test setup"""
        self.labeler = CategoryLabeler(llm_model='dummy')
    
    def test_initialize_llm(self):
        """LLM başlatma testi"""
        result = self.labeler.initialize_llm()
        assert result is True
        assert self.labeler.llm_model == 'dummy'
    
    def test_extract_representative_texts(self):
        """Temsili metin seçme testi"""
        texts = ["Metin 1", "Metin 2", "Metin 3", "Metin 4", "Metin 5"]
        
        # 3 metin seç
        selected = self.labeler.extract_representative_texts(texts, n_samples=3)
        assert len(selected) == 3
        assert all(text in texts for text in selected)
        
        # Boş liste testi
        assert self.labeler.extract_representative_texts([], n_samples=5) == []
    
    def test_generate_category_label(self):
        """Kategori başlığı üretme testi"""
        self.labeler.initialize_llm()
        
        # Yol sorunları
        texts = ["sokakta çukur var", "yolda delik mevcut", "asfalt bozuk"]
        label = self.labeler.generate_category_label(texts)
        assert isinstance(label, str)
        assert len(label) > 0
        
        # Boş liste
        assert self.labeler.generate_category_label([]) == "Genel Talepler"
    
    def test_label_all_clusters(self):
        """Tüm cluster etiketleme testi"""
        # Test DataFrame
        df = pd.DataFrame({
            'cluster_id': [0, 0, 1, 1, 2],
            'cleaned_text': [
                'sokak çukur', 'yol bozuk', 
                'park kirli', 'temizlik gerekli',
                'aydınlatma yok'
            ],
            'ACIKLAMA': [
                'Sokakta çukur var', 'Yolda delik',
                'Park kirli', 'Temizlik gerekli', 
                'Aydınlatma sorunu'
            ]
        })
        
        self.labeler.initialize_llm()
        labels = self.labeler.label_all_clusters(df)
        
        assert isinstance(labels, dict)
        assert len(labels) == 3  # 3 cluster
        assert all('label' in info for info in labels.values())
        assert all('size' in info for info in labels.values())
    
    def test_get_category_summary(self):
        """Kategori özeti testi"""
        # Önce cluster'ları etiketle
        df = pd.DataFrame({
            'cluster_id': [0, 1],
            'cleaned_text': ['test1', 'test2'],
            'ACIKLAMA': ['Test 1', 'Test 2']
        })
        
        self.labeler.initialize_llm()
        self.labeler.label_all_clusters(df)
        
        summary = self.labeler.get_category_summary()
        
        expected_keys = ['total_categories', 'total_items', 'categories_list']
        for key in expected_keys:
            assert key in summary
