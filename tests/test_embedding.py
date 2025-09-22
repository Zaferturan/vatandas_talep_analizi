"""
Embedding modülü için unit testler
"""

import pytest
import numpy as np
import tempfile
import os
import sys

# src klasörünü path'e ekle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from embedding import EmbeddingGenerator


class TestEmbeddingGenerator:
    """EmbeddingGenerator sınıfı testleri"""
    
    def setup_method(self):
        """Test setup"""
        self.embedding_gen = EmbeddingGenerator(model_type='dummy')
    
    def test_initialize_model_dummy(self):
        """Dummy model başlatma testi"""
        result = self.embedding_gen.initialize_model()
        assert result is True
        assert self.embedding_gen.model_type == 'dummy'
        assert self.embedding_gen.embedding_dim == self.embedding_gen.dummy_embedding_dim
    
    def test_initialize_model_ollama_fallback(self):
        """Ollama model başlatma (dummy'ye düşme) testi"""
        embedder = EmbeddingGenerator(model_type='ollama')
        result = embedder.initialize_model()
        
        # Ollama yoksa veya model bulunamazsa dummy'ye düşmeli
        assert result is True  # Her durumda True döner (dummy fallback ile)
        assert embedder.model_type in ['ollama', 'dummy']
    
    def test_generate_embedding_single(self):
        """Tek embedding üretme testi"""
        self.embedding_gen.initialize_model()
        
        text = "Test metni"
        embedding = self.embedding_gen.generate_embedding(text)
        
        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (self.embedding_gen.embedding_dim,)
        assert embedding.dtype == np.float32
    
    def test_generate_embedding_empty_text(self):
        """Boş metin embedding testi"""
        self.embedding_gen.initialize_model()
        
        embedding = self.embedding_gen.generate_embedding("")
        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (self.embedding_gen.embedding_dim,)
        
        embedding_none = self.embedding_gen.generate_embedding(None)
        assert isinstance(embedding_none, np.ndarray)
        assert embedding_none.shape == (self.embedding_gen.embedding_dim,)
    
    def test_generate_embedding_deterministic(self):
        """Deterministik embedding testi"""
        self.embedding_gen.initialize_model()
        
        text = "Test metni"
        embedding1 = self.embedding_gen.generate_embedding(text)
        embedding2 = self.embedding_gen.generate_embedding(text)
        
        # Aynı metin için aynı embedding üretilmeli
        np.testing.assert_array_equal(embedding1, embedding2)
    
    def test_generate_batch_embeddings(self):
        """Batch embedding üretme testi"""
        self.embedding_gen.initialize_model()
        
        texts = ["Metin 1", "Metin 2", "Metin 3"]
        embeddings = self.embedding_gen.generate_batch_embeddings(texts)
        
        assert isinstance(embeddings, np.ndarray)
        assert embeddings.shape == (3, self.embedding_gen.embedding_dim)
        assert embeddings.dtype == np.float32
    
    def test_generate_batch_embeddings_empty(self):
        """Boş liste batch embedding testi"""
        self.embedding_gen.initialize_model()
        
        embeddings = self.embedding_gen.generate_batch_embeddings([])
        assert isinstance(embeddings, np.ndarray)
        assert embeddings.size == 0
    
    def test_generate_batch_embeddings_large_batch(self):
        """Büyük batch embedding testi"""
        self.embedding_gen.initialize_model()
        
        # 100 metin
        texts = [f"Test metin {i}" for i in range(100)]
        embeddings = self.embedding_gen.generate_batch_embeddings(texts, batch_size=10)
        
        assert embeddings.shape == (100, self.embedding_gen.embedding_dim)
    
    def test_save_and_load_embeddings(self):
        """Embedding kaydetme ve yükleme testi"""
        self.embedding_gen.initialize_model()
        
        # Test embeddings oluştur
        texts = ["Test 1", "Test 2"]
        embeddings = self.embedding_gen.generate_batch_embeddings(texts)
        
        with tempfile.NamedTemporaryFile(suffix='.npy', delete=False) as tmp:
            try:
                # Kaydet
                self.embedding_gen.save_embeddings(embeddings, tmp.name)
                
                # Yükle
                loaded_embeddings = self.embedding_gen.load_embeddings(tmp.name)
                
                # Kontrol et
                np.testing.assert_array_equal(embeddings, loaded_embeddings)
                assert loaded_embeddings.shape == embeddings.shape
                
            finally:
                os.unlink(tmp.name)
    
    def test_get_embedding_info(self):
        """Embedding bilgileri testi"""
        self.embedding_gen.initialize_model()
        
        info = self.embedding_gen.get_embedding_info()
        
        expected_keys = ['model_type', 'model_name', 'embedding_dim', 'status']
        for key in expected_keys:
            assert key in info
        
        assert info['model_type'] == 'dummy'
        assert info['embedding_dim'] == self.embedding_gen.dummy_embedding_dim
        assert info['status'] == 'initialized'
    
    def test_calculate_similarity(self):
        """Benzerlik hesaplama testi"""
        self.embedding_gen.initialize_model()
        
        # Test embeddings
        embedding1 = self.embedding_gen.generate_embedding("Test metin")
        embedding2 = self.embedding_gen.generate_embedding("Test metin")  # Aynı
        embedding3 = self.embedding_gen.generate_embedding("Farklı metin")
        
        # Aynı metinler için yüksek benzerlik
        similarity_same = self.embedding_gen.calculate_similarity(embedding1, embedding2)
        assert similarity_same == 1.0  # Deterministik olduğu için tam eşit
        
        # Farklı metinler için düşük benzerlik
        similarity_diff = self.embedding_gen.calculate_similarity(embedding1, embedding3)
        assert -1.0 <= similarity_diff <= 1.0  # Cosine similarity aralığı
    
    def test_calculate_similarity_edge_cases(self):
        """Benzerlik hesaplama edge case'leri"""
        # Boş embeddings
        empty1 = np.array([])
        empty2 = np.array([])
        similarity = self.embedding_gen.calculate_similarity(empty1, empty2)
        assert similarity == 0.0
        
        # Sıfır embedding
        zero1 = np.zeros(10)
        zero2 = np.zeros(10)
        similarity = self.embedding_gen.calculate_similarity(zero1, zero2)
        assert similarity == 0.0
    
    def test_find_similar_texts(self):
        """Benzer metin bulma testi"""
        self.embedding_gen.initialize_model()
        
        texts = ["Sokak çukur", "Yol delik", "Park temiz", "Çiçek güzel"]
        embeddings = self.embedding_gen.generate_batch_embeddings(texts)
        
        # Query embedding
        query_embedding = self.embedding_gen.generate_embedding("Sokak bozuk")
        
        # Benzer metinleri bul
        similar = self.embedding_gen.find_similar_texts(query_embedding, embeddings, texts, top_k=2)
        
        assert len(similar) == 2
        assert all('index' in item for item in similar)
        assert all('text' in item for item in similar)
        assert all('similarity' in item for item in similar)
        
        # Sonuçlar benzerliğe göre sıralı olmalı
        assert similar[0]['similarity'] >= similar[1]['similarity']
    
    def test_model_types(self):
        """Farklı model tiplerini test et"""
        # Dummy
        dummy_gen = EmbeddingGenerator(model_type='dummy')
        dummy_gen.initialize_model()
        assert dummy_gen.model_type == 'dummy'
        
        # OpenAI (simülasyon)
        openai_gen = EmbeddingGenerator(model_type='openai')
        openai_gen.initialize_model()
        assert openai_gen.model_type in ['openai', 'dummy']  # Fallback olabilir
        
        # Geçersiz tip
        invalid_gen = EmbeddingGenerator(model_type='invalid')
        invalid_gen.initialize_model()
        assert invalid_gen.model_type == 'dummy'  # Fallback'e düşmeli
