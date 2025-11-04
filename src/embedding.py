"""
Embedding üretme modülü - Ollama/OpenAI entegrasyonu
Bursa Nilüfer Belediyesi
"""

import numpy as np
from typing import List, Optional, Dict, Union
import pandas as pd
import logging
import requests
import json
import time
from pathlib import Path

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Embedding üretme sınıfı"""
    
    def __init__(self, model_type: str = "ollama", model_name: str = "mistral"):
        self.model_type = model_type.lower()
        self.model_name = model_name
        self.client = None
        self.embedding_dim = None
        
        # Ollama varsayılan ayarları
        self.ollama_base_url = "http://localhost:11434"
        
        # OpenAI ayarları
        self.openai_api_key = None
        
        # Dummy embedding boyutu (test için)
        self.dummy_embedding_dim = 384
    
    def initialize_model(self):
        """Embedding modelini başlatır"""
        try:
            if self.model_type == "ollama":
                return self._initialize_ollama()
            elif self.model_type == "openai":
                return self._initialize_openai()
            elif self.model_type == "sentence-transformers":
                return self._initialize_sentence_transformers()
            elif self.model_type == "dummy":
                return self._initialize_dummy()
            else:
                raise ValueError(f"Desteklenmeyen model tipi: {self.model_type}")
        except Exception as e:
            logger.warning(f"Model başlatılamadı ({self.model_type}): {e}")
            logger.info("Dummy mode'a geçiliyor...")
            self.model_type = "dummy"
            return self._initialize_dummy()
    
    def _initialize_ollama(self) -> bool:
        """Ollama modelini başlatır"""
        try:
            # Ollama servisinin çalışıp çalışmadığını kontrol et
            response = requests.get(f"{self.ollama_base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                available_models = [model['name'] for model in response.json().get('models', [])]
                # Model adını esnek kontrol et (mistral:latest vs mistral)
                model_found = any(self.model_name in model or model.startswith(self.model_name) 
                                for model in available_models)
                if model_found:
                    logger.info(f"Ollama modeli hazır: {self.model_name}")
                    self.embedding_dim = 4096  # Mistral için varsayılan
                    return True
                else:
                    logger.warning(f"Model bulunamadı: {self.model_name}. Mevcut modeller: {available_models}")
                    return False
            else:
                logger.warning("Ollama servisi yanıt vermiyor")
                return False
        except Exception as e:
            logger.warning(f"Ollama bağlantı hatası: {e}")
            return False
    
    def _initialize_openai(self) -> bool:
        """OpenAI modelini başlatır"""
        # OpenAI API key kontrolü (gerçek implementasyon için)
        logger.info("OpenAI modeli simülasyonu (API key gerekli)")
        self.embedding_dim = 3072  # text-embedding-3-large için
        return True
    
    def _initialize_sentence_transformers(self) -> bool:
        """Sentence-transformers modeli başlatır"""
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Sentence-transformers modeli başlatılıyor: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            logger.info(f"Sentence-transformers modeli hazır: {self.model_name} ({self.embedding_dim} boyut)")
            return True
        except ImportError:
            logger.error("sentence-transformers kütüphanesi bulunamadı. pip install sentence-transformers")
            raise
        except Exception as e:
            logger.error(f"Sentence-transformers modeli başlatılamadı: {e}")
            raise

    def _initialize_dummy(self) -> bool:
        """Dummy model (test için)"""
        logger.info("Dummy embedding modeli başlatıldı")
        self.embedding_dim = self.dummy_embedding_dim
        return True
    
    def generate_embedding(self, text: str) -> np.ndarray:
        """Tek bir metin için embedding üretir"""
        if not text or not isinstance(text, str):
            return np.zeros(self.embedding_dim or self.dummy_embedding_dim)
        
        if self.model_type == "ollama":
            return self._generate_ollama_embedding(text)
        elif self.model_type == "openai":
            return self._generate_openai_embedding(text)
        elif self.model_type == "sentence-transformers":
            return self._generate_sentence_transformers_embedding(text)
        else:  # dummy
            return self._generate_dummy_embedding(text)
    
    def _generate_ollama_embedding(self, text: str) -> np.ndarray:
        """Ollama ile embedding üretir"""
        try:
            payload = {
                "model": self.model_name,
                "prompt": text
            }
            
            response = requests.post(
                f"{self.ollama_base_url}/api/embeddings",
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                embedding = response.json().get('embedding', [])
                if embedding:
                    # Embedding boyutunu kontrol et ve normalize et
                    embedding_array = np.array(embedding, dtype=np.float32)
                    
                    # İlk embedding'de boyutu kaydet
                    if not hasattr(self, '_embedding_dim') or self._embedding_dim is None:
                        self._embedding_dim = len(embedding_array)
                        self.embedding_dim = self._embedding_dim
                        logger.info(f"Embedding boyutu belirlendi: {self._embedding_dim}")
                    
                    # Boyut tutarsızlığı varsa düzelt
                    if len(embedding_array) != self._embedding_dim:
                        if len(embedding_array) > self._embedding_dim:
                            embedding_array = embedding_array[:self._embedding_dim]
                        else:
                            # Eksik boyutları sıfırla doldur
                            padding = np.zeros(self._embedding_dim - len(embedding_array), dtype=np.float32)
                            embedding_array = np.concatenate([embedding_array, padding])
                    
                    return embedding_array
            
            logger.warning(f"Ollama embedding hatası: {response.status_code}")
            return self._generate_dummy_embedding(text)
            
        except Exception as e:
            logger.warning(f"Ollama embedding hatası: {e}")
            return self._generate_dummy_embedding(text)
    
    def _generate_openai_embedding(self, text: str) -> np.ndarray:
        """OpenAI ile embedding üretir (simülasyon)"""
        logger.debug("OpenAI embedding simülasyonu")
        return self._generate_dummy_embedding(text)
    
    def _generate_sentence_transformers_embedding(self, text: str) -> np.ndarray:
        """Sentence-transformers ile embedding üretir"""
        try:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding.astype(np.float32)
        except Exception as e:
            logger.error(f"Sentence-transformers embedding hatası: {e}")
            # Fallback to dummy
            return self._generate_dummy_embedding(text)

    def _generate_dummy_embedding(self, text: str) -> np.ndarray:
        """Dummy embedding üretir (test için)"""
        # Embedding boyutunu belirle
        dim = self._embedding_dim if hasattr(self, '_embedding_dim') and self._embedding_dim else self.dummy_embedding_dim
        
        # Metinden deterministik embedding oluştur
        np.random.seed(hash(text) % 2**32)
        embedding = np.random.normal(0, 1, dim).astype(np.float32)
        
        # Normalize et
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
            
        return embedding
    
    def generate_batch_embeddings(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Batch embedding üretme"""
        if not texts:
            return np.array([])
        
        logger.info(f"Batch embedding üretiliyor: {len(texts)} metin")
        
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            batch_embeddings = []
            
            for text in batch_texts:
                embedding = self.generate_embedding(text)
                batch_embeddings.append(embedding)
            
            embeddings.extend(batch_embeddings)
            
            if i % (batch_size * 10) == 0:  # Her 10 batch'te log
                logger.info(f"İlerleme: {min(i+batch_size, len(texts))}/{len(texts)}")
        
        return np.array(embeddings)
    
    def save_embeddings(self, embeddings: np.ndarray, file_path: str):
        """Embeddingleri dosyaya kaydeder"""
        try:
            # Klasör oluştur
            Path(file_path).parent.mkdir(parents=True, exist_ok=True)
            
            # NumPy formatında kaydet
            np.save(file_path, embeddings)
            logger.info(f"Embeddings kaydedildi: {file_path} ({embeddings.shape})")
            
        except Exception as e:
            logger.error(f"Embedding kaydetme hatası: {e}")
            raise
    
    def load_embeddings(self, file_path: str) -> np.ndarray:
        """Embeddingleri dosyadan yükler"""
        try:
            embeddings = np.load(file_path)
            logger.info(f"Embeddings yüklendi: {file_path} ({embeddings.shape})")
            return embeddings
            
        except Exception as e:
            logger.error(f"Embedding yükleme hatası: {e}")
            raise
    
    def get_embedding_info(self) -> Dict:
        """Embedding bilgilerini döner"""
        return {
            'model_type': self.model_type,
            'model_name': self.model_name,
            'embedding_dim': self.embedding_dim,
            'status': 'initialized' if self.embedding_dim else 'not_initialized'
        }
    
    def calculate_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """İki embedding arasındaki cosine similarity hesaplar"""
        if embedding1.size == 0 or embedding2.size == 0:
            return 0.0
        
        # Cosine similarity
        dot_product = np.dot(embedding1, embedding2)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def find_similar_texts(self, query_embedding: np.ndarray, embeddings: np.ndarray, 
                          texts: List[str], top_k: int = 5) -> List[Dict]:
        """Query embedding'e en benzer metinleri bulur"""
        similarities = []
        
        for i, embedding in enumerate(embeddings):
            similarity = self.calculate_similarity(query_embedding, embedding)
            similarities.append({
                'index': i,
                'text': texts[i] if i < len(texts) else "",
                'similarity': similarity
            })
        
        # Benzerliğe göre sırala
        similarities.sort(key=lambda x: x['similarity'], reverse=True)
        
        return similarities[:top_k]
