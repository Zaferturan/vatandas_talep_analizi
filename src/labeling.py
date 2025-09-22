"""
Kategori etiketleme modülü - cluster özetleme, kategori başlığı çıkarma
Bursa Nilüfer Belediyesi
"""

from typing import List, Dict, Optional
import pandas as pd
import numpy as np
import logging
import json
import requests
import random
from pathlib import Path
from collections import Counter

logger = logging.getLogger(__name__)


class CategoryLabeler:
    """Kategori etiketleme sınıfı"""
    
    def __init__(self, llm_model: str = "ollama", model_name: str = "mistral"):
        self.llm_model = llm_model.lower()
        self.model_name = model_name
        self.client = None
        self.category_dict = {}
        
        # Ollama ayarları
        self.ollama_base_url = "http://localhost:11434"
        
        # OpenAI ayarları
        self.openai_api_key = None
        
        # Türkçe prompt template'leri
        self.category_prompt_template = """
Bu vatandaş taleplerini analiz et ve uygun bir kategori başlığı öner.

Örnek talepler:
{examples}

Lütfen bu taleplerin ortak temasını özetleyen kısa ve açık bir kategori başlığı ver.
Başlık Türkçe olmalı ve maksimum 4-5 kelime olmalı.
Sadece kategori başlığını ver, başka açıklama yapma.

Kategori:"""

        self.summary_prompt_template = """
Bu vatandaş taleplerinin ortak özelliklerini özetle:

{examples}

Bu taleplerin ortak noktası nedir? Kısa bir özet ver (maksimum 2 cümle):

Özet:"""
    
    def initialize_llm(self) -> bool:
        """LLM modelini başlatır"""
        try:
            if self.llm_model == "ollama":
                return self._initialize_ollama()
            elif self.llm_model == "openai":
                return self._initialize_openai()
            elif self.llm_model == "dummy":
                return self._initialize_dummy()
            else:
                raise ValueError(f"Desteklenmeyen LLM tipi: {self.llm_model}")
        except Exception as e:
            logger.warning(f"LLM başlatılamadı ({self.llm_model}): {e}")
            logger.info("Dummy mode'a geçiliyor...")
            self.llm_model = "dummy"
            return self._initialize_dummy()
    
    def _initialize_ollama(self) -> bool:
        """Ollama LLM'i başlatır"""
        try:
            response = requests.get(f"{self.ollama_base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                available_models = [model['name'] for model in response.json().get('models', [])]
                if self.model_name in available_models:
                    logger.info(f"Ollama LLM hazır: {self.model_name}")
                    return True
                else:
                    logger.warning(f"Model bulunamadı: {self.model_name}")
                    return False
            else:
                logger.warning("Ollama servisi yanıt vermiyor")
                return False
        except Exception as e:
            logger.warning(f"Ollama bağlantı hatası: {e}")
            return False
    
    def _initialize_openai(self) -> bool:
        """OpenAI LLM'i başlatır"""
        logger.info("OpenAI LLM simülasyonu")
        return True
    
    def _initialize_dummy(self) -> bool:
        """Dummy LLM (test için)"""
        logger.info("Dummy LLM başlatıldı")
        return True
    
    def extract_representative_texts(self, cluster_texts: List[str], n_samples: int = 5) -> List[str]:
        """Cluster'dan temsili metinleri seçer"""
        if not cluster_texts:
            return []
        
        # Metin uzunluklarına göre çeşitlilik sağla
        texts_with_length = [(text, len(text.split())) for text in cluster_texts]
        texts_with_length.sort(key=lambda x: x[1])  # Uzunluğa göre sırala
        
        n_samples = min(n_samples, len(cluster_texts))
        
        if n_samples <= 3:
            # Az metin varsa rastgele seç
            return random.sample(cluster_texts, n_samples)
        
        # Çeşitlilik için farklı uzunluklardan seç
        selected = []
        
        # En kısa
        selected.append(texts_with_length[0][0])
        
        # En uzun
        if len(texts_with_length) > 1:
            selected.append(texts_with_length[-1][0])
        
        # Ortadan
        if len(texts_with_length) > 2:
            mid_idx = len(texts_with_length) // 2
            selected.append(texts_with_length[mid_idx][0])
        
        # Kalan yerleri rastgele doldur
        remaining_texts = [text for text in cluster_texts if text not in selected]
        remaining_needed = n_samples - len(selected)
        
        if remaining_needed > 0 and remaining_texts:
            additional = random.sample(remaining_texts, min(remaining_needed, len(remaining_texts)))
            selected.extend(additional)
        
        return selected[:n_samples]
    
    def generate_category_label(self, representative_texts: List[str]) -> str:
        """LLM ile kategori başlığı üretir"""
        if not representative_texts:
            return "Genel Talepler"
        
        if self.llm_model == "ollama":
            return self._generate_ollama_label(representative_texts)
        elif self.llm_model == "openai":
            return self._generate_openai_label(representative_texts)
        else:
            return self._generate_dummy_label(representative_texts)
    
    def _generate_ollama_label(self, texts: List[str]) -> str:
        """Ollama ile kategori başlığı üretir"""
        try:
            examples_text = "\n".join([f"- {text[:100]}..." if len(text) > 100 else f"- {text}" for text in texts])
            prompt = self.category_prompt_template.format(examples=examples_text)
            
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.3,
                    "top_p": 0.9,
                    "max_tokens": 50
                }
            }
            
            response = requests.post(
                f"{self.ollama_base_url}/api/generate",
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json().get('response', '').strip()
                # İlk satırı al ve temizle
                category = result.split('\n')[0].strip()
                category = category.replace('Kategori:', '').replace('kategori:', '').strip()
                
                if category and len(category) > 3:
                    return category
            
            logger.warning("Ollama'dan geçerli kategori alınamadı")
            return self._generate_dummy_label(texts)
            
        except Exception as e:
            logger.warning(f"Ollama kategori üretme hatası: {e}")
            return self._generate_dummy_label(texts)
    
    def _generate_openai_label(self, texts: List[str]) -> str:
        """OpenAI ile kategori başlığı üretir (simülasyon)"""
        logger.debug("OpenAI kategori üretimi simülasyonu")
        return self._generate_dummy_label(texts)
    
    def _generate_dummy_label(self, texts: List[str]) -> str:
        """Dummy kategori başlığı üretir"""
        # Basit anahtar kelime analizi
        all_words = []
        for text in texts:
            words = text.lower().split()
            all_words.extend(words)
        
        # En sık geçen kelimeleri bul
        word_counts = Counter(all_words)
        
        # Stop words ve çok kısa kelimeleri filtrele
        stop_words = {'bir', 'bu', 'da', 'de', 've', 'ki', 'mi', 'mu', 'mü', 'ile', 'için', 'var', 'yok'}
        common_words = [word for word, count in word_counts.most_common(10) 
                       if len(word) > 2 and word not in stop_words]
        
        # Kural tabanlı kategori belirleme
        if any(word in ['sokak', 'yol', 'cadde', 'çukur', 'asfalt'] for word in common_words):
            return "Yol ve Sokak Sorunları"
        elif any(word in ['aydınlatma', 'lamba', 'ışık'] for word in common_words):
            return "Aydınlatma Sorunları"
        elif any(word in ['park', 'yeşil', 'ağaç', 'çiçek'] for word in common_words):
            return "Park ve Yeşil Alan"
        elif any(word in ['temizlik', 'çöp', 'kirli'] for word in common_words):
            return "Temizlik Hizmetleri"
        elif any(word in ['su', 'kanalizasyon', 'sızıntı'] for word in common_words):
            return "Su ve Kanalizasyon"
        elif any(word in ['trafik', 'işaret', 'park'] for word in common_words):
            return "Trafik ve Ulaşım"
        else:
            # En sık geçen 2-3 kelimeyi birleştir
            if common_words:
                return " ".join(common_words[:2]).title() + " Talepleri"
            else:
                return f"Kategori {random.randint(1, 100)}"
    
    def generate_summary(self, representative_texts: List[str]) -> str:
        """Cluster için özet açıklama üretir"""
        if not representative_texts:
            return "Bu kategoride çeşitli vatandaş talepleri bulunmaktadır."
        
        # Basit özet üretme
        total_texts = len(representative_texts)
        avg_length = sum(len(text.split()) for text in representative_texts) / total_texts
        
        return f"Bu kategoride {total_texts} örnek talep bulunmaktadır. Ortalama {avg_length:.0f} kelimelik talepler içermektedir."
    
    def label_all_clusters(self, clustered_data: pd.DataFrame) -> Dict[int, Dict]:
        """Tüm cluster'ları etiketler"""
        if 'cluster_id' not in clustered_data.columns:
            raise ValueError("DataFrame'de cluster_id sütunu bulunamadı")
        
        logger.info("Cluster'lar etiketleniyor...")
        
        cluster_labels = {}
        unique_clusters = clustered_data['cluster_id'].unique()
        
        for cluster_id in unique_clusters:
            if cluster_id < 0:  # Noise points
                continue
            
            logger.info(f"Cluster {cluster_id} işleniyor...")
            
            # Cluster'daki metinleri al
            cluster_data = clustered_data[clustered_data['cluster_id'] == cluster_id]
            
            # Multi-label dataset için chunk_text, normal dataset için cleaned_text kullan
            if 'chunk_text' in cluster_data.columns:
                cluster_texts = cluster_data['chunk_text'].tolist()
            elif 'cleaned_text' in cluster_data.columns:
                cluster_texts = cluster_data['cleaned_text'].tolist()
            else:
                logger.warning(f"Cluster {cluster_id} için uygun metin sütunu bulunamadı")
                continue
            
            # Temsili metinleri seç
            representative_texts = self.extract_representative_texts(cluster_texts, n_samples=5)
            
            # Kategori başlığı üret
            category_label = self.generate_category_label(representative_texts)
            
            # Özet üret
            summary = self.generate_summary(representative_texts)
            
            # Cluster bilgilerini kaydet
            cluster_labels[int(cluster_id)] = {
                'label': category_label,
                'summary': summary,
                'size': len(cluster_data),
                'representative_texts': representative_texts,
                'sample_original_texts': cluster_data.get('original_text', cluster_data.get('ACIKLAMA', [])).head(3).tolist()
            }
            
            logger.info(f"Cluster {cluster_id}: '{category_label}' ({len(cluster_data)} öğe)")
        
        self.category_dict = cluster_labels
        logger.info(f"Toplam {len(cluster_labels)} cluster etiketlendi")
        
        return cluster_labels
    
    def create_category_dictionary(self, labels_dict: Dict[int, Dict]) -> Dict:
        """Kategori sözlüğü oluşturur"""
        category_dict = {
            'metadata': {
                'total_clusters': len(labels_dict),
                'total_items': sum(info['size'] for info in labels_dict.values()),
                'generation_method': self.llm_model,
                'model_name': self.model_name
            },
            'categories': {}
        }
        
        for cluster_id, info in labels_dict.items():
            category_dict['categories'][cluster_id] = {
                'id': cluster_id,
                'name': info['label'],
                'description': info['summary'],
                'item_count': info['size'],
                'examples': info['sample_original_texts']
            }
        
        return category_dict
    
    def save_category_dictionary(self, file_path: str, format: str = 'json'):
        """Kategori sözlüğünü kaydeder"""
        if not self.category_dict:
            raise ValueError("Önce cluster'ları etiketleyiniz")
        
        # Klasör oluştur
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Kategori sözlüğü oluştur
        category_dict = self.create_category_dictionary(self.category_dict)
        
        if format.lower() == 'json':
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(category_dict, f, ensure_ascii=False, indent=2)
            
        elif format.lower() == 'csv':
            # CSV formatında kaydet
            csv_data = []
            for cluster_id, info in category_dict['categories'].items():
                csv_data.append({
                    'cluster_id': cluster_id,
                    'category_name': info['name'],
                    'description': info['description'],
                    'item_count': info['item_count'],
                    'examples': '; '.join(info['examples'])
                })
            
            df = pd.DataFrame(csv_data)
            df.to_csv(file_path, index=False, encoding='utf-8')
        
        else:
            raise ValueError(f"Desteklenmeyen format: {format}")
        
        logger.info(f"Kategori sözlüğü kaydedildi: {file_path}")
    
    def get_category_summary(self) -> Dict:
        """Kategori özetini döner"""
        if not self.category_dict:
            return {}
        
        total_items = sum(info['size'] for info in self.category_dict.values())
        
        return {
            'total_categories': len(self.category_dict),
            'total_items': total_items,
            'avg_items_per_category': total_items / len(self.category_dict) if self.category_dict else 0,
            'largest_category': max(self.category_dict.items(), key=lambda x: x[1]['size'])[1] if self.category_dict else None,
            'categories_list': [(info['label'], info['size']) for info in self.category_dict.values()]
        }
