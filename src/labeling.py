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
        
        # Türkçe prompt template'leri - Vatandaş dili spesifik kategoriler için optimize edildi
        self.category_prompt_template = """
Bu vatandaş taleplerini analiz et ve VATANDAŞ DİLİNE UYGUN spesifik bir kategori başlığı öner.

Örnek talepler:
{examples}

ÖNEMLİ KURALLAR:
1. TEK KELİMELİK BAŞLIK YASAK (örn: "Geri dönüşüm", "Hayvan", "İmar")
2. Genel başlık üretme (örn: "Genel Şikayet", "Çeşitli Talepler", "Sokak sorunu", "Park Sorunları")
3. Vatandaşın yazdığı dile sadık kal
4. EN AZ 2 KELİME kullan (tercihen 3-4 kelime)
5. Vatandaşın cümlesine yakın ifade olmalı
6. Türkçe olmalı
7. Belediye hizmetlerine uygun olmalı

ÖRNEKLER:
- "Çöp konteyneri dolu" ✅
- "Geri dönüşüm torbası alınmamış" ✅
- "Hasta kedi var" ✅
- "Bina önü moloz kaldırılması" ✅
- "İmar durumum hatalı" ✅
- "Budama atıkları alınmamış" ✅
- "Hız kesici yapılması" ✅
- "Kedi Evleri Yapımı" ✅
- "Veraset Bildirimi" ✅

YASAK ÖRNEKLER:
- "Geri dönüşüm" ❌ (tek kelime)
- "Hayvan" ❌ (tek kelime)
- "İmar" ❌ (tek kelime)
- "Sokak sorunu" ❌ (çok genel)
- "Park Sorunları" ❌ (çok genel)
- "Sayın Olarak" ❌ (anlamsız)
- "Caddesi Mahallesi" ❌ (anlamsız)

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
        """Ollama ile kategori başlığı üretir - Ultra spesifik kategoriler için"""
        try:
            examples_text = "\n".join([f"- {text[:100]}..." if len(text) > 100 else f"- {text}" for text in texts])
            prompt = self.category_prompt_template.format(examples=examples_text)
            
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.2,  # Daha düşük temperature - daha tutarlı
                    "top_p": 0.8,
                    "max_tokens": 60
                }
            }
            
            response = requests.post(
                f"{self.ollama_base_url}/api/generate",
                json=payload,
                timeout=60  # Timeout artırıldı
            )
            
            if response.status_code == 200:
                result = response.json().get('response', '').strip()
                # İlk satırı al ve temizle
                category = result.split('\n')[0].strip()
                category = category.replace('Kategori:', '').replace('kategori:', '').strip()
                
                # Tek kelimelik ve anlamsız başlıkları reddet
                if category and len(category) > 3:
                    words = category.split()
                    if len(words) >= 2:  # En az 2 kelime olmalı
                        if not self._is_meaningless_category(category):
                            return category
                        else:
                            logger.warning(f"Anlamsız başlık reddedildi: {category}")
                            return self._generate_dummy_label(texts)
                    else:
                        logger.warning(f"Tek kelimelik başlık reddedildi: {category}")
                        return self._generate_dummy_label(texts)
            
            logger.warning("Ollama'dan geçerli kategori alınamadı")
            return self._generate_dummy_label(texts)
            
        except Exception as e:
            logger.warning(f"Ollama kategori üretme hatası: {e}")
            return self._generate_dummy_label(texts)
    
    def _generate_openai_label(self, texts: List[str]) -> str:
        """OpenAI ile kategori başlığı üretir (simülasyon)"""
        logger.debug("OpenAI kategori üretimi simülasyonu")
        return self._generate_dummy_label(texts)
    
    def _is_meaningless_category(self, category: str) -> bool:
        """Anlamsız kategorileri tespit eder"""
        meaningless_patterns = [
            'sayın olarak', 'caddesi mahallesi', 'nilüfer olarak', 'üçevler bursa',
            'asfalt 2020', 'talebi letti', 'olarak lütfen', 'bulunan ederim',
            'işlem belediye', 'adresi gereği', 'mahallesi yeni', 'bariş talebi',
            'talebi sultan', 'bursa inşaat', 'kulvar havuz', 'gümüştepe 5106',
            'apartman apartmanın', 'çali talebi', 'barbaros talebi', 'konak talep'
        ]
        
        category_lower = category.lower()
        return any(pattern in category_lower for pattern in meaningless_patterns)

    def _generate_dummy_label(self, texts: List[str]) -> str:
        """Dummy kategori başlığı üretir - Vatandaş dili spesifik kategoriler için optimize edildi"""
        # Basit anahtar kelime analizi
        all_words = []
        for text in texts:
            words = text.lower().split()
            all_words.extend(words)

        # En sık geçen kelimeleri bul
        word_counts = Counter(all_words)

        # Stop words ve çok kısa kelimeleri filtrele
        stop_words = {'bir', 'bu', 'da', 'de', 've', 'ki', 'mi', 'mu', 'mü', 'ile', 'için', 'var', 'yok', 'olan', 'olan', 'çok', 'daha', 'en', 'gibi'}
        common_words = [word for word, count in word_counts.most_common(15)
                       if len(word) > 2 and word not in stop_words]
        
        # Ultra spesifik kategori belirleme - vatandaşın diline sadık kal
        if any(word in ['çöp', 'konteyner', 'konteyneri'] for word in common_words):
            if 'dolu' in common_words:
                return "Çöp konteyneri dolu"
            elif 'kırık' in common_words or 'bozuk' in common_words:
                return "Çöp konteyneri kırık"
            elif 'yok' in common_words or 'eksik' in common_words:
                return "Çöp konteyneri yok"
            elif 'taşma' in common_words or 'taşan' in common_words:
                return "Çöp konteyneri taşmış"
            else:
                return "Çöp konteyneri sorunu"
        
        elif any(word in ['geri', 'dönüşüm', 'recycling'] for word in common_words):
            if 'alınmamış' in common_words or 'alınmadı' in common_words:
                return "Geri dönüşüm torbası alınmamış"
            elif 'bırakılmamış' in common_words or 'bırakılmadı' in common_words:
                return "Geri dönüşüm torbası bırakılmamış"
            elif 'torbası' in common_words:
                return "Geri dönüşüm torbası sorunu"
            else:
                return "Geri dönüşüm işlemi"
        
        elif any(word in ['tuvalet', 'wc', 'lavabo'] for word in common_words):
            if 'kirli' in common_words or 'pis' in common_words:
                return "Tuvaletler kirli"
            elif 'bozuk' in common_words or 'kırık' in common_words:
                return "Tuvaletler bozuk"
            elif 'kapısı' in common_words:
                return "Tuvalet kapısı bozuk"
            else:
                return "Tuvalet sorunu"
        
        elif any(word in ['sokak', 'yol', 'cadde'] for word in common_words):
            if 'çukur' in common_words:
                return "Sokakta çukur var"
            elif 'bozuk' in common_words or 'kırık' in common_words:
                return "Sokak bozuk"
            elif 'temizlik' in common_words or 'kirli' in common_words:
                return "Sokak temizliği"
            elif 'moloz' in common_words:
                return "Sokakta moloz var"
            else:
                return "Sokak sorunu"
        
        elif any(word in ['aydınlatma', 'lamba', 'ışık'] for word in common_words):
            if 'yok' in common_words or 'sönük' in common_words:
                return "Aydınlatma yok"
            elif 'bozuk' in common_words or 'kırık' in common_words:
                return "Aydınlatma bozuk"
            elif 'sönük' in common_words:
                return "Aydınlatma sönük"
            else:
                return "Aydınlatma sorunu"
        
        elif any(word in ['hayvan', 'köpek', 'kedi'] for word in common_words):
            if 'ölü' in common_words or 'ölüsü' in common_words:
                return "Hayvan ölüsü var"
            elif 'sahipsiz' in common_words or 'başıboş' in common_words:
                return "Sahipsiz hayvan"
            elif 'hasta' in common_words:
                return "Hasta hayvan var"
            elif 'kuduz' in common_words:
                return "Kuduz şüphesi var"
            elif 'veteriner' in common_words:
                return "Veteriner çağrısı"
            else:
                return "Hayvan sorunu"
        
        elif any(word in ['imar', 'tapu', 'ruhsat'] for word in common_words):
            if 'hatalı' in common_words or 'yanlış' in common_words:
                return "İmar durumu hatalı"
            elif 'eksik' in common_words or 'yok' in common_words:
                return "İmar belgesi eksik"
            elif 'durumu' in common_words:
                return "İmar durumu sorunu"
            else:
                return "İmar işlemi"
        
        elif any(word in ['su', 'kanalizasyon', 'sızıntı'] for word in common_words):
            if 'sızıntı' in common_words:
                return "Su sızıntısı var"
            elif 'kesik' in common_words or 'yok' in common_words:
                return "Su kesik"
            elif 'basınç' in common_words:
                return "Su basıncı düşük"
            else:
                return "Su sorunu"
        
        elif any(word in ['bina', 'moloz', 'eşya'] for word in common_words):
            if 'moloz' in common_words:
                return "Bina önü moloz kaldırılması"
            elif 'eşya' in common_words:
                return "Eski eşyaların alınması"
            elif 'temizlik' in common_words:
                return "Bina temizliği"
            else:
                return "Bina sorunu"
        
        else:
            # En sık geçen spesifik kelimeleri birleştir - en az 2 kelime
            if common_words:
                # İlk 2-3 spesifik kelimeyi al
                specific_words = [word for word in common_words[:4] if len(word) > 3]
                if len(specific_words) >= 2:
                    return " ".join(specific_words[:2]).title()
                elif len(specific_words) == 1:
                    # Tek kelime varsa ek kelime ekle
                    return f"{specific_words[0].title()} sorunu"
            
            # Son çare: rastgele spesifik kategori
            fallback_categories = [
                "Genel talep", "Hizmet talebi", "Şikayet", "Bilgi talebi", 
                "İşlem talebi", "Kontrol talebi", "Düzenleme talebi"
            ]
            return random.choice(fallback_categories)
    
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
            # CSV formatında kaydet (category,count,percentage)
            csv_data = []
            total_items = sum(info['item_count'] for info in category_dict['categories'].values())
            
            for cluster_id, info in category_dict['categories'].items():
                percentage = (info['item_count'] / total_items) * 100
                # Çift tırnakları kaldır
                category_name = info['name'].strip('"')
                csv_data.append({
                    'category': category_name,
                    'count': info['item_count'],
                    'percentage': round(percentage, 1)
                })
            
            # Count'a göre sırala (büyükten küçüğe)
            csv_data.sort(key=lambda x: x['count'], reverse=True)
            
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
    
    def detect_general_categories(self) -> Dict[str, List[str]]:
        """Genel kategorileri tespit eder ve iyileştirme önerileri sunar"""
        if not self.category_dict:
            return {}
        
        general_categories = []
        single_word_categories = []
        specific_categories = []
        
        for cluster_id, info in self.category_dict.items():
            category = info['label']
            words = category.split()
            
            # Tek kelimelik kategoriler
            if len(words) == 1:
                single_word_categories.append(category)
            # Genel kategoriler
            elif any(word in category.lower() for word in ['sorunu', 'sorun', 'talebi', 'talepler', 'işlemi', 'işlemler']):
                general_categories.append(category)
            else:
                specific_categories.append(category)
        
        return {
            'general_categories': general_categories,
            'single_word_categories': single_word_categories,
            'specific_categories': specific_categories,
            'general_count': len(general_categories),
            'single_word_count': len(single_word_categories),
            'specific_count': len(specific_categories),
            'total_count': len(self.category_dict)
        }
    
    def merge_similar_categories(self) -> Dict[int, str]:
        """Benzer genel kategorileri birleştirir"""
        if not self.category_dict:
            return {}
        
        # Genel kategori grupları
        category_groups = {
            'Sokak sorunu': ['Sokak Temizliği', 'Sokak Asfaltı', 'Sokak Tadilatı', 'Sokak Düzeni'],
            'Çöp sorunu': ['Çöp toplama talebi', 'Çöp Alınması Talebi', 'Çöp Toplama Sorunları', 'Çöp Alınmama Sorunu'],
            'Park sorunu': ['Park Sorunları', 'Park bakım eksikliği', 'Park Alanı Düzenlemesi'],
            'Atık sorunu': ['Atık Alınması Talebi', 'Atık kaldırma', 'Atık Temizliği', 'Atıkların Alınması'],
            'Konteyner sorunu': ['Çöp konteyneri sorunu', 'Konteyner ve Atık', 'Konteyner Atık Temizliği']
        }
        
        merged_categories = {}
        
        for cluster_id, info in self.category_dict.items():
            category = info['label']
            
            # Hangi gruba ait olduğunu kontrol et
            for group_name, patterns in category_groups.items():
                if any(pattern.lower() in category.lower() for pattern in patterns):
                    merged_categories[cluster_id] = group_name
                    logger.info(f"Kategori birleştirildi: '{category}' → '{group_name}'")
                    break
            else:
                # Grup bulunamadı, orijinal kategoriyi koru
                merged_categories[cluster_id] = category
        
        return merged_categories
    
    def refine_general_categories(self) -> Dict[int, str]:
        """Genel kategorileri daha spesifik hale getirir"""
        if not self.category_dict:
            return {}
        
        refined_categories = {}
        
        for cluster_id, info in self.category_dict.items():
            category = info['label']
            words = category.split()
            
            # Genel kategorileri tespit et
            if len(words) == 1 or any(word in category.lower() for word in ['sorunu', 'sorun', 'talebi', 'talepler', 'işlemi', 'işlemler']):
                # Temsili metinleri al
                representative_texts = info['representative_texts']
                
                # Daha spesifik kategori üret
                refined_category = self._generate_specific_category(representative_texts, category)
                refined_categories[cluster_id] = refined_category
                
                logger.info(f"Kategori iyileştirildi: '{category}' → '{refined_category}'")
        
        return refined_categories
    
    def _generate_specific_category(self, texts: List[str], original_category: str) -> str:
        """Genel kategoriden daha spesifik kategori üretir"""
        # Basit anahtar kelime analizi
        all_words = []
        for text in texts:
            words = text.lower().split()
            all_words.extend(words)
        
        # En sık geçen kelimeleri bul
        word_counts = Counter(all_words)
        
        # Stop words ve çok kısa kelimeleri filtrele
        stop_words = {'bir', 'bu', 'da', 'de', 've', 'ki', 'mi', 'mu', 'mü', 'ile', 'için', 'var', 'yok', 'olan', 'olan', 'çok', 'daha', 'en', 'gibi'}
        common_words = [word for word, count in word_counts.most_common(15) 
                       if len(word) > 2 and word not in stop_words]
        
        # Orijinal kategoriden kelime al
        original_words = original_category.lower().split()
        
        # Spesifik kategori belirleme
        if 'sokak' in original_words:
            if 'çukur' in common_words:
                return "Sokakta çukur var"
            elif 'bozuk' in common_words or 'kırık' in common_words:
                return "Sokak bozuk"
            elif 'temizlik' in common_words or 'kirli' in common_words:
                return "Sokak temizliği"
            else:
                return "Sokak düzenlemesi"
        
        elif 'çöp' in original_words:
            if 'konteyner' in common_words:
                if 'dolu' in common_words:
                    return "Çöp konteyneri dolu"
                elif 'kırık' in common_words or 'bozuk' in common_words:
                    return "Çöp konteyneri kırık"
                elif 'yok' in common_words or 'eksik' in common_words:
                    return "Çöp konteyneri yok"
                else:
                    return "Çöp konteyneri sorunu"
            else:
                return "Çöp toplama talebi"
        
        elif 'hayvan' in original_words:
            if 'ölü' in common_words or 'ölüsü' in common_words:
                return "Hayvan ölüsü var"
            elif 'sahipsiz' in common_words or 'başıboş' in common_words:
                return "Sahipsiz hayvan"
            elif 'hasta' in common_words:
                return "Hasta hayvan var"
            else:
                return "Hayvan bakım talebi"
        
        else:
            # En sık geçen spesifik kelimeleri birleştir
            if common_words:
                specific_words = [word for word in common_words[:3] if len(word) > 3]
                if len(specific_words) >= 2:
                    return " ".join(specific_words[:2]).title()
            
            return original_category
