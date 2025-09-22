"""
Metin ön işleme modülü - temizleme, cümle/öbek bölme
Bursa Nilüfer Belediyesi
"""

import re
from typing import List, Dict, Set
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class TextPreprocessor:
    """Metin ön işleme sınıfı"""
    
    def __init__(self):
        # Türkçe stop words (temel set)
        self.stop_words = {
            'bir', 'bu', 'da', 'de', 've', 'ki', 'mi', 'mu', 'mü', 'ile', 'için',
            'olan', 'olarak', 'var', 'yok', 'gibi', 'kadar', 'daha', 'en', 'çok',
            'az', 'tüm', 'bütün', 'her', 'hiç', 'kendi', 'o', 'ben', 'sen', 'biz',
            'siz', 'onlar', 'şu', 'şey', 'ne', 'nasıl', 'neden', 'niçin', 'nerede',
            'ne', 'zaman', 'hangi', 'kim', 'kime', 'kimin', 'ya', 'veya', 'ama',
            'fakat', 'ancak', 'lakin', 'ise', 'eğer', 'madem', 'çünkü', 'zira'
        }
        
        # Temizleme regex'leri
        self.phone_pattern = re.compile(r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{2}[-.\s]?\d{2}\b')
        self.email_pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
        self.url_pattern = re.compile(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+')
    
    def clean_text(self, text: str) -> str:
        """Metni temizler"""
        if not isinstance(text, str):
            return ""
        
        # Küçük harfe çevir
        text = text.lower()
        
        # Telefon numaralarını temizle
        text = self.phone_pattern.sub(' [TELEFON] ', text)
        
        # Email adreslerini temizle
        text = self.email_pattern.sub(' [EMAIL] ', text)
        
        # URL'leri temizle
        text = self.url_pattern.sub(' [URL] ', text)
        
        # Özel karakterleri temizle (Türkçe karakterleri koru) - daha yumuşak temizleme
        text = re.sub(r'[^\w\sçğıöşüÇĞIİÖŞÜ.-]', ' ', text)
        text = re.sub(r'\.+', ' ', text)  # Çoklu noktaları temizle
        
        # Çoklu boşlukları tek boşluğa çevir
        text = re.sub(r'\s+', ' ', text)
        
        # Baş ve son boşlukları temizle
        text = text.strip()
        
        return text
    
    def remove_stop_words(self, text: str) -> str:
        """Stop words'leri kaldırır"""
        words = text.split()
        filtered_words = [word for word in words if word not in self.stop_words]
        return ' '.join(filtered_words)
    
    def split_sentences(self, text: str) -> List[str]:
        """Metni cümlelere böler"""
        if not isinstance(text, str):
            return []
        
        # Türkçe cümle sonlandırıcıları
        sentence_endings = r'[.!?;:]'
        sentences = re.split(sentence_endings, text)
        
        # Boş cümleleri filtrele ve temizle
        cleaned_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 5:  # Daha esnek filtre
                cleaned_sentences.append(sentence)
        
        return cleaned_sentences
    
    def split_chunks(self, text: str) -> List[str]:
        """Metni öbeklere böler (multi-label için)"""
        if not isinstance(text, str):
            return []
        
        # Virgül, noktalı virgül ve "ve" ile ayır
        chunk_separators = r'[,;]|\s+ve\s+|\s+ile\s+|\s+ayrıca\s+|\s+bunun\s+yanında\s+'
        chunks = re.split(chunk_separators, text, flags=re.IGNORECASE)
        
        # Öbekleri temizle ve filtrele
        cleaned_chunks = []
        for chunk in chunks:
            chunk = chunk.strip()
            if len(chunk) > 10:  # Daha esnek filtre
                cleaned_chunks.append(chunk)
        
        # Eğer hiç öbek yoksa orijinal metni döndür
        if not cleaned_chunks and len(text.strip()) > 10:
            cleaned_chunks = [text.strip()]
        
        return cleaned_chunks
    
    def extract_keywords(self, text: str, min_length: int = 3) -> List[str]:
        """Metinden anahtar kelimeler çıkarır"""
        if not isinstance(text, str):
            return []
        
        # Metni temizle
        clean_text = self.clean_text(text)
        clean_text = self.remove_stop_words(clean_text)
        
        # Kelimeleri ayır ve filtrele
        words = clean_text.split()
        keywords = [word for word in words if len(word) >= min_length]
        
        # Tekrarları kaldır ama sırayı koru
        seen = set()
        unique_keywords = []
        for keyword in keywords:
            if keyword not in seen:
                seen.add(keyword)
                unique_keywords.append(keyword)
        
        return unique_keywords
    
    def preprocess_dataframe(self, df: pd.DataFrame, text_column: str = 'ACIKLAMA', 
                             enable_multi_label: bool = False) -> pd.DataFrame:
        """DataFrame'deki metinleri işler"""
        if text_column not in df.columns:
            raise ValueError(f"'{text_column}' sütunu bulunamadı")
        
        logger.info(f"Metin ön işleme başlıyor: {len(df)} satır")
        
        # Kopya oluştur
        processed_df = df.copy()
        
        # Temizlenmiş metinler
        processed_df['cleaned_text'] = processed_df[text_column].apply(self.clean_text)
        
        # Cümlelere bölünmüş metinler
        processed_df['sentences'] = processed_df[text_column].apply(self.split_sentences)
        
        # Öbeklere bölünmüş metinler (multi-label için)
        processed_df['chunks'] = processed_df[text_column].apply(self.split_chunks)
        
        # Anahtar kelimeler
        processed_df['keywords'] = processed_df['cleaned_text'].apply(self.extract_keywords)
        
        # Multi-label desteği
        if enable_multi_label:
            processed_df = self._add_multi_label_features(processed_df, text_column)
        
        # İstatistikler
        processed_df['text_length'] = processed_df[text_column].str.len()
        processed_df['word_count'] = processed_df['cleaned_text'].str.split().str.len()
        processed_df['sentence_count'] = processed_df['sentences'].str.len()
        processed_df['chunk_count'] = processed_df['chunks'].str.len()
        
        logger.info(f"Metin ön işleme tamamlandı")
        return processed_df
    
    def _add_multi_label_features(self, df: pd.DataFrame, text_column: str) -> pd.DataFrame:
        """Multi-label özelliklerini ekler"""
        logger.info("Multi-label özellikler ekleniyor...")
        
        # Her öbek için ayrı embedding hazırlığı
        df['chunk_texts'] = df['chunks'].apply(self._prepare_chunk_texts)
        
        # Öbek bazlı anahtar kelimeler
        df['chunk_keywords'] = df['chunks'].apply(
            lambda chunks: [self.extract_keywords(chunk) for chunk in chunks]
        )
        
        # Potansiyel kategori sinyalleri
        df['category_signals'] = df[text_column].apply(self._extract_category_signals)
        
        return df
    
    def _prepare_chunk_texts(self, chunks: List[str]) -> List[str]:
        """Öbekleri embedding için hazırlar"""
        if not chunks:
            return []
        
        prepared_chunks = []
        for chunk in chunks:
            # Her öbeği temizle
            cleaned_chunk = self.clean_text(chunk)
            if len(cleaned_chunk.split()) >= 3:  # En az 3 kelime
                prepared_chunks.append(cleaned_chunk)
        
        return prepared_chunks
    
    def _extract_category_signals(self, text: str) -> Dict[str, List[str]]:
        """Metinden kategori sinyalleri çıkarır"""
        if not isinstance(text, str):
            return {}
        
        text_lower = text.lower()
        
        # Kategori sinyalleri (anahtar kelime grupları)
        category_signals = {
            'yol_sokak': ['sokak', 'yol', 'cadde', 'çukur', 'delik', 'asfalt', 'kaldırım'],
            'aydınlatma': ['aydınlatma', 'lamba', 'ışık', 'ampul', 'elektrik'],
            'temizlik': ['temizlik', 'çöp', 'kirli', 'pis', 'temiz', 'süpürme'],
            'park_yeşil': ['park', 'yeşil', 'ağaç', 'çiçek', 'çim', 'bahçe'],
            'su_kanalizasyon': ['su', 'kanalizasyon', 'sızıntı', 'tıkanıklık', 'rögar'],
            'trafik': ['trafik', 'işaret', 'levha', 'park', 'araç', 'yaya'],
            'spor': ['spor', 'futbol', 'basketbol', 'tenis', 'sahası'],
            'ulaşım': ['otobüs', 'minibüs', 'durak', 'sefer', 'saatleri'],
            'güvenlik': ['güvenlik', 'kamera', 'aydınlatma', 'devriye'],
            'sosyal': ['sosyal', 'etkinlik', 'kurs', 'eğitim', 'aktivite']
        }
        
        found_signals = {}
        for category, keywords in category_signals.items():
            found_keywords = [kw for kw in keywords if kw in text_lower]
            if found_keywords:
                found_signals[category] = found_keywords
        
        return found_signals
    
    def create_multi_label_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """Multi-label dataset oluşturur"""
        if 'chunk_texts' not in df.columns:
            raise ValueError("DataFrame multi-label özelliklerle işlenmemiş")
        
        logger.info("Multi-label dataset oluşturuluyor...")
        
        # Her öbek için ayrı satır oluştur
        multi_label_rows = []
        
        for idx, row in df.iterrows():
            original_id = row['ID']
            chunks = row['chunk_texts']
            
            if not chunks:
                # Öbek yoksa orijinal metni kullan
                multi_label_rows.append({
                    'original_id': original_id,
                    'chunk_id': 0,
                    'chunk_text': row['cleaned_text'],
                    'original_text': row['ACIKLAMA'],
                    'category_signals': row.get('category_signals', {}),
                    'is_single_chunk': True
                })
            else:
                # Her öbek için ayrı satır
                for chunk_idx, chunk_text in enumerate(chunks):
                    multi_label_rows.append({
                        'original_id': original_id,
                        'chunk_id': chunk_idx,
                        'chunk_text': chunk_text,
                        'original_text': row['ACIKLAMA'],
                        'category_signals': row.get('category_signals', {}),
                        'is_single_chunk': False
                    })
        
        multi_label_df = pd.DataFrame(multi_label_rows)
        logger.info(f"Multi-label dataset oluşturuldu: {len(df)} → {len(multi_label_df)} satır")
        
        return multi_label_df
    
    def merge_multi_label_results(self, multi_label_results: pd.DataFrame) -> pd.DataFrame:
        """Multi-label sonuçlarını orijinal kayıtlara birleştirir"""
        if 'original_id' not in multi_label_results.columns:
            raise ValueError("Multi-label sonuçlarında original_id bulunamadı")
        
        logger.info("Multi-label sonuçları birleştiriliyor...")
        
        # Her orijinal ID için kategorileri topla
        grouped_results = []
        
        for original_id, group in multi_label_results.groupby('original_id'):
            categories = []
            category_scores = {}
            
            for _, row in group.iterrows():
                if 'category_name' in row and pd.notna(row['category_name']):
                    category = row['category_name']
                    if category not in categories:
                        categories.append(category)
                        category_scores[category] = row.get('confidence_score', 1.0)
            
            # Sonuçları birleştir
            grouped_results.append({
                'ID': original_id,
                'categories': categories,
                'category_count': len(categories),
                'primary_category': categories[0] if categories else 'Kategorisiz',
                'all_categories': ', '.join(categories),
                'category_scores': category_scores,
                'original_text': group.iloc[0]['original_text']
            })
        
        result_df = pd.DataFrame(grouped_results)
        logger.info(f"Multi-label birleştirme tamamlandı: {len(result_df)} kayıt")
        
        return result_df
    
    def get_preprocessing_stats(self, df: pd.DataFrame) -> Dict:
        """Ön işleme istatistiklerini döner"""
        if 'cleaned_text' not in df.columns:
            raise ValueError("DataFrame ön işlemeden geçirilmemiş")
        
        stats = {
            'total_texts': len(df),
            'avg_text_length': df['text_length'].mean(),
            'avg_word_count': df['word_count'].mean(),
            'avg_sentence_count': df['sentence_count'].mean(),
            'avg_chunk_count': df['chunk_count'].mean(),
            'empty_texts': (df['cleaned_text'].str.len() == 0).sum(),
            'single_word_texts': (df['word_count'] == 1).sum()
        }
        
        return stats
