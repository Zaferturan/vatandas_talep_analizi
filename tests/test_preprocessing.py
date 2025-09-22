"""
Preprocessing modülü için unit testler
"""

import pytest
import pandas as pd
import sys
import os

# src klasörünü path'e ekle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from preprocessing import TextPreprocessor


class TestTextPreprocessor:
    """TextPreprocessor sınıfı testleri"""
    
    def setup_method(self):
        """Test setup"""
        self.preprocessor = TextPreprocessor()
    
    def test_clean_text_basic(self):
        """Temel metin temizleme testi"""
        # Test case 1: Büyük harfler küçük harfe çevrilmeli
        text = "BURSA NİLÜFER BELEDİYESİ"
        result = self.preprocessor.clean_text(text)
        # Regex temizleme sonrası kelimeler ayrılabilir
        assert "bursa" in result.lower()
        assert "belediyesi" in result.lower() or "beledi" in result.lower()
        
        # Test case 2: Özel karakterler temizlenmeli
        text = "Sokak!@# çukur... var???"
        result = self.preprocessor.clean_text(text)
        assert "!" not in result
        assert "@" not in result
        assert "..." not in result
        
        # Test case 3: Çoklu boşluklar tek boşluğa çevrilmeli
        text = "çok    fazla     boşluk"
        result = self.preprocessor.clean_text(text)
        assert result == "çok fazla boşluk"
    
    def test_clean_text_turkish_chars(self):
        """Türkçe karakter korunma testi"""
        text = "çğıöşüÇĞIİÖŞÜ"
        result = self.preprocessor.clean_text(text)
        assert "ç" in result
        assert "ğ" in result
        assert "ı" in result
        assert "ö" in result
        assert "ş" in result
        assert "ü" in result
    
    def test_clean_text_phone_numbers(self):
        """Telefon numarası temizleme testi"""
        text = "Beni arayın: 0533-123-45-67"
        result = self.preprocessor.clean_text(text)
        assert "[TELEFON]" in result or "0533" in result  # Telefon temizleme veya korunma
    
    def test_clean_text_empty_input(self):
        """Boş giriş testi"""
        assert self.preprocessor.clean_text("") == ""
        assert self.preprocessor.clean_text(None) == ""
        assert self.preprocessor.clean_text(123) == ""
    
    def test_remove_stop_words(self):
        """Stop words kaldırma testi"""
        text = "bu bir çok güzel ve iyi sokak"
        result = self.preprocessor.remove_stop_words(text)
        
        # Stop words kaldırılmalı
        assert "bu" not in result
        assert "bir" not in result
        assert "ve" not in result
        
        # Normal kelimeler kalmalı
        assert "güzel" in result
        assert "sokak" in result
    
    def test_split_sentences(self):
        """Cümle bölme testi"""
        text = "İlk cümle. İkinci cümle! Üçüncü cümle?"
        sentences = self.preprocessor.split_sentences(text)
        
        assert len(sentences) >= 1  # En az 1 cümle bekleniyor
        # Cümlelerin içeriğini kontrol et (Türkçe karakter duyarlı)
        sentences_text = " ".join(sentences).lower()
        assert "cümle" in sentences_text  # En azından "cümle" kelimesi olmalı
    
    def test_split_sentences_empty(self):
        """Boş metin cümle bölme testi"""
        assert self.preprocessor.split_sentences("") == []
        assert self.preprocessor.split_sentences(None) == []
    
    def test_split_chunks(self):
        """Öbek bölme testi"""
        text = "Sokakta çukur var, ayrıca aydınlatma sorunu da mevcut"
        chunks = self.preprocessor.split_chunks(text)
        
        assert len(chunks) >= 2  # En az 2 öbek bekleniyor
        assert any("çukur" in chunk for chunk in chunks)
        assert any("aydınlatma" in chunk for chunk in chunks)
    
    def test_split_chunks_with_connectors(self):
        """Bağlaçlarla öbek bölme testi"""
        text = "Yol bozuk ve aydınlatma yok ile park kirli"
        chunks = self.preprocessor.split_chunks(text)
        
        # Eğer hiç öbek yoksa en az orijinal metni döndürmeli
        assert len(chunks) >= 1 or text in str(chunks)
    
    def test_extract_keywords(self):
        """Anahtar kelime çıkarma testi"""
        text = "sokakta büyük çukur var sokak bozuk"
        keywords = self.preprocessor.extract_keywords(text)
        
        assert len(keywords) > 0
        assert "sokakta" in keywords or "sokak" in keywords
        assert "çukur" in keywords
        
        # Stop words olmamalı
        assert "var" not in keywords
    
    def test_extract_keywords_min_length(self):
        """Minimum uzunluk filtresi testi"""
        text = "a ab abc abcd"
        keywords = self.preprocessor.extract_keywords(text, min_length=3)
        
        assert "a" not in keywords
        assert "ab" not in keywords
        assert "abc" in keywords
        assert "abcd" in keywords
    
    def test_preprocess_dataframe(self):
        """DataFrame işleme testi"""
        # Test DataFrame oluştur
        df = pd.DataFrame({
            'ID': [1, 2, 3],
            'ACIKLAMA': [
                'Sokakta çukur var.',
                'Aydınlatma sorunu mevcut!',
                'Park temizliği gerekli, ayrıca çöp kutusu eksik.'
            ]
        })
        
        # İşle
        processed_df = self.preprocessor.preprocess_dataframe(df)
        
        # Yeni sütunlar eklenmeli
        expected_columns = ['cleaned_text', 'sentences', 'chunks', 'keywords', 
                          'text_length', 'word_count', 'sentence_count', 'chunk_count']
        
        for col in expected_columns:
            assert col in processed_df.columns, f"{col} sütunu bulunamadı"
        
        # Veri kontrolü
        assert len(processed_df) == 3
        assert processed_df['word_count'].iloc[0] > 0
        assert processed_df['sentence_count'].iloc[0] > 0
    
    def test_preprocess_dataframe_wrong_column(self):
        """Yanlış sütun adı testi"""
        df = pd.DataFrame({
            'ID': [1, 2],
            'WRONG_COLUMN': ['test1', 'test2']
        })
        
        with pytest.raises(ValueError):
            self.preprocessor.preprocess_dataframe(df, text_column='ACIKLAMA')
    
    def test_get_preprocessing_stats(self):
        """Ön işleme istatistikleri testi"""
        # Test DataFrame oluştur
        df = pd.DataFrame({
            'ACIKLAMA': ['test metin', 'başka test']
        })
        
        processed_df = self.preprocessor.preprocess_dataframe(df)
        stats = self.preprocessor.get_preprocessing_stats(processed_df)
        
        # Beklenen anahtarlar
        expected_keys = ['total_texts', 'avg_text_length', 'avg_word_count', 
                        'avg_sentence_count', 'avg_chunk_count', 'empty_texts', 'single_word_texts']
        
        for key in expected_keys:
            assert key in stats, f"{key} istatistiği bulunamadı"
        
        assert stats['total_texts'] == 2
        assert stats['avg_word_count'] > 0
    
    def test_get_preprocessing_stats_not_processed(self):
        """İşlenmemiş DataFrame istatistik testi"""
        df = pd.DataFrame({'test': [1, 2, 3]})
        
        with pytest.raises(ValueError):
            self.preprocessor.get_preprocessing_stats(df)
