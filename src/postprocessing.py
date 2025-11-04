"""
Post-processing modülü - Kategori kalitesini artırmak için
"""

import logging
from typing import Dict, List, Tuple
from collections import Counter
import re

logger = logging.getLogger(__name__)

class CategoryPostProcessor:
    """Kategori kalitesini artırmak için post-processing işlemleri"""
    
    def __init__(self):
        self.meaningless_patterns = [
            'sayın olarak', 'caddesi mahallesi', 'nilüfer olarak', 'üçevler bursa',
            'asfalt 2020', 'talebi letti', 'olarak lütfen', 'bulunan ederim',
            'işlem belediye', 'adresi gereği', 'mahallesi yeni', 'bariş talebi',
            'talebi sultan', 'bursa inşaat', 'kulvar havuz', 'gümüştepe 5106',
            'apartman apartmanın', 'çali talebi', 'barbaros talebi', 'konak talep'
        ]
        
        self.general_patterns = [
            'sorunu', 'sorun', 'talebi', 'talepler', 'işlemi', 'işlemler',
            'problem', 'problemler', 'şikayet', 'şikayetler'
        ]
        
        self.category_groups = {
            'Sokak sorunu': ['Sokak Temizliği', 'Sokak Asfaltı', 'Sokak Tadilatı', 'Sokak Düzeni'],
            'Çöp sorunu': ['Çöp toplama talebi', 'Çöp Alınması Talebi', 'Çöp Toplama Sorunları', 'Çöp Alınmama Sorunu'],
            'Park sorunu': ['Park Sorunları', 'Park bakım eksikliği', 'Park Alanı Düzenlemesi'],
            'Atık sorunu': ['Atık Alınması Talebi', 'Atık kaldırma', 'Atık Temizliği', 'Atıkların Alınması'],
            'Konteyner sorunu': ['Çöp konteyneri sorunu', 'Konteyner ve Atık', 'Konteyner Atık Temizliği']
        }
    
    def is_meaningless_category(self, category: str) -> bool:
        """Anlamsız kategorileri tespit eder"""
        category_lower = category.lower()
        return any(pattern in category_lower for pattern in self.meaningless_patterns)
    
    def is_general_category(self, category: str) -> bool:
        """Genel kategorileri tespit eder"""
        category_lower = category.lower()
        return any(pattern in category_lower for pattern in self.general_patterns)
    
    def is_single_word_category(self, category: str) -> bool:
        """Tek kelimelik kategorileri tespit eder"""
        words = category.split()
        return len(words) == 1
    
    def categorize_quality(self, categories: List[str]) -> Dict[str, List[str]]:
        """Kategorileri kaliteye göre sınıflandırır"""
        specific_categories = []
        general_categories = []
        single_word_categories = []
        meaningless_categories = []
        
        for category in categories:
            if self.is_meaningless_category(category):
                meaningless_categories.append(category)
            elif self.is_single_word_category(category):
                single_word_categories.append(category)
            elif self.is_general_category(category):
                general_categories.append(category)
            else:
                specific_categories.append(category)
        
        return {
            'specific_categories': specific_categories,
            'general_categories': general_categories,
            'single_word_categories': single_word_categories,
            'meaningless_categories': meaningless_categories
        }
    
    def merge_similar_categories(self, categories: List[str]) -> Dict[str, str]:
        """Benzer kategorileri birleştirir"""
        merged_map = {}
        
        for category in categories:
            # Hangi gruba ait olduğunu kontrol et
            for group_name, patterns in self.category_groups.items():
                if any(pattern.lower() in category.lower() for pattern in patterns):
                    merged_map[category] = group_name
                    logger.info(f"Kategori birleştirildi: '{category}' → '{group_name}'")
                    break
            else:
                # Grup bulunamadı, orijinal kategoriyi koru
                merged_map[category] = category
        
        return merged_map
    
    def refine_general_categories(self, categories: List[str]) -> Dict[str, str]:
        """Genel kategorileri daha spesifik hale getirir"""
        refined_map = {}
        
        for category in categories:
            if self.is_general_category(category):
                # Genel kategoriyi daha spesifik hale getir
                refined_category = self._make_specific(category)
                refined_map[category] = refined_category
                logger.info(f"Genel kategori iyileştirildi: '{category}' → '{refined_category}'")
            else:
                refined_map[category] = category
        
        return refined_map
    
    def _make_specific(self, general_category: str) -> str:
        """Genel kategoriyi daha spesifik hale getirir"""
        # Basit dönüşümler
        replacements = {
            'Sokak sorunu': 'Sokak Temizliği',
            'Park Sorunları': 'Park Bakımı',
            'Çöp sorunu': 'Çöp Toplama',
            'Atık sorunu': 'Atık Temizliği',
            'Konteyner sorunu': 'Konteyner Bakımı'
        }
        
        return replacements.get(general_category, general_category)
    
    def generate_quality_report(self, categories: List[str]) -> Dict:
        """Kategori kalitesi raporu oluşturur"""
        quality_analysis = self.categorize_quality(categories)
        
        total_categories = len(categories)
        specific_count = len(quality_analysis['specific_categories'])
        general_count = len(quality_analysis['general_categories'])
        single_word_count = len(quality_analysis['single_word_categories'])
        meaningless_count = len(quality_analysis['meaningless_categories'])
        
        success_rate = (specific_count / total_categories) * 100 if total_categories > 0 else 0
        
        return {
            'total_categories': total_categories,
            'specific_categories': specific_count,
            'general_categories': general_count,
            'single_word_categories': single_word_count,
            'meaningless_categories': meaningless_count,
            'success_rate': success_rate,
            'quality_breakdown': quality_analysis
        }
    
    def process_categories(self, categories: List[str]) -> Tuple[List[str], Dict]:
        """Kategorileri işler ve iyileştirir"""
        logger.info(f"Post-processing başlatılıyor: {len(categories)} kategori")
        
        # 1. Anlamsız kategorileri filtrele
        meaningful_categories = [cat for cat in categories if not self.is_meaningless_category(cat)]
        filtered_count = len(categories) - len(meaningless_categories)
        
        # 2. Benzer kategorileri birleştir
        merged_map = self.merge_similar_categories(meaningful_categories)
        merged_categories = list(merged_map.values())
        
        # 3. Genel kategorileri iyileştir
        refined_map = self.refine_general_categories(merged_categories)
        final_categories = list(refined_map.values())
        
        # 4. Kalite raporu oluştur
        quality_report = self.generate_quality_report(final_categories)
        
        logger.info(f"Post-processing tamamlandı:")
        logger.info(f"  - Başlangıç: {len(categories)} kategori")
        logger.info(f"  - Anlamsız filtrelendi: {len(categories) - len(meaningful_categories)}")
        logger.info(f"  - Birleştirildi: {len(meaningful_categories) - len(merged_categories)}")
        logger.info(f"  - İyileştirildi: {len(merged_categories) - len(final_categories)}")
        logger.info(f"  - Final: {len(final_categories)} kategori")
        logger.info(f"  - Başarı oranı: {quality_report['success_rate']:.1f}%")
        
        return final_categories, quality_report
