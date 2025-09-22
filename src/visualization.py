"""
Görselleştirme modülü - Streamlit arayüzü, grafikler
Bursa Nilüfer Belediyesi
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List, Optional, Tuple
import numpy as np
import io
from collections import Counter
from utils import SystemMonitor, format_bytes


class ResultVisualizer:
    """Sonuç görselleştirme sınıfı"""
    
    def __init__(self):
        self.results_data = None
    
    def create_category_table(self, category_data: pd.DataFrame, 
                            searchable: bool = True, 
                            max_rows: int = 100) -> None:
        """Kategori tablosu oluşturur"""
        if category_data.empty:
            st.warning("Gösterilecek kategori verisi bulunamadı")
            return
        
        # Arama kutusu
        if searchable:
            search_term = st.text_input("🔍 Kategorilerde ara:")
            if search_term:
                mask = category_data.astype(str).apply(
                    lambda x: x.str.contains(search_term, case=False, na=False)
                ).any(axis=1)
                category_data = category_data[mask]
        
        # Sayfalama
        total_rows = len(category_data)
        if total_rows > max_rows:
            st.info(f"Toplam {total_rows} kategori, ilk {max_rows} gösteriliyor")
            category_data = category_data.head(max_rows)
        
        # Tablo göster
        st.dataframe(category_data, use_container_width=True)
        
        return category_data
    
    def create_bar_chart(self, category_counts: Dict, title: str = "Kategori Dağılımı") -> go.Figure:
        """Bar chart oluşturur"""
        if not category_counts:
            st.warning("Grafik için veri bulunamadı")
            return None
        
        # En çok 15 kategori göster
        items = list(category_counts.items())[:15]
        categories, counts = zip(*items) if items else ([], [])
        
        fig = px.bar(
            x=list(categories),
            y=list(counts),
            title=title,
            labels={'x': 'Kategori', 'y': 'Sayı'}
        )
        
        fig.update_layout(
            xaxis_tickangle=-45,
            height=500
        )
        
        return fig
    
    def create_pie_chart(self, category_counts: Dict, title: str = "Kategori Oranları") -> go.Figure:
        """Pie chart oluşturur"""
        if not category_counts:
            return None
        
        # En çok 10 kategori, geri kalanı "Diğer"
        items = list(category_counts.items())
        if len(items) > 10:
            top_items = items[:10]
            other_count = sum(count for _, count in items[10:])
            top_items.append(("Diğer", other_count))
            items = top_items
        
        categories, counts = zip(*items) if items else ([], [])
        
        fig = px.pie(
            values=list(counts),
            names=list(categories),
            title=title
        )
        
        return fig
    
    def create_word_cloud_data(self, texts: List[str], max_words: int = 50) -> Dict[str, int]:
        """Word cloud için kelime frekansları hesaplar"""
        if not texts:
            return {}
        
        # Tüm metinleri birleştir
        all_text = " ".join(texts).lower()
        words = all_text.split()
        
        # Stop words filtrele
        stop_words = {'bir', 'bu', 'da', 'de', 've', 'ki', 'mi', 'mu', 'mü', 'ile', 'için', 'var', 'yok'}
        filtered_words = [word for word in words if len(word) > 2 and word not in stop_words]
        
        # Frekans hesapla
        word_counts = Counter(filtered_words)
        
        return dict(word_counts.most_common(max_words))
    
    def show_progress_bar(self, progress: float, status_text: str, 
                         container=None) -> Tuple[st.progress, st.empty]:
        """Progress bar gösterir"""
        if container:
            progress_bar = container.progress(progress)
            status = container.empty()
        else:
            progress_bar = st.progress(progress)
            status = st.empty()
        
        status.text(status_text)
        return progress_bar, status
    
    def show_system_metrics(self, container=None) -> None:
        """Sistem metrikleri gösterir"""
        sys_info = SystemMonitor.get_system_info()
        
        if container:
            col1, col2, col3 = container.columns(3)
        else:
            col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "💻 CPU",
                f"{sys_info['cpu_percent']:.1f}%",
                delta=None
            )
        
        with col2:
            st.metric(
                "🧠 RAM", 
                f"{sys_info['memory_percent']:.1f}%",
                delta=None
            )
        
        with col3:
            st.metric(
                "💾 Kullanılan RAM",
                format_bytes(sys_info['memory_used']),
                delta=None
            )
        
        # GPU/VRAM bilgileri (varsa)
        if sys_info.get('gpu_available'):
            st.subheader("🎮 GPU Durumu")
            gpu_col1, gpu_col2, gpu_col3, gpu_col4 = st.columns(4)
            
            with gpu_col1:
                st.metric(
                    "🎯 GPU",
                    f"{sys_info['gpus'][0]['gpu_percent']:.1f}%",
                    delta=None
                )
            
            with gpu_col2:
                st.metric(
                    "🧠 VRAM",
                    f"{sys_info['vram_percent']:.1f}%",
                    delta=None
                )
            
            with gpu_col3:
                st.metric(
                    "💾 VRAM Kullanılan",
                    format_bytes(sys_info['vram_used']),
                    delta=None
                )
            
            with gpu_col4:
                st.metric(
                    "🌡️ GPU Sıcaklık",
                    f"{sys_info['gpus'][0]['temperature']}°C",
                    delta=None
                )
    
    def create_search_interface(self, data: pd.DataFrame, 
                              text_column: str = 'ACIKLAMA') -> pd.DataFrame:
        """Arama arayüzü oluşturur"""
        st.subheader("🔍 Metin Arama")
        
        # Arama kutusu
        search_query = st.text_input(
            "Aranacak kelime veya ifade:",
            placeholder="Örn: sokak, çukur, aydınlatma"
        )
        
        if not search_query:
            return data
        
        # Arama yap
        if text_column in data.columns:
            mask = data[text_column].str.contains(search_query, case=False, na=False)
            filtered_data = data[mask]
            
            st.info(f"🎯 '{search_query}' için {len(filtered_data)} sonuç bulundu")
            return filtered_data
        else:
            st.error(f"Arama sütunu bulunamadı: {text_column}")
            return data
    
    def export_results(self, data: pd.DataFrame, format: str = "csv", 
                      filename: str = "analiz_sonuclari") -> None:
        """Sonuçları export eder"""
        if data.empty:
            st.warning("Export edilecek veri bulunamadı")
            return
        
        try:
            if format.lower() == "csv":
                csv = data.to_csv(index=False)
                st.download_button(
                    label="📥 CSV İndir",
                    data=csv,
                    file_name=f"{filename}.csv",
                    mime="text/csv"
                )
            
            elif format.lower() == "excel":
                buffer = io.BytesIO()
                with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                    data.to_excel(writer, sheet_name='Sonuçlar', index=False)
                
                st.download_button(
                    label="📥 Excel İndir",
                    data=buffer.getvalue(),
                    file_name=f"{filename}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
            
            elif format.lower() == "json":
                json_str = data.to_json(orient='records', force_ascii=False, indent=2)
                st.download_button(
                    label="📥 JSON İndir",
                    data=json_str,
                    file_name=f"{filename}.json",
                    mime="application/json"
                )
            
            else:
                st.error(f"Desteklenmeyen format: {format}")
                
        except Exception as e:
            st.error(f"Export hatası: {e}")
    
    def create_multi_label_summary(self, multi_label_stats: Dict) -> None:
        """Multi-label özet gösterir"""
        st.subheader("🏷️ Multi-label Analiz Özeti")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(
                "Orijinal Kayıt",
                f"{multi_label_stats['original_records']}"
            )
            st.metric(
                "Toplam Öbek",
                f"{multi_label_stats['total_chunks']}"
            )
        
        with col2:
            st.metric(
                "Çoklu Kategorili Kayıt",
                f"{multi_label_stats['multi_category_records']}"
            )
            st.metric(
                "Ort. Kategori/Kayıt",
                f"{multi_label_stats['avg_categories_per_record']:.1f}"
            )
        
        # Çoklu kategori oranı
        multi_ratio = (multi_label_stats['multi_category_records'] / 
                      multi_label_stats['original_records']) * 100
        
        st.info(f"📊 Kayıtların %{multi_ratio:.1f}'i birden fazla kategoriye sahip")
    
    def create_category_distribution_chart(self, results: Dict, 
                                         chart_type: str = "bar") -> None:
        """Kategori dağılım grafiği"""
        if 'category_labels' not in results:
            st.warning("Kategori verisi bulunamadı")
            return
        
        # Kategori sayılarını hazırla
        categories = []
        sizes = []
        
        for info in results['category_labels'].values():
            categories.append(info['label'])
            sizes.append(info['size'])
        
        if not categories:
            st.warning("Kategori verisi boş")
            return
        
        if chart_type == "bar":
            fig = px.bar(
                x=categories,
                y=sizes,
                title="Kategori Dağılımı",
                labels={'x': 'Kategori', 'y': 'Öğe Sayısı'}
            )
            fig.update_layout(xaxis_tickangle=-45)
            
        elif chart_type == "pie":
            fig = px.pie(
                values=sizes,
                names=categories,
                title="Kategori Oranları"
            )
        
        else:
            st.error(f"Desteklenmeyen grafik tipi: {chart_type}")
            return
        
        st.plotly_chart(fig, use_container_width=True)
    
    def create_system_monitoring_dashboard(self) -> None:
        """Sistem izleme dashboard'u"""
        st.subheader("🖥️ Sistem Durumu")
        
        # Sistem bilgilerini al
        sys_info = SystemMonitor.get_system_info()
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            # CPU gauge
            fig_cpu = go.Figure(go.Indicator(
                mode="gauge+number",
                value=sys_info['cpu_percent'],
                title={'text': "CPU (%)"},
                domain={'x': [0, 1], 'y': [0, 1]},
                gauge={
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgray"},
                        {'range': [50, 80], 'color': "yellow"},
                        {'range': [80, 100], 'color': "red"}
                    ]
                }
            ))
            fig_cpu.update_layout(height=200)
            st.plotly_chart(fig_cpu, use_container_width=True)
        
        with col2:
            # RAM gauge
            fig_ram = go.Figure(go.Indicator(
                mode="gauge+number",
                value=sys_info['memory_percent'],
                title={'text': "RAM (%)"},
                domain={'x': [0, 1], 'y': [0, 1]},
                gauge={
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkgreen"},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgray"},
                        {'range': [50, 80], 'color': "yellow"},
                        {'range': [80, 100], 'color': "red"}
                    ]
                }
            ))
            fig_ram.update_layout(height=200)
            st.plotly_chart(fig_ram, use_container_width=True)
        
        with col3:
            st.metric("💾 Toplam RAM", format_bytes(sys_info['memory_total']))
            st.metric("🆓 Boş RAM", format_bytes(sys_info['memory_available']))
        
        with col4:
            st.metric("⚡ CPU Çekirdek", f"{sys_info['cpu_count']}")
            st.metric("💿 Toplam Disk", format_bytes(sys_info['disk_total']))
            
            # GPU bilgileri (varsa)
            if sys_info.get('gpu_available'):
                st.metric("🎮 GPU", sys_info['gpus'][0]['name'][:20] + "...")
                st.metric("🧠 Toplam VRAM", format_bytes(sys_info['vram_total']))
    
    def create_analysis_summary(self, results: Dict, config: Dict) -> None:
        """Analiz özeti gösterir"""
        st.subheader("📋 Analiz Özeti")
        
        # Temel bilgiler
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Veri Bilgileri:**")
            st.write(f"- Toplam kayıt: {results['data_info']['total_rows']}")
            st.write(f"- Sütunlar: {', '.join(results['data_info']['columns'])}")
            
            if 'preprocessing_stats' in results:
                stats = results['preprocessing_stats']
                st.write(f"- Ortalama kelime sayısı: {stats['avg_word_count']:.1f}")
                st.write(f"- Ortalama cümle sayısı: {stats['avg_sentence_count']:.1f}")
        
        with col2:
            st.write("**Model Bilgileri:**")
            if 'embedding_info' in results:
                emb_info = results['embedding_info']
                st.write(f"- Embedding modeli: {emb_info['model_type']}")
                st.write(f"- Embedding boyutu: {emb_info['embedding_dim']}")
            
            if config['data']['enable_multi_label']:
                st.write("- **Multi-label modu aktif**")
            else:
                st.write("- Standart clustering modu")
    
    def show_category_examples(self, results: Dict, max_examples: int = 3) -> None:
        """Kategori örnekleri gösterir"""
        if 'category_labels' not in results:
            return
        
        st.subheader("📝 Kategori Örnekleri")
        
        # Kategori seçimi
        categories = list(results['category_labels'].keys())
        
        if not categories:
            st.warning("Kategori bulunamadı")
            return
        
        selected_category = st.selectbox(
            "Kategori seçin:",
            categories,
            format_func=lambda x: f"{results['category_labels'][x]['label']} ({results['category_labels'][x]['size']} öğe)"
        )
        
        if selected_category is not None:
            info = results['category_labels'][selected_category]
            
            # Kategori bilgileri
            st.write(f"**🏷️ Kategori:** {info['label']}")
            st.write(f"**📊 Öğe sayısı:** {info['size']}")
            st.write(f"**📝 Açıklama:** {info['summary']}")
            
            # Örnek metinler
            st.write("**📋 Örnek metinler:**")
            for i, text in enumerate(info['sample_original_texts'][:max_examples], 1):
                st.write(f"{i}. {text}")
    
    def create_interactive_filters(self, data: pd.DataFrame) -> pd.DataFrame:
        """Interaktif filtreler oluşturur"""
        st.subheader("🎛️ Filtreler")
        
        filtered_data = data.copy()
        
        # Kategori sayısı filtresi (multi-label için)
        if 'category_count' in data.columns:
            min_categories, max_categories = st.slider(
                "Kategori sayısı aralığı",
                min_value=int(data['category_count'].min()),
                max_value=int(data['category_count'].max()),
                value=(int(data['category_count'].min()), int(data['category_count'].max()))
            )
            
            filtered_data = filtered_data[
                (filtered_data['category_count'] >= min_categories) &
                (filtered_data['category_count'] <= max_categories)
            ]
        
        # Metin uzunluğu filtresi
        if 'original_text' in data.columns:
            text_lengths = data['original_text'].str.len()
        elif 'ACIKLAMA' in data.columns:
            text_lengths = data['ACIKLAMA'].str.len()
        else:
            return filtered_data
        
        min_length, max_length = st.slider(
            "Metin uzunluğu (karakter)",
            min_value=int(text_lengths.min()),
            max_value=int(text_lengths.max()),
            value=(int(text_lengths.min()), int(text_lengths.max()))
        )
        
        if 'original_text' in filtered_data.columns:
            filtered_data = filtered_data[
                (filtered_data['original_text'].str.len() >= min_length) &
                (filtered_data['original_text'].str.len() <= max_length)
            ]
        
        st.info(f"Filtre sonucu: {len(filtered_data)}/{len(data)} kayıt")
        
        return filtered_data
    
    def create_statistics_panel(self, results: Dict, config: Dict) -> None:
        """İstatistik paneli"""
        st.subheader("📊 Detaylı İstatistikler")
        
        # Tab'lar
        tab1, tab2, tab3 = st.tabs(["Genel", "Clustering", "Preprocessing"])
        
        with tab1:
            # Genel istatistikler
            if 'data_info' in results:
                st.json(results['data_info'])
        
        with tab2:
            # Clustering istatistikleri
            if config['data']['enable_multi_label'] and 'multi_label_stats' in results:
                st.json(results['multi_label_stats'])
            elif 'cluster_stats' in results:
                st.json(results['cluster_stats'])
        
        with tab3:
            # Preprocessing istatistikleri
            if 'preprocessing_stats' in results:
                st.json(results['preprocessing_stats'])


# Module level wrapper functions for backward compatibility
def create_category_table(category_data: pd.DataFrame, search_term: str = "", 
                         show_samples: bool = True, container=None) -> None:
    """Kategori tablosu oluşturur"""
    visualizer = ResultVisualizer()
    return visualizer.create_category_table(category_data, search_term, show_samples, container)

def create_bar_chart(category_counts: Dict, title: str = "Kategori Dağılımı") -> go.Figure:
    """Bar chart oluşturur"""
    visualizer = ResultVisualizer()
    return visualizer.create_bar_chart(category_counts, title)

def create_pie_chart(category_counts: Dict, title: str = "Kategori Oranları") -> go.Figure:
    """Pie chart oluşturur"""
    visualizer = ResultVisualizer()
    return visualizer.create_pie_chart(category_counts, title)

def show_progress_bar(current: int, total: int, message: str = "", 
                     container=None):
    """İlerleme çubuğu gösterir"""
    visualizer = ResultVisualizer()
    return visualizer.show_progress_bar(current, total, message, container)

def show_system_metrics(container=None) -> None:
    """Sistem metriklerini gösterir"""
    visualizer = ResultVisualizer()
    return visualizer.show_system_metrics(container)

def create_search_interface(data: pd.DataFrame, search_columns: List[str], 
                           container=None) -> pd.DataFrame:
    """Arama arayüzü oluşturur"""
    visualizer = ResultVisualizer()
    return visualizer.create_search_interface(data, search_columns, container)

def export_results(data: pd.DataFrame, filename: str = "results", 
                  formats: List[str] = ["csv", "xlsx"], container=None) -> None:
    """Sonuçları export eder"""
    visualizer = ResultVisualizer()
    return visualizer.export_results(data, filename, formats, container)
