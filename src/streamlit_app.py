"""
Streamlit Ana Uygulama
Bursa Nilüfer Belediyesi
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List, Optional
import numpy as np
import io
import time
from pathlib import Path
import sys
import os

# src klasörünü path'e ekle
sys.path.append(os.path.dirname(__file__))
from main import VatandasAnalysisPipeline
from utils import SystemMonitor, format_bytes, format_duration


def main():
    """Ana Streamlit uygulaması"""
    st.set_page_config(
        page_title="Vatandaş Talepleri Analiz",
        page_icon="🏛️",
        layout="wide"
    )
    
    # Ana başlık
    st.title("🏛️ Vatandaş Talepleri Analiz Yazılımı")
    st.markdown("**Bursa Nilüfer Belediyesi** - AI Destekli Kategori Analizi")
    
    # Sidebar - Dosya yükleme
    st.sidebar.header("📁 Veri Yükleme")
    
    # Dosya yükleme arayüzü
    uploaded_file = st.file_uploader(
        "Parquet veya CSV dosyası seçin",
        type=['parquet', 'csv'],
        help="Vatandaş talepleri içeren veri dosyasını yükleyin"
    )
    
    # Dataset boyutu seçimi
    st.sidebar.header("⚙️ Ayarlar")
    sample_size = st.sidebar.selectbox(
        "Dataset Boyutu",
        options=[100, 500, 1000, 5000, 10000, "Tümü"],
        index=2,
        help="Analiz edilecek kayıt sayısı"
    )
    
    # Multi-label seçimi
    enable_multi_label = st.sidebar.checkbox(
        "Multi-label Analiz",
        value=False,
        help="Bir talep birden fazla kategoriye atanabilir"
    )
    
    # Cluster sayısı
    n_clusters = st.sidebar.slider(
        "Kategori Sayısı",
        min_value=5,
        max_value=50,
        value=20,
        help="Oluşturulacak kategori sayısı"
    )
    
    # Sistem durumu sidebar'da
    st.sidebar.header("💻 Sistem Durumu")
    monitor = SystemMonitor()
    sys_info = monitor.get_system_info()
    
    st.sidebar.metric("CPU", f"{sys_info['cpu_percent']:.1f}%")
    st.sidebar.metric("RAM", f"{sys_info['memory_percent']:.1f}%")
    
    if sys_info.get('gpu_available'):
        st.sidebar.metric("🎮 GPU", f"{sys_info['gpus'][0]['gpu_percent']}%")
        st.sidebar.metric("🧠 VRAM", f"{sys_info['vram_percent']:.1f}%")
        st.sidebar.metric("🌡️ GPU Temp", f"{sys_info['gpus'][0]['temperature']}°C")
    
    # Ana içerik alanı
    if uploaded_file is not None:
        # Dosya yüklendi, analiz başlat
        if st.button("🚀 Analizi Başlat", type="primary"):
            run_analysis(uploaded_file, sample_size, enable_multi_label, n_clusters)
    else:
        # Demo modu
        st.info("📁 Dosya yükleyin veya demo veri ile test edin")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🧪 Demo Veri ile Test"):
                demo_file = "/media/yapayzeka/depo/cursor projects/vatandas_talep_analizi/data/test_10k_clean.parquet"
                run_analysis(demo_file, sample_size, enable_multi_label, n_clusters)
        
        with col2:
            st.markdown("**Demo veri:** 10k temizlenmiş vatandaş talebi")


def run_analysis(file_path, sample_size, enable_multi_label, n_clusters):
    """Analiz pipeline'ını çalıştırır"""
    
    # Progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # Pipeline hazırla
        status_text.text("🔧 Pipeline hazırlanıyor...")
        progress_bar.progress(10)
        
        pipeline = VatandasAnalysisPipeline()
        config = pipeline._get_default_config()
        
        # Ayarları güncelle
        if sample_size != "Tümü":
            config['data']['sample_size'] = sample_size
        config['clustering']['n_clusters'] = n_clusters
        config['clustering']['use_gpu'] = True
        
        progress_bar.progress(20)
        
        # Pipeline çalıştır
        status_text.text("🚀 Analiz başlatılıyor...")
        
        start_time = time.time()
        results = pipeline.run_pipeline(file_path, enable_multi_label=enable_multi_label)
        end_time = time.time()
        
        progress_bar.progress(100)
        status_text.text("✅ Analiz tamamlandı!")
        
        # Sonuçları göster
        display_results(results, end_time - start_time)
        
    except Exception as e:
        st.error(f"❌ Hata: {e}")
        progress_bar.empty()
        status_text.empty()


def display_results(results: Dict, processing_time: float):
    """Analiz sonuçlarını görüntüler"""
    
    st.success(f"✅ Analiz tamamlandı! ({processing_time:.2f} saniye)")
    
    # Ana metrikler
    col1, col2, col3, col4 = st.columns(4)
    
    final_df = results['final_df']
    
    with col1:
        st.metric("📊 Toplam Kayıt", len(final_df))
    
    with col2:
        if 'category_name' in final_df.columns:
            st.metric("🏷️ Kategori Sayısı", final_df['category_name'].nunique())
    
    with col3:
        if 'category_count' in final_df.columns:
            avg_categories = final_df['category_count'].mean()
            st.metric("📈 Ort. Kategori/Kayıt", f"{avg_categories:.2f}")
    
    with col4:
        if 'category_count' in final_df.columns:
            multi_label_count = len(final_df[final_df['category_count'] > 1])
            st.metric("🎯 Multi-label Kayıt", multi_label_count)
    
    # Tabs for different views
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Kategoriler", "📈 Grafikler", "🔍 Arama", "📋 Ham Veri"])
    
    with tab1:
        if 'category_name' in final_df.columns:
            # Kategori dağılımı
            category_counts = final_df['category_name'].value_counts()
            
            st.subheader("🏷️ Kategori Dağılımı")
            for i, (category, count) in enumerate(category_counts.head(10).items()):
                st.write(f"{i+1}. **{category}**: {count} talep")
    
    with tab2:
        # Grafikler
        if 'category_name' in final_df.columns:
            category_counts = final_df['category_name'].value_counts().head(10)
            
            # Bar chart
            fig_bar = px.bar(
                x=category_counts.values,
                y=category_counts.index,
                orientation='h',
                title="En Sık Kategoriler",
                labels={'x': 'Talep Sayısı', 'y': 'Kategori'}
            )
            fig_bar.update_layout(height=400)
            st.plotly_chart(fig_bar, use_container_width=True)
            
            # Pie chart
            fig_pie = px.pie(
                values=category_counts.values,
                names=category_counts.index,
                title="Kategori Oranları"
            )
            st.plotly_chart(fig_pie, use_container_width=True)
    
    with tab3:
        # Arama arayüzü
        st.subheader("🔍 Sonuçlarda Arama")
        search_term = st.text_input("Arama terimi girin:")
        
        if search_term:
            # Arama yap
            search_columns = ['ACIKLAMA', 'category_name'] if 'category_name' in final_df.columns else ['ACIKLAMA']
            mask = final_df[search_columns].astype(str).apply(
                lambda x: x.str.contains(search_term, case=False, na=False)
            ).any(axis=1)
            
            filtered_df = final_df[mask]
            st.write(f"📊 {len(filtered_df)} sonuç bulundu")
            st.dataframe(filtered_df.head(20))
        else:
            st.dataframe(final_df.head(20))
    
    with tab4:
        # Ham veri
        st.subheader("📋 Ham Analiz Sonuçları")
        st.dataframe(final_df)
        
        # Export butonu
        if st.button("📥 Sonuçları İndir (CSV)"):
            csv = final_df.to_csv(index=False)
            st.download_button(
                label="💾 CSV İndir",
                data=csv,
                file_name=f"analiz_sonuclari_{int(time.time())}.csv",
                mime="text/csv"
            )


if __name__ == "__main__":
    main()