import pandas as pd
import numpy as np
import requests
import time
import json
import subprocess
from pathlib import Path
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import faiss
import argparse

# HYBRID PROMPT
HYBRID_PROMPT = """Aşağıdaki vatandaş taleplerini oku. 

🎯 GÖREV: Bu taleplerde KAÇ FARKLI sorun var? Her farklı sorun için AYRI kategori yaz!

ÖNEMLİ KURALLAR:
1. EN AZ 3, EN FAZLA 10 farklı kategori üret
2. Her kategori VATANDAŞ DİLİNDE olmalı (5-8 kelime)
3. Farklı sorunları AYIRMA! Hepsini tek kategoriye koyma!
4. Spesifik ol! "Genel sorunlar" yazma!

🚫 YASAK KELİMELER:
talep, talebi, rica, istek, başvuru, şikayet, müracaat,
gerekmektedir, gerekiyor, kategori, vatandaş, sorun, problem

✅ İYİ ÖRNEKLER:
DOĞRU ✅:
- "Çöpler toplanmıyor"
- "Kaldırım bozuk"
- "Başıboş köpekler saldırıyor"
- "Budama atıkları alınmalı"

YANLIŞ ❌:
- "Genel şikayetler" (çok genel!)
- "Sokak sorunları" (çok geniş!)
- "Çeşitli talepler" (anlamsız!)

VATANDAŞ TALEPLERİ:
{samples}

SADECE JSON FORMATINDA CEVAP VER (EN AZ 3 KATEGORİ):
{{"categories": ["kategori1", "kategori2", "kategori3", ...]}}
"""

class HybridTester:
    def __init__(self, test_size=100, n_clusters=50, random_state=42):
        self.test_size = test_size
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.embedding_model = None
        
    def get_available_models(self) -> list:
        """Ollama'daki tüm modelleri listele (embed hariç)"""
        try:
            result = subprocess.run(
                ['ollama', 'list'],
                capture_output=True,
                text=True
            )
            
            lines = result.stdout.strip().split('\n')[1:]
            models = []
            
            for line in lines:
                if line.strip():
                    model_name = line.split()[0]
                    # Embed modelleri hariç tut
                    if 'embed' not in model_name.lower():
                        models.append(model_name)
            
            print(f"✅ {len(models)} model bulundu (embed hariç):")
            for model in models:
                print(f"  - {model}")
            
            return models
            
        except Exception as e:
            print(f"❌ Hata: {e}")
            return []
    
    def load_test_data(self, parquet_path: str) -> pd.DataFrame:
        """Parquet'ten rastgele 500 kayıt"""
        print(f"\n📂 Veri yükleniyor: {parquet_path}")
        
        df = pd.read_parquet(parquet_path)
        df = df.dropna(subset=['ACIKLAMA'])
        df = df[df['ACIKLAMA'].str.len() > 10]
        
        test_df = df.sample(n=self.test_size, random_state=self.random_state)
        test_df = test_df.reset_index(drop=True)
        
        print(f"✅ {len(test_df)} rastgele kayıt seçildi")
        return test_df
    
    def create_embeddings(self, texts: list) -> np.ndarray:
        """GPU ile embedding oluştur"""
        if self.embedding_model is None:
            print("🔧 Embedding model yükleniyor (GPU)...")
            self.embedding_model = SentenceTransformer(
                'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
                device='cuda'  # GPU kullan
            )
        
        embeddings = self.embedding_model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        return embeddings
    
    def cluster_with_faiss(self, embeddings: np.ndarray) -> np.ndarray:
        """FAISS ile CPU clustering (GPU hatası nedeniyle)"""
        print(f"🔧 FAISS clustering ({self.n_clusters} cluster, CPU)...")
        
        dimension = embeddings.shape[1]
        
        # CPU index oluştur (GPU hatası nedeniyle)
        kmeans = faiss.Kmeans(
            dimension,
            self.n_clusters,
            niter=20,
            verbose=False,
            gpu=False  # CPU kullan
        )
        
        # Clustering
        kmeans.train(embeddings.astype(np.float32))
        
        # Cluster atamaları
        _, cluster_labels = kmeans.index.search(embeddings.astype(np.float32), 1)
        
        return cluster_labels.flatten()
    
    def call_ollama(self, prompt: str, model: str) -> tuple[str, float, str]:
        """Ollama API çağrısı"""
        start_time = time.time()
        
        try:
            response = requests.post(
                'http://localhost:11434/api/generate',
                json={
                    'model': model,
                    'prompt': prompt,
                    'stream': False,
                    'options': {
                        'temperature': 0.2,
                        'num_predict': 200,
                        'num_gpu': 1,
                        'num_thread': 4
                    }
                },
                timeout=120
            )
            
            elapsed = time.time() - start_time
            
            if response.status_code == 200:
                result = response.json()['response'].strip()
                return result, elapsed, ""
            else:
                return "ERROR", elapsed, f"Status {response.status_code}"
                
        except Exception as e:
            elapsed = time.time() - start_time
            return "ERROR", elapsed, str(e)
    
    def parse_json_response(self, response: str) -> list:
        """JSON response'dan kategorileri çıkar"""
        try:
            # JSON bul
            start = response.find('{')
            end = response.rfind('}') + 1
            
            if start >= 0 and end > start:
                json_str = response[start:end]
                # Escape karakterleri temizle
                json_str = json_str.replace('\\', '')
                data = json.loads(json_str)
                return data.get('categories', [])
            
            return []
        except Exception as e:
            print(f"⚠️ JSON parse hatası: {e}")
            return []
    
    def test_hybrid_model(self, model: str, test_df: pd.DataFrame, 
                         embeddings: np.ndarray, cluster_labels: np.ndarray,
                         output_file: str):
        """Bir modeli hybrid yaklaşımla test et"""
        print(f"\n{'='*60}")
        print(f"🔷 HYBRID TEST: {model}")
        print(f"{'='*60}\n")
        
        test_start = time.time()
        
        # 1. Her cluster için LLM ile kategoriler üret
        print(f"1️⃣ Cluster'lar etiketleniyor (LLM)...")
        
        cluster_categories = {}
        cluster_times = []
        
        for cluster_id in tqdm(range(self.n_clusters), desc="Clustering"):
            # Bu cluster'daki kayıtlar
            cluster_mask = cluster_labels == cluster_id
            cluster_texts = test_df[cluster_mask]['ACIKLAMA'].tolist()
            
            if not cluster_texts:
                cluster_categories[cluster_id] = ["Kategori bulunamadı"]
                cluster_times.append(0)
                continue
            
            # TÜM örnekleri al (max 20)
            sample_size = min(20, len(cluster_texts))
            # Rastgele seç (çeşitlilik için)
            if len(cluster_texts) > sample_size:
                import random
                sample_texts = random.sample(cluster_texts, sample_size)
            else:
                sample_texts = cluster_texts
            
            # Metinleri kısalt
            samples_str = "\n".join([f"- {text[:150]}..." for text in sample_texts])
            
            # LLM'den kategoriler iste
            prompt = HYBRID_PROMPT.format(samples=samples_str)
            response, elapsed, error = self.call_ollama(prompt, model)
            
            cluster_times.append(elapsed)
            
            if error:
                print(f"⚠️ Cluster {cluster_id} hata: {error}")
                cluster_categories[cluster_id] = ["Hata: " + error]
                continue
            
            # JSON parse
            categories = self.parse_json_response(response)
            
            if not categories:
                # Fallback: İlk metinden kategori
                fallback = sample_texts[0][:50].strip()
                cluster_categories[cluster_id] = [fallback]
            else:
                cluster_categories[cluster_id] = categories
        
        # 2. Her kayıta kategori ata
        print(f"\n2️⃣ Kategoriler atanıyor...")
        
        results = []
        
        for idx, row in test_df.iterrows():
            cluster_id = cluster_labels[idx]
            categories = cluster_categories.get(cluster_id, ["Kategori bulunamadı"])
            
            # Embedding benzerliği ile en uygun kategoriyi seç
            if categories and len(categories) > 1:
                # Her kategorinin embedding'i
                text_embedding = embeddings[idx:idx+1]
                
                # Kategorilerin embedding'leri
                cat_embeddings = self.embedding_model.encode(categories)
                
                # En benzer kategoriyi bul (cosine similarity)
                from sklearn.metrics.pairwise import cosine_similarity
                similarities = cosine_similarity(text_embedding, cat_embeddings)[0]
                best_idx = similarities.argmax()
                category = categories[best_idx]
            else:
                category = categories[0] if categories else "Kategori bulunamadı"
            
            # Süre hesabı: Cluster etiketleme süresini kayıt sayısına böl
            cluster_size = sum(cluster_labels == cluster_id)
            processing_time = cluster_times[cluster_id] / max(cluster_size, 1)
            
            results.append({
                'id': idx,
                'original_text': row['ACIKLAMA'],
                'category': category,
                'processing_time': round(processing_time, 3),
                'error': ""
            })
        
        # 3. CSV kaydet
        results_df = pd.DataFrame(results)
        results_df.to_csv(output_file, index=False, encoding='utf-8')
        
        # 4. İstatistikler
        total_time = time.time() - test_start
        avg_time = results_df['processing_time'].mean()
        unique_categories = results_df['category'].nunique()
        
        print(f"\n✅ Kaydedildi: {output_file}")
        print(f"📊 Toplam süre: {total_time:.1f} saniye")
        print(f"📊 Ortalama: {avg_time:.3f} sn/kayıt")
        print(f"📊 Benzersiz kategori: {unique_categories}")
        print(f"📊 720k tahmini: {(720000 * avg_time / 86400):.1f} gün")
        
        return results_df, avg_time, unique_categories
    
    def run_all_tests(self, parquet_path: str, output_dir: str):
        """Tüm modelleri test et"""
        print("\n🚀 HYBRID YAKLAŞIM - TÜM MODELLER TEST\n")
        
        # Output klasörü
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 1. Modelleri al
        models = self.get_available_models()
        
        if not models:
            print("❌ Hiç model bulunamadı!")
            return
        
        # 2. Test verisi yükle
        test_df = self.load_test_data(parquet_path)
        
        # 3. Embedding oluştur (TEK SEFER - tüm modeller için aynı)
        print(f"\n{'='*60}")
        print("📊 EMBEDDİNG OLUŞTURMA (TEK SEFER)")
        print(f"{'='*60}\n")
        
        texts = test_df['ACIKLAMA'].tolist()
        embeddings = self.create_embeddings(texts)
        
        # 4. Clustering (TEK SEFER - tüm modeller için aynı)
        cluster_labels = self.cluster_with_faiss(embeddings)
        
        print(f"\n✅ Embedding ve clustering tamamlandı!")
        print(f"   - Cluster dağılımı:")
        unique, counts = np.unique(cluster_labels, return_counts=True)
        for cluster_id, count in zip(unique, counts):
            print(f"     Cluster {cluster_id}: {count} kayıt")
        
        # 5. Her modeli test et
        all_results = {}
        
        for model in models:
            try:
                output_file = output_path / f"hybrid_{model.replace(':', '_').replace('/', '_')}.csv"
                df, avg_time, unique_cats = self.test_hybrid_model(
                    model, test_df, embeddings, cluster_labels, output_file
                )
                
                all_results[model] = {
                    'df': df,
                    'avg_time': avg_time,
                    'unique_categories': unique_cats
                }
                
            except Exception as e:
                print(f"❌ {model} test edilemedi: {e}")
        
        # 6. Karşılaştırma raporu
        self.generate_comparison_report(all_results, output_path)
    
    def generate_comparison_report(self, all_results: dict, output_path: Path):
        """Karşılaştırma raporu"""
        print("\n" + "="*70)
        print("📊 HYBRID YAKLAŞIM - KARŞILAŞTIRMA RAPORU")
        print("="*70 + "\n")
        
        # Sırala (hıza göre)
        sorted_results = sorted(
            all_results.items(),
            key=lambda x: x[1]['avg_time']
        )
        
        # Konsol
        print(f"{'Model':<40} | {'Ort.Süre':<12} | {'720k':<12} | {'Kategori'}")
        print("-" * 80)
        
        for model, data in sorted_results:
            days = (720000 * data['avg_time']) / 86400
            print(f"{model:<40} | {data['avg_time']:>10.3f}s | {days:>10.1f}g | {data['unique_categories']}")
        
        # Markdown
        report = f"""# HYBRID YAKLAŞIM - TÜM MODELLER KARŞILAŞTIRMA

Test Tarihi: {time.strftime('%Y-%m-%d %H:%M:%S')}
Test Verisi: {self.test_size} kayıt
Cluster Sayısı: {self.n_clusters}
Random State: {self.random_state}

---

## 📊 SONUÇLAR (Hıza Göre Sıralı)

| Model | Ortalama Süre | 720k Tahmini | Benzersiz Kategori |
|-------|---------------|--------------|-------------------|
"""
        
        for model, data in sorted_results:
            days = (720000 * data['avg_time']) / 86400
            report += f"| {model} | {data['avg_time']:.3f} sn | {days:.1f} gün | {data['unique_categories']} |\n"
        
        report += f"""

---

## 🏆 EN İYİLER

### ⚡ En Hızlı 5:
"""
        
        for i, (model, data) in enumerate(sorted_results[:5], 1):
            days = (720000 * data['avg_time']) / 86400
            report += f"{i}. **{model}**: {data['avg_time']:.3f} sn ({days:.1f} gün)\n"
        
        report += f"""

### 🎯 En Çok Kategori Üreten 5:
"""
        
        sorted_by_cats = sorted(
            all_results.items(),
            key=lambda x: x[1]['unique_categories'],
            reverse=True
        )
        
        for i, (model, data) in enumerate(sorted_by_cats[:5], 1):
            report += f"{i}. **{model}**: {data['unique_categories']} kategori\n"
        
        report += f"""

---

## 💡 ÖNERİ

**En Hızlı:** {sorted_results[0][0]} ({(720000 * sorted_results[0][1]['avg_time']) / 86400:.1f} gün)

**Hybrid vs Zero-Shot Karşılaştırması:**
"""
        
        # Zero-shot bilinen sonuçlar
        zeroshot_results = {
            'llama3.2:1b': {'time': 1.22, 'days': 10.2, 'usable': 92},
            'deepseek-llm:7b-chat': {'time': 3.84, 'days': 32.0, 'usable': 91},
            'mixtral:latest': {'time': 9.12, 'days': 76.0, 'usable': 94}
        }
        
        for model_name, zs_data in zeroshot_results.items():
            if model_name in all_results:
                hybrid_time = all_results[model_name]['avg_time']
                hybrid_days = (720000 * hybrid_time) / 86400
                speedup = zs_data['time'] / hybrid_time
                
                report += f"\n**{model_name}:**\n"
                report += f"- Zero-Shot: {zs_data['time']} sn ({zs_data['days']} gün, %{zs_data['usable']} kalite)\n"
                report += f"- Hybrid: {hybrid_time:.3f} sn ({hybrid_days:.1f} gün)\n"
                report += f"- Hybrid **{speedup:.1f}x daha {'hızlı' if speedup > 1 else 'yavaş'}**\n"
        
        # Raporu kaydet
        report_file = output_path / "HYBRID_ALL_MODELS_REPORT.md"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"\n✅ Rapor kaydedildi: {report_file}")
        print(f"📁 CSV dosyaları: {len(all_results)}")

# CLI
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', '-i', default='data/ACIKLAMALAR.parquet')
    parser.add_argument('--output', '-o', default='output/hybrid_all_models')
    parser.add_argument('--test_size', '-n', type=int, default=100)
    parser.add_argument('--clusters', '-c', type=int, default=50,
                       help='Cluster sayısı (100 kayıt için 50, 720k için 5000)')
    parser.add_argument('--random_state', '-r', type=int, default=42)
    
    args = parser.parse_args()
    
    tester = HybridTester(
        test_size=args.test_size,
        n_clusters=args.clusters,
        random_state=args.random_state
    )
    
    tester.run_all_tests(args.input, args.output)
    
    print("\n" + "="*70)
    print("✅ TÜM HYBRID TESTLER TAMAMLANDI!")
    print("="*70)