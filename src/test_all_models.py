import pandas as pd
import requests
import json
import time
import subprocess
from pathlib import Path
from typing import List, Dict, Tuple
from tqdm import tqdm
import re

# PROMPT (ULTRA SERT VERSİYON)
CATEGORIZATION_PROMPT = """SADECE SORUNU YAZ. 5-8 KELİME.

🚫 BU KELİMELERİ KULLANMA (HATA!):
talep, talebi, rica, istek, başvuru, şikayet, müracaat,
gerekmektedir, gerekiyor, kategori, vatandaş, sorun, problem

❌ YANLIŞ:
- "Budama atıklarının alınması talebi" ❌
- "Çöplerin alınması gerekiyor" ❌

✅ DOĞRU:
- "Budama atıkları alınmalı" ✅
- "Çöpler toplanmıyor" ✅

Metin: {text}

Cevap:"""

class ModelTester:
    def __init__(self, test_size=100):
        self.test_size = test_size
        self.results = []
        
    def get_available_models(self) -> List[str]:
        """Ollama'daki tüm modelleri listele"""
        try:
            result = subprocess.run(
                ['ollama', 'list'],
                capture_output=True,
                text=True
            )
            
            # Parse output
            lines = result.stdout.strip().split('\n')[1:]  # İlk satır header
            models = []
            
            for line in lines:
                if line.strip():
                    model_name = line.split()[0]  # İlk kolon model adı
                    # Embed modelleri hariç tut
                    if 'embed' not in model_name.lower():
                        models.append(model_name)
            
            print(f"✅ Bulunan modeller: {len(models)}")
            for model in models:
                print(f"  - {model}")
            
            return models
            
        except Exception as e:
            print(f"❌ Hata: {e}")
            return []
    
    def load_test_data(self, parquet_path: str) -> pd.DataFrame:
        """Rastgele 100 kayıt seç"""
        df = pd.read_parquet(parquet_path)
        df = df.dropna(subset=['ACIKLAMA'])
        
        # Rastgele 100 kayıt
        test_df = df.sample(n=self.test_size, random_state=42)
        
        print(f"✅ Test verisi hazır: {len(test_df)} kayıt")
        return test_df
    
    def call_ollama(self, text: str, model: str) -> Tuple[str, float, str]:
        """Ollama API çağrısı"""
        start_time = time.time()
        
        try:
            prompt = CATEGORIZATION_PROMPT.format(text=text)
            
            response = requests.post(
                'http://localhost:11434/api/generate',
                json={
                    'model': model,
                    'prompt': prompt,
                    'stream': False,
                    'options': {
                        'temperature': 0.1,
                        'num_predict': 20,
                        'num_gpu': 1
                    }
                },
                timeout=30
            )
            
            elapsed = time.time() - start_time
            
            if response.status_code == 200:
                category = response.json()['response'].strip()
                return category, elapsed, ""
            else:
                return "ERROR", elapsed, f"Status {response.status_code}"
                
        except Exception as e:
            elapsed = time.time() - start_time
            return "ERROR", elapsed, str(e)
    
    def test_model(self, model: str, test_df: pd.DataFrame) -> Dict:
        """Bir modeli test et"""
        print(f"\n{'='*60}")
        print(f"🧪 Test ediliyor: {model}")
        print(f"{'='*60}")
        
        results = []
        total_time = 0
        errors = 0
        
        for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc=model):
            text = row['ACIKLAMA']
            category, elapsed, error = self.call_ollama(text, model)
            
            results.append({
                'original': text,
                'category': category,
                'time': elapsed,
                'error': error
            })
            
            total_time += elapsed
            if error:
                errors += 1
        
        # Analiz
        analysis = self.analyze_results(results)
        
        return {
            'model': model,
            'total_time': total_time,
            'avg_time': total_time / len(results),
            'errors': errors,
            'error_rate': errors / len(results) * 100,
            **analysis,
            'results': results
        }
    
    def analyze_results(self, results: List[Dict]) -> Dict:
        """Sonuçları analiz et"""
        categories = [r['category'] for r in results if r['category'] != 'ERROR']
        
        if not categories:
            return {
                'usable': 0,
                'excellent': 0,
                'banned_words': 100,
                'unique': 0
            }
        
        # Yasak kelimeler
        banned_patterns = [
            r'\btalep\b', r'\btalebi\b', r'\brica\b', r'\bistek\b',
            r'\bbaşvuru\b', r'\bşikayet\b', r'\bmüracaat\b',
            r'\bgerekmektedir\b', r'\bgerekiyor\b', r'\bgerekkiyor\b',
            r'\bkategori\b', r'\bvatandaş\b', r'\bsorun\b', r'\bproblem\b'
        ]
        
        banned_count = 0
        excellent_count = 0
        good_count = 0
        
        for cat in categories:
            cat_lower = cat.lower()
            
            # Yasak kelime kontrolü
            has_banned = any(re.search(pattern, cat_lower) for pattern in banned_patterns)
            
            if has_banned:
                banned_count += 1
            elif 10 <= len(cat) <= 50 and not cat.startswith('The '):
                excellent_count += 1
            elif 10 <= len(cat) <= 80:
                good_count += 1
        
        total = len(categories)
        usable = excellent_count + good_count
        
        return {
            'usable': round(usable / total * 100, 1),
            'excellent': round(excellent_count / total * 100, 1),
            'good': round(good_count / total * 100, 1),
            'banned_words': round(banned_count / total * 100, 1),
            'unique': len(set(categories)),
            'unique_pct': round(len(set(categories)) / total * 100, 1)
        }
    
    def run_all_tests(self, parquet_path: str, output_dir: str):
        """Tüm modelleri test et"""
        print("\n🚀 TÜM MODELLERİ TEST ETME BAŞLIYOR...\n")
        
        # Modelleri al
        models = self.get_available_models()
        
        if not models:
            print("❌ Hiç model bulunamadı!")
            return
        
        # Test verisini yükle
        test_df = self.load_test_data(parquet_path)
        
        # Her modeli test et
        all_results = []
        
        for model in models:
            try:
                result = self.test_model(model, test_df)
                all_results.append(result)
                
                # Özet göster
                print(f"\n📊 {model} Özeti:")
                print(f"  - Kullanılabilir: {result['usable']}%")
                print(f"  - Mükemmel: {result['excellent']}%")
                print(f"  - Yasak kelime: {result['banned_words']}%")
                print(f"  - Ortalama süre: {result['avg_time']:.3f} sn")
                print(f"  - Hata oranı: {result['error_rate']:.1f}%")
                
            except Exception as e:
                print(f"❌ {model} test edilemedi: {e}")
        
        # Karşılaştırma raporu
        self.generate_comparison_report(all_results, output_dir)
    
    def generate_comparison_report(self, all_results: List[Dict], output_dir: str):
        """Karşılaştırma raporu oluştur"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Sırala (kullanılabilirlik öncelikli)
        sorted_results = sorted(
            all_results, 
            key=lambda x: (x['usable'], -x['avg_time']), 
            reverse=True
        )
        
        # Markdown rapor
        report = f"""# OLLAMA MODEL KARŞILAŞTIRMA RAPORU

Test Tarihi: {time.strftime('%Y-%m-%d %H:%M:%S')}
Test Verisi: 100 rastgele kayıt
Prompt: Ultra sert versiyon

---

## 🏆 SIRALAMALAR

### En İyi Kalite (Kullanılabilir %)
"""
        
        for i, result in enumerate(sorted_results, 1):
            report += f"{i}. **{result['model']}**: {result['usable']}% "
            report += f"(Mükemmel: {result['excellent']}%, "
            report += f"Yasak: {result['banned_words']}%, "
            report += f"Süre: {result['avg_time']:.2f}s)\n"
        
        report += "\n### En Hızlı Modeller\n\n"
        
        sorted_by_speed = sorted(all_results, key=lambda x: x['avg_time'])
        for i, result in enumerate(sorted_by_speed[:5], 1):
            report += f"{i}. **{result['model']}**: {result['avg_time']:.3f} sn/kayıt "
            report += f"(Kullanılabilir: {result['usable']}%)\n"
        
        report += "\n### En Az Yasak Kelime\n\n"
        
        sorted_by_banned = sorted(all_results, key=lambda x: x['banned_words'])
        for i, result in enumerate(sorted_by_banned[:5], 1):
            report += f"{i}. **{result['model']}**: {result['banned_words']}% yasak kelime "
            report += f"(Kullanılabilir: {result['usable']}%)\n"
        
        report += f"""

---

## 📊 DETAYLI KARŞILAŞTIRMA

| Model | Kullanılabilir | Mükemmel | Yasak | Süre (sn) | 720k Tahmini |
|-------|---------------|----------|-------|-----------|--------------|
"""
        
        for result in sorted_results:
            days_720k = (720000 * result['avg_time']) / 86400
            report += f"| {result['model']} | {result['usable']}% | {result['excellent']}% | "
            report += f"{result['banned_words']}% | {result['avg_time']:.2f} | {days_720k:.1f} gün |\n"
        
        report += f"""

---

## 🎯 ÖNERİ

**En İyi Model:** {sorted_results[0]['model']}
- Kullanılabilir: {sorted_results[0]['usable']}%
- Yasak kelime: {sorted_results[0]['banned_words']}%
- 720k tahmini: {(720000 * sorted_results[0]['avg_time']) / 86400:.1f} gün

**KARAR:**
"""
        
        best = sorted_results[0]
        
        if best['usable'] >= 85 and best['banned_words'] <= 10:
            report += f"\n✅ **{best['model']} İLE DEVAM ET**\n"
            report += f"- Kalite mükemmel (%{best['usable']})\n"
            report += f"- Yasak kelime az (%{best['banned_words']})\n"
            report += f"- 720k işlenebilir\n"
        elif best['usable'] >= 70:
            report += f"\n⚠️ **{best['model']} VEYA HYBRID DENE**\n"
            report += f"- Kalite kabul edilebilir (%{best['usable']})\n"
            report += f"- Ama yasak kelime yüksek (%{best['banned_words']})\n"
            report += f"- Hybrid daha garantili olabilir\n"
        else:
            report += f"\n❌ **HYBRID YAKLAŞIMA GEÇ**\n"
            report += f"- En iyi model bile %{best['usable']} (düşük)\n"
            report += f"- Yasak kelime %{best['banned_words']} (yüksek)\n"
            report += f"- Hybrid 5 saatte %85-90 garantili\n"
        
        # Raporu kaydet
        report_file = output_path / "MODEL_COMPARISON_REPORT.md"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"\n✅ Rapor kaydedildi: {report_file}")
        
        # JSON olarak da kaydet
        json_file = output_path / "model_comparison.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        
        print(f"✅ JSON kaydedildi: {json_file}")
        
        # Konsola da yazdır
        print("\n" + "="*60)
        print("🏆 EN İYİ 3 MODEL:")
        print("="*60)
        
        for i, result in enumerate(sorted_results[:3], 1):
            print(f"\n{i}. {result['model']}")
            print(f"   Kullanılabilir: {result['usable']}%")
            print(f"   Mükemmel: {result['excellent']}%")
            print(f"   Yasak: {result['banned_words']}%")
            print(f"   Süre: {result['avg_time']:.3f} sn")
            print(f"   720k: {(720000 * result['avg_time']) / 86400:.1f} gün")

# CLI
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Tüm Ollama modellerini test et')
    parser.add_argument('--input', '-i',
                       default='data/ACIKLAMALAR.parquet',
                       help='Parquet dosyası')
    parser.add_argument('--output', '-o',
                       default='output/model_comparison',
                       help='Çıktı klasörü')
    parser.add_argument('--test_size', '-n',
                       type=int, default=100,
                       help='Test kayıt sayısı')
    
    args = parser.parse_args()
    
    tester = ModelTester(test_size=args.test_size)
    tester.run_all_tests(args.input, args.output)





