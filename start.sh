#!/bin/bash
# Vatandaş Talepleri Analiz Yazılımı - GPU Destekli Başlatma Script'i
# Bursa Nilüfer Belediyesi
# Python 3.10.12 + RTX 4000 Ada 20GB

echo "🏛️ Vatandaş Talepleri Analiz Yazılımı başlatılıyor..."
echo "🎮 GPU Desteği: RTX 4000 Ada 20GB"

# Virtual environment oluştur (Python 3.10)
if [ ! -d "venv" ]; then
    echo "📦 Virtual environment oluşturuluyor (Python 3.10)..."
    python3.10 -m venv venv
fi

# Virtual environment aktifleştir
echo "🔧 Virtual environment aktifleştiriliyor..."
source venv/bin/activate

# Python versiyonu kontrol
echo "🐍 Python versiyonu: $(python --version)"

# Temel bağımlılıkları kur
echo "📚 Temel bağımlılıklar kuruluyor..."
pip install -r requirements.txt

# GPU paketleri kur
echo "🚀 GPU paketleri kuruluyor..."
echo "  - PyTorch CUDA 12.1..."
pip install torch --index-url https://download.pytorch.org/whl/cu121

echo "  - VRAM monitörü..."
pip install pynvml

echo "  - faiss-gpu (conda gerekli)..."
echo "    Manuel: conda install -c conda-forge faiss-gpu"

# GPU kontrolü
echo "🎯 GPU durumu kontrol ediliyor..."
python -c "
try:
    import torch
    print(f'✅ PyTorch CUDA: {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'✅ GPU: {torch.cuda.get_device_name(0)}')
        print(f'✅ VRAM: {torch.cuda.get_device_properties(0).total_memory // 1024**2} MB')
except:
    print('❌ PyTorch CUDA test başarısız')

try:
    import pynvml
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    name = pynvml.nvmlDeviceGetName(handle)
    memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
    print(f'✅ NVIDIA: {name}')
    print(f'✅ VRAM: {memory.total // 1024**2} MB')
except:
    print('❌ NVIDIA monitoring başarısız')
"

echo ""
echo "✅ Kurulum tamamlandı!"
echo "📖 Kullanım: source venv/bin/activate"
echo "🚀 Test: cd src && python main.py"
