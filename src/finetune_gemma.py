"""
GEMMA Fine-tuning scripti (Unsloth kullanarak)
RTX 4000 Ada 20GB için optimize edilmiş
"""

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import json
from pathlib import Path

# GPU kontrolü
print(f"🔍 CUDA Mevcut: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
    print(f"💾 GPU Bellek: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

def load_and_prepare_data(train_file, val_file):
    """JSONL dosyalarını yükle"""
    print("\n📂 Veri yükleniyor...")
    
    # Dataset yükle
    dataset = load_dataset('json', data_files={
        'train': str(train_file),
        'validation': str(val_file)
    })
    
    print(f"✅ Train: {len(dataset['train'])} kayıt")
    print(f"✅ Validation: {len(dataset['validation'])} kayıt")
    
    return dataset

def tokenize_function(examples, tokenizer, max_length=512):
    """Instruction-output formatını tokenize et"""
    
    # Gemma instruction format
    prompts = []
    for instruction, output in zip(examples['instruction'], examples['output']):
        prompt = f"""<start_of_turn>user
{instruction}<end_of_turn>
<start_of_turn>model
{output}<end_of_turn>"""
        prompts.append(prompt)
    
    # Tokenize
    model_inputs = tokenizer(
        prompts,
        max_length=max_length,
        truncation=True,
        padding='max_length',
        return_tensors=None
    )
    
    # Labels = inputs (causal LM)
    model_inputs['labels'] = model_inputs['input_ids'].copy()
    
    return model_inputs

def finetune_gemma(
    train_file,
    val_file,
    model_name='google/gemma-2b',
    output_dir='models/gemma_finetuned',
    epochs=3,
    batch_size=4,
    learning_rate=2e-4,
    lora_r=16,
    lora_alpha=32
):
    """GEMMA modelini fine-tune et"""
    
    print("\n" + "="*60)
    print("🚀 GEMMA FINE-TUNING BAŞLIYOR")
    print("="*60)
    
    # 1. Data yükle
    dataset = load_and_prepare_data(train_file, val_file)
    
    # 2. Tokenizer yükle
    print("\n📝 Tokenizer yükleniyor...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    
    # 3. Dataset'i tokenize et
    print("\n🔄 Dataset tokenize ediliyor...")
    tokenized_dataset = dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=['instruction', 'output']
    )
    
    # 4. Model yükle (8-bit quantization ile)
    print("\n🤖 Model yükleniyor (8-bit)...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        load_in_8bit=True,
        device_map='auto',
        torch_dtype=torch.float16
    )
    
    # 5. LoRA config
    print("\n⚙️ LoRA konfigürasyonu...")
    model = prepare_model_for_kbit_training(model)
    
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        lora_dropout=0.05,
        bias='none',
        task_type='CAUSAL_LM'
    )
    
    model = get_peft_model(model, lora_config)
    
    # Trainable parametreleri göster
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"📊 Trainable params: {trainable_params:,} ({trainable_params/total_params*100:.2f}%)")
    
    # 6. Training arguments
    print("\n⚙️ Training parametreleri...")
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=2,
        learning_rate=learning_rate,
        fp16=True,
        logging_steps=10,
        eval_strategy='epoch',
        save_strategy='epoch',
        save_total_limit=2,
        load_best_model_at_end=True,
        report_to='none',
        remove_unused_columns=False,
        dataloader_num_workers=4,
        warmup_steps=50
    )
    
    # 7. Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )
    
    # 8. Trainer
    print("\n🏋️ Trainer hazırlanıyor...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset['train'],
        eval_dataset=tokenized_dataset['validation'],
        data_collator=data_collator
    )
    
    # 9. Training başlat
    print("\n" + "="*60)
    print("🚀 TRAINING BAŞLIYOR...")
    print("="*60)
    
    trainer.train()
    
    # 10. Model kaydet
    print("\n💾 Model kaydediliyor...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print("\n✅ FINE-TUNING TAMAMLANDI!")
    print(f"📁 Model kaydedildi: {output_dir}")
    
    return output_dir

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='GEMMA Fine-tuning')
    parser.add_argument('--train', default='data/finetune/train.jsonl')
    parser.add_argument('--val', default='data/finetune/validation.jsonl')
    parser.add_argument('--model', default='google/gemma-2b')
    parser.add_argument('--output', default='models/gemma_finetuned')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=2e-4)
    
    args = parser.parse_args()
    
    finetune_gemma(
        train_file=args.train,
        val_file=args.val,
        model_name=args.model,
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr
    )





