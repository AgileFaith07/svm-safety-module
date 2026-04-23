import os
import sys
# Python path'ine ana dizini ekle, böylece modüller import edilebilir.
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from service.dataset_generator import DatasetGenerator
from core.svm_model import SVMSafetyModel
from service.safety_analyzer import SafetyAnalyzer

def main():
    print("======================================================")
    print("Otonom Araç Navigasyon Sistemi Güvenlik Modülü")
    print("======================================================\n")
    
    # 1. Veri Üretimi
    print("[1] Veri seti oluşturuluyor...")
    generator = DatasetGenerator.generate_synthetic_data(num_samples=400, margin_gap=1.5)
    
    # Çoklu epoch'larda generator tükenmesin (üzerinden defalarca geçilsin) diye bilerek listeye çevrilip RAM'e alınıyor.
    dataset = list(generator)
    print(f"    {len(dataset)} adet engel verisi belleğe yüklendi (Generator kullanılarak).\n")
    
    # 2. Model Eğitimi (Core Logic)
    print("[2] Güvenlik Modeli Eğitiliyor (Hard-Margin SVM - Hinge Loss)...")
    # C_param yüksek tutularak sıfır tolerans (hard margin) hedeflenir.
    model = SVMSafetyModel(c_param=5000.0)
    model.train(dataset, epochs=800, learning_rate=0.005)
    
    print(f"    Eğitim tamamlandı.\n    Bulunan Denklem ve Parametreler:\n    {model}\n")
    
    # 3. Analiz ve Doğrulama
    print("[3] Sınır Güvenliği Analizi Yapılıyor...")
    test_gen = DatasetGenerator.generate_synthetic_data(num_samples=100, margin_gap=1.5)
    test_dataset = list(test_gen)
    
    SafetyAnalyzer.analyze_model(model, test_dataset)
    
if __name__ == "__main__":
    main()
