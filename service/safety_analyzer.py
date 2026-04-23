from core.safety_model import ISafetyModel
from domain.obstacle import Obstacle
from typing import List
import math

class SafetyAnalyzer:
    @staticmethod
    def analyze_model(model: ISafetyModel, test_data: List[Obstacle]) -> None:
        print("--- Güvenlik Modeli Analiz Raporu ---")
        margin = model.get_margin()
        print(f"Teorik Güvenlik Koridoru Genişliği (Margin): {margin:.4f}")
        
        correct = 0
        total = len(test_data)
        min_distance_to_boundary = float('inf')
        
        w_x = getattr(model, 'w_x', 0)
        w_y = getattr(model, 'w_y', 0)
        b = getattr(model, 'b', 0)
        norm_w = math.sqrt(w_x**2 + w_y**2)
        
        for obs in test_data:
            pred = model.predict(obs.coordinate)
            if pred == obs.label:
                correct += 1
                
            if norm_w > 0:
                dist = abs(w_x * obs.coordinate.x + w_y * obs.coordinate.y + b) / norm_w
                if dist < min_distance_to_boundary:
                    min_distance_to_boundary = dist
                    
        accuracy = (correct / total) * 100
        print(f"Model Doğruluğu: %{accuracy:.2f} ({correct}/{total})")
        print(f"En Yakın Engele Olan Pratik Uzaklık: {min_distance_to_boundary:.4f}")
        
        if math.isclose(min_distance_to_boundary * 2, margin, rel_tol=0.2):
            print("Analiz Sonucu: BAŞARILI - Pratik uzaklık teorik koridor ile örtüşüyor. Maksimum Güvenlik sınırına ulaşıldı.")
        else:
            print("Analiz Sonucu: UYARI - Güvenlik koridoru ideal genişlikte olmayabilir.")
            
        print("-" * 37)
