import random
from typing import Generator
from domain.coordinate import Coordinate
from domain.obstacle import Obstacle

class DatasetGenerator:
    """
    Doğrusal ayrılabilen 2 boyutlu koordinat veri setini generator pattern ile üretir.
    Bellek kullanımını kontrol altında tutar.
    """
    
    @staticmethod
    def generate_synthetic_data(num_samples: int = 200, margin_gap: float = 2.0) -> Generator[Obstacle, None, None]:
        random.seed(42) # Tekrarlanabilirlik için
        
        for _ in range(num_samples):
            lbl = 1 if random.random() > 0.5 else -1
            
            if lbl == 1:
                # 1. Sınıf Engeller
                x = random.uniform(margin_gap, margin_gap + 10)
                y = random.uniform(margin_gap, margin_gap + 10)
            else:
                # -1. Sınıf Engeller
                x = random.uniform(-margin_gap - 10, -margin_gap)
                y = random.uniform(-margin_gap - 10, -margin_gap)
                
            yield Obstacle(Coordinate(x, y), lbl)
