import math
from typing import Iterable, List
from core.safety_model import ISafetyModel
from domain.obstacle import Obstacle
from domain.coordinate import Coordinate

class SVMSafetyModel(ISafetyModel):
    __slots__ = ['w_x', 'w_y', 'b', 'c_param']

    def __init__(self, c_param: float = 1000.0):
        # Başlangıç ağırlıkları sıfır kabul ediliyor.
        self.w_x = 0.0
        self.w_y = 0.0
        self.b = 0.0
        self.c_param = c_param  # Hard margin için yüksek C değeri

    def train(self, dataset: Iterable[Obstacle], epochs: int = 1000, learning_rate: float = 0.001) -> None:
        """
        Modelin eğitimi ve optimum güvenlik koridorunun bulunması.
        
        Zaman Karmaşıklığı: O(E x N)
        Burada E: epoch sayısı, N: Veri setindeki eleman (engel) sayısıdır.
        
        Alan Karmaşıklığı: O(N)
        Veriler epoch'lar boyunca tekrarlı ziyaret edileceği için generator'den
        alınıp listeye dönüştürülerek bellekte tutulur.
        """
        # Generator'den gelen tek kullanımlık veri akışını tekrarlı okumalar için cacheliyoruz (Speed/Memory trade-off).
        data = list(dataset)
        
        for epoch in range(1, epochs + 1):
            lr = learning_rate / (1 + 0.01 * epoch)
            
            for obs in data:
                x = obs.coordinate.x
                y = obs.coordinate.y
                lbl = obs.label

                # Güvenlik Koridoru (Margin) İhlali Kontrolü: y_i * (w * x_i + b) >= 1
                condition = lbl * (self.w_x * x + self.w_y * y + self.b)
                
                if condition >= 1:
                    # Nokta koridorun dışında, güvenli alanda
                    # Sadece L2 Regularization üzerinden margin'i genişletmeye çalış
                    self.w_x -= lr * self.w_x
                    self.w_y -= lr * self.w_y
                else:
                    # Nokta koridor ihlali yapmış veya yanlış tarafta (Hinge Loss)
                    self.w_x -= lr * (self.w_x - self.c_param * lbl * x)
                    self.w_y -= lr * (self.w_y - self.c_param * lbl * y)
                    self.b -= lr * (-self.c_param * lbl)

    def predict(self, coordinate: Coordinate) -> int:
        decision = self.w_x * coordinate.x + self.w_y * coordinate.y + self.b
        return 1 if decision >= 0 else -1

    def get_margin(self) -> float:
        norm_w = math.sqrt(self.w_x**2 + self.w_y**2)
        if norm_w == 0:
            return 0.0
        return 2.0 / norm_w
        
    def __repr__(self):
        return f"SVMSafetyModel(w=({self.w_x:.4f}, {self.w_y:.4f}), b={self.b:.4f}, margin={self.get_margin():.4f})"
