from abc import ABC, abstractmethod
from typing import Iterable
from domain.obstacle import Obstacle
from domain.coordinate import Coordinate

class ISafetyModel(ABC):
    
    @abstractmethod
    def train(self, dataset: Iterable[Obstacle], epochs: int, learning_rate: float) -> None:
        pass

    @abstractmethod
    def predict(self, coordinate: Coordinate) -> int:
        pass

    @abstractmethod
    def get_margin(self) -> float:
        pass
