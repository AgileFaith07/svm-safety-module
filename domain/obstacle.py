from domain.coordinate import Coordinate

class Obstacle:
    __slots__ = ['coordinate', 'label']

    def __init__(self, coordinate: Coordinate, label: int):
        """
        label: +1 or -1 representing the obstacle class
        """
        self.label = label
        self.coordinate = coordinate

    def __repr__(self) -> str:
        return f"Obstacle(class={self.label}, coord={self.coordinate})"
