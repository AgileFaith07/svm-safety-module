class Coordinate:
    __slots__ = ['x', 'y']

    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y

    def __repr__(self) -> str:
        return f"Coordinate(x={self.x:.2f}, y={self.y:.2f})"
