import numpy as np

class Config():
    def __init__(self, L: int = 4, t: float = 1, T: float = 0.12, J: float = 1, mu: float = 1):
        self.L = L
        self.N = L**3
        self.t = t
        self.T = T
        self.J = J
        
        
        