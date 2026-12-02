from encloseHorse.env.np.helper import *

class Env:
    def __init__(self, k = 1):
        self.gen = BoardGenerator()
        self.boards = self.gen.generate(k)



    def __str__(self):
        return str(self.boards)