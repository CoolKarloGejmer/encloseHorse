from encloseHorse.env import *

if __name__ == '__main__':
    env = Env(k=1000)

    from encloseHorse.visuals import BoardVisualizer

    vis = BoardVisualizer()  # window is resizable
    vis.show(env)  # blocks until you close it (Esc or X)