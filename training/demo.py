from gait import CPG
from sim import Simulation


if __name__ == '__main__':
    sim = Simulation('snake_10', render_mode='human')
    try:
        gait = CPG(sim)
        gait.set_params(freq=0.5, amp=30, phase=45, bias=0)
        gait.run(3)
        gait.set_params(bias=10)
        gait.run(2)
        gait.set_params(bias=0)
        gait.run(3)
    finally:
        sim.close()
