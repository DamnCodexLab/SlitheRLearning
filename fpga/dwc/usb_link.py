"""Talk to the Nexys A7 that runs the policy and the servos: the other end of usb/dwc_usb.sv.

The circuit describes the messages. It must hold the same model as the .npz, which is
still needed here for the scale of the observation.
"""
import numpy as np

from fpga.dwc import gait
from fpga.dwc.controller import ACTION_MAX, quantize
from fpga.dwc.usb_board import ANSWER, EVALUATE, STOP, WALK, answer, question


class Nexys:
    def __init__(self, port, model):
        import serial
        self.model, self.obs_dim = model, model.obs_dim
        self.serial = serial.Serial(port, 1_000_000, timeout=0.2)
        self.flush()
        # A board with another model answers just as readily.
        for q in np.random.default_rng(0).integers(-32767, 32768, (10, model.obs_dim)):
            if not np.array_equal(self.ask(q)[0], model.predict_quantized(q)):
                raise OSError('The Nexys holds another model than the .npz')

    def flush(self):
        """After a broken message: zeros until the board waits for a new one."""
        self.serial.write(bytes(514))
        self.serial.flush()
        self.serial.read(100)  # an answer to the zeros, if any, until the timeout
        self.serial.reset_input_buffer()

    def ask(self, q, command=EVALUATE):
        """Actions as int16 for a quantized observation, and the bytes of the gait."""
        self.serial.write(question(q, command))
        reply = answer(self.serial.read(ANSWER))
        if reply is None:
            self.flush()
            raise OSError('The Nexys does not answer. Was usb/program.tcl run?')
        return reply

    def __call__(self, obs):
        """Walk with the actions for this observation. Repeat within a second."""
        return self.ask(quantize(obs, self.model.scale), WALK)[0].astype(np.float32) / ACTION_MAX

    def state(self):
        """Phases (rad), amplitude (deg) and its rate (deg/s)."""
        for _ in range(5):
            state = gait.decode(self.ask(np.zeros(self.model.obs_dim, int))[1])
            if state:
                return state
        raise OSError('The Nexys always changes its state while sending it')

    def stop(self):
        """The wave fades out within a second."""
        self.ask(np.zeros(self.model.obs_dim, int), STOP)

    def close(self):
        self.serial.close()
