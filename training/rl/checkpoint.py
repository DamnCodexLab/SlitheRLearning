"""Resumable checkpoints: an SB3 SAC .zip with its replay buffer inside."""
import pickle
from io import BufferedReader
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from stable_baselines3 import SAC


def save_checkpoint(model, target):
    # Publish model and buffer together so interrupted writes leave the last save intact.
    target = Path(target)
    with NamedTemporaryFile(dir=target.parent, suffix='.zip', delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        model.save(temp)
        with ZipFile(temp, 'a') as archive:
            with archive.open('replay.pkl', 'w', force_zip64=True) as stream:
                buffer = model.replay_buffer
                if hasattr(buffer, 'portable'):
                    buffer = buffer.portable()
                pickle.dump(buffer, stream, protocol=pickle.HIGHEST_PROTOCOL)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    print(f'Saved {target} at {model.num_timesteps:,} steps', flush=True)


def load_checkpoint(source, env, device, algorithm=SAC):
    """Load a model to continue training, with its replay buffer if it was saved."""
    model = algorithm.load(source, env=env, device=device)
    with ZipFile(source) as archive:
        if 'replay.pkl' in archive.namelist():
            with BufferedReader(archive.open('replay.pkl')) as stream:
                model.load_replay_buffer(stream)
            if model.replay_buffer.n_envs != env.num_envs:
                raise ValueError(f'Replay buffer requires --n-envs {model.replay_buffer.n_envs}')
            print(f'Restored replay buffer ({model.replay_buffer.size()} batches)')
        else:
            print('No replay buffer saved. Starting with an empty buffer.')
    return model
