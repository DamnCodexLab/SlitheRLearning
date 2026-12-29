"""Distill a saved SB3 SAC actor, export RTL, and compare paired rollouts."""
import argparse
import copy
import hashlib
import io
import json
from pathlib import Path
import platform
import shutil
import sys
import time
import zipfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]          # repo root
sys.path.insert(0, str(ROOT / 'training'))          # envs, sim, gait

from fpga.dwc.controller import ACTION_MAX, DiscreteController, quantize
from fpga.dwc.model import Controller, calibrate
from fpga.dwc.rtl import export_rtl, simulate


def load_teacher(path):
    from stable_baselines3 import SAC
    path = Path(path)
    if path.is_dir():
        required = ('data', 'policy.pth', 'pytorch_variables.pth')
        if any(not (path / name).is_file() for name in required):
            raise ValueError('Expected an extracted SB3 archive containing data and policy.pth')
        # Preserve the original files; SAC.load accepts an in-memory ZIP archive.
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w') as archive:
            for file in sorted(path.iterdir()):
                if file.is_file():
                    archive.writestr(file.name, file.read_bytes())
        stream.seek(0)
        model = SAC.load(stream, device='cpu')
        digest = hashlib.sha256((path / 'policy.pth').read_bytes()).hexdigest()
    else:
        model = SAC.load(path, device='cpu')
        if not path.is_file():
            path = path.with_suffix('.zip')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if len(model.observation_space.shape) != 1 or model.action_space.shape != (4,):
        raise ValueError('Expected a flat observation and four CPG actions')
    if not (np.all(model.action_space.low == -1) and np.all(model.action_space.high == 1)):
        raise ValueError('Expected normalized actions in [-1, 1]')
    return model, digest


def environment(stage, randomize, teacher):
    from envs import SnakeEnv
    return SnakeEnv(stage, randomize=randomize, rays=teacher.observation_space.shape == (83,))


def check_spaces(teacher, env):
    if (teacher.observation_space.shape != env.observation_space.shape
            or teacher.action_space.shape != env.action_space.shape):
        raise ValueError(f'Checkpoint spaces {teacher.observation_space.shape}/'
                         f'{teacher.action_space.shape} differ from environment '
                         f'{env.observation_space.shape}/{env.action_space.shape}')


def teacher_action(teacher, obs):
    return teacher.predict(obs, deterministic=True)[0]


def collect(teacher, stage, randomize, seeds, behavior=None):
    observations, targets = [], []
    with environment(stage, randomize, teacher) as env:
        check_spaces(teacher, env)
        for seed in seeds:
            obs, _ = env.reset(seed=int(seed))
            while True:
                target = teacher_action(teacher, obs)
                observations.append(obs.copy())
                targets.append(target.copy())
                action = target if behavior is None else behavior(obs)
                obs, _, done, truncated, _ = env.step(action)
                if done or truncated:
                    break
    return np.asarray(observations), np.asarray(targets)


def error_metrics(expected, actual):
    delta = np.asarray(actual, dtype=np.float64) - expected
    return dict(mse=float(np.mean(delta ** 2)), mae=float(np.mean(abs(delta))),
                max_abs=float(np.max(abs(delta))),
                mae_per_action=np.mean(abs(delta), axis=0).tolist())


def fit(model, obs, targets, validation, epochs, batch_size, lr, seed):
    model.train()
    x, y = torch.from_numpy(obs), torch.from_numpy(targets)
    vx, vy = map(torch.from_numpy, validation)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr / 10)
    generator = torch.Generator().manual_seed(seed)
    best_loss, best_state, history = float('inf'), None, []
    for epoch in range(epochs + 1):
        model.eval()
        with torch.no_grad():
            prediction = torch.cat([model(vx[i:i+batch_size])
                                    for i in range(0, len(vx), batch_size)])
            val_loss = float(((prediction - vy) ** 2).mean())
        history.append(dict(epoch=epoch, validation_mse=val_loss))
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
        if epoch % 20 == 0 or epoch == epochs:
            print(f'  epoch {epoch:4d}: validation action MSE={val_loss:.6f}', flush=True)
        if epoch == epochs:
            break
        model.train()
        order = torch.randperm(len(x), generator=generator)
        for indices in order.split(batch_size):
            optimizer.zero_grad()
            loss = ((model(x[indices]) - y[indices]) ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            with torch.no_grad():
                for layer in model.layers:
                    layer.tables.clamp_(-1, 1)
                model.log_alpha.clamp_(-5, 5)
        scheduler.step()
    model.load_state_dict(best_state)
    model.eval()
    return history


def rollout(env, policy, seed, teacher):
    obs, _ = env.reset(seed=int(seed))
    observations, actions, reference, path = [], [], [], [env.sim.get_positions()[0]]
    reward_sum = 0.
    while True:
        action = policy(obs)
        observations.append(obs.copy())
        actions.append(action)
        reference.append(teacher_action(teacher, obs))
        obs, reward, done, truncated, info = env.step(action)
        path.append(env.sim.get_positions()[0])
        reward_sum += reward
        if done or truncated:
            break
    result = dict(seed=int(seed), reason=info['reason'] or 'timeout',
                  success=bool(info['is_success']), time=float(info['time']),
                  reward=float(reward_sum), final_distance=float(info['distance']),
                  steps=len(actions))
    return result, np.asarray(observations), np.asarray(actions), np.asarray(reference), np.asarray(path)


def summarize(episodes):
    return dict(episodes=len(episodes), successes=sum(e['success'] for e in episodes),
                success_rate=float(np.mean([e['success'] for e in episodes])),
                mean_reward=float(np.mean([e['reward'] for e in episodes])),
                mean_time=float(np.mean([e['time'] for e in episodes])),
                mean_final_distance=float(np.mean([e['final_distance'] for e in episodes])),
                reasons={reason: sum(e['reason'] == reason for e in episodes)
                         for reason in sorted(set(e['reason'] for e in episodes))})


def plot_comparison(out, report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pairs = report['paired'][:4]
    outcomes = [{e['seed']: e['reason'] for e in report[key]}
                for key in ('teacher_episodes', 'dwc_episodes')]
    fig, axes = plt.subplots(1, len(pairs), figsize=(4 * len(pairs), 4), squeeze=False)
    with np.load(out / 'trajectories.npz', allow_pickle=False) as traces:
        for ax, pair in zip(axes.flat, pairs):
            for name, label, style in [('teacher', 'SAC', '-'), ('dwc', 'DWC', '--')]:
                path = traces[f"{name}_{pair['seed']}"]
                ax.plot(path[:, 0], path[:, 1], style, label=label)
                ax.plot(*path[-1], 'x', color=ax.lines[-1].get_color())
            seed = pair['seed']
            ax.set(title=f"Seed {seed}\nSAC: {outcomes[0][seed]}\nDWC: {outcomes[1][seed]}",
                   xlabel='World X (m)', ylabel='World Y (m)')
            ax.axis('equal')
            ax.grid(alpha=0.3)
            ax.legend()
    fig.suptitle('Held-out head trajectories (cross = episode end)')
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / 'behavior.png', dpi=150)
    plt.close(fig)


def compare(teacher, student, stage, randomize, seeds, out):
    teacher_episodes, student_episodes, pairs = [], [], []
    teacher_obs, teacher_actions, student_obs, student_actions, student_targets = [], [], [], [], []
    traces = {}
    with environment(stage, randomize, teacher) as env:
        check_spaces(teacher, env)
        for seed in seeds:
            t, to, ta, _, tp = rollout(env, lambda o: teacher_action(teacher, o), seed, teacher)
            s, so, sa, st, sp = rollout(env, student.predict, seed, teacher)
            teacher_episodes.append(t)
            student_episodes.append(s)
            teacher_obs.append(to)
            teacher_actions.append(ta)
            student_obs.append(so)
            student_actions.append(sa)
            student_targets.append(st)
            common = min(len(tp), len(sp))
            separation = np.linalg.norm(tp[:common] - sp[:common], axis=-1)
            pairs.append(dict(seed=int(seed), same_outcome=t['reason'] == s['reason'],
                              reward_delta=s['reward']-t['reward'],
                              time_delta=s['time']-t['time'],
                              common_head_path_rmse=float(np.sqrt(np.mean(separation**2))),
                              compared_path_samples=common))
            for label, trajectory in [('teacher', tp), ('dwc', sp)]:
                traces[f'{label}_{seed}'] = trajectory
            print(f"  seed {seed}: SAC {t['reason']} {t['time']:.2f}s | "
                  f"DWC {s['reason']} {s['time']:.2f}s", flush=True)
    to, ta = np.concatenate(teacher_obs), np.concatenate(teacher_actions)
    so, sa, st = map(np.concatenate, (student_obs, student_actions, student_targets))
    q_unclipped = np.rint(np.concatenate([to, so]).astype(np.float64) / student.scale)
    np.savez_compressed(out / 'trajectories.npz', **traces)
    np.savez_compressed(out / 'test_observations.npz', teacher=to, dwc=so)
    return dict(teacher=summarize(teacher_episodes), dwc=summarize(student_episodes),
                action_error_on_teacher_states=error_metrics(ta, student.predict(to)),
                action_error_on_dwc_states=error_metrics(st, sa),
                observation_clipping_fraction=float(np.mean(abs(q_unclipped) > 32767)),
                same_outcome_fraction=float(np.mean([p['same_outcome'] for p in pairs])),
                paired=pairs, teacher_episodes=teacher_episodes, dwc_episodes=student_episodes), to, so


def provenance(args, digest, teacher):
    import importlib.metadata
    import subprocess
    versions = {name: importlib.metadata.version(name)
                for name in ('numpy', 'torch', 'mujoco', 'stable-baselines3', 'gymnasium')}
    tracked = subprocess.run(['git', 'ls-files', 'training', 'hardware/description'], cwd=ROOT,
                             check=True, text=True, capture_output=True).stdout.splitlines()
    files = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
             for name in tracked if (ROOT / name).is_file()}
    source_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted((ROOT / 'fpga' / 'dwc').glob('*.py'))}
    return dict(arguments=vars(args), python=platform.python_version(), versions=versions,
                teacher_sha256=digest, teacher_steps=int(teacher.num_timesteps),
                teacher_saved_stage=getattr(teacher, 'curriculum_stage', None),
                observation_dim=teacher.observation_space.shape[0], file_sha256=files,
                distillation_code_sha256=source_hashes,
                training_method='hard binary LUT forward; local finite-difference surrogate; '
                                'learned sparse candidate routing (not the CUDA EFD implementation)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['train', 'compare'])
    parser.add_argument('--teacher', required=True, help='SAC .zip or extracted archive in models/')
    parser.add_argument('--stage', type=int, choices=range(1, 7), required=True)
    parser.add_argument('--out', required=True, help='New output directory; existing paths are refused')
    parser.add_argument('--student', help='model.npz for compare')
    parser.add_argument('--nominal', action='store_true', help='Disable domain randomization')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train-episodes', type=int, default=64)
    parser.add_argument('--validation-episodes', type=int, default=16)
    parser.add_argument('--test-episodes', type=int, default=30)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--width', type=int, default=256)
    parser.add_argument('--bits', type=int, default=63)
    parser.add_argument('--candidates', type=int, default=8)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--dagger-rounds', type=int, default=1)
    parser.add_argument('--dagger-episodes', type=int, default=32)
    parser.add_argument('--rtl-sim', action='store_true', help='Require Icarus Verilog and run RTL checks')
    args = parser.parse_args()
    for name in ('train_episodes', 'validation_episodes', 'test_episodes', 'batch_size',
                 'width', 'candidates', 'dagger_episodes'):
        if getattr(args, name) < 1:
            parser.error(f'{name} must be positive')
    if args.epochs < 1 or args.dagger_rounds < 0 or args.lr <= 0 or args.seed < 0:
        parser.error('Expected positive epochs/lr and nonnegative rounds/seed')
    if args.bits < 3 or args.bits % 2 != 1 or args.width % 4:
        parser.error('Expected odd thermometer bits >= 3 and width divisible by four')
    if args.command == 'compare' and not args.student:
        parser.error('compare requires --student')
    if args.rtl_sim and any(shutil.which(name) is None for name in ('iverilog', 'vvp')):
        parser.error('--rtl-sim requires iverilog and vvp on PATH')
    # Separate seed intervals for episodes, never a random split of neighboring frames.
    train_end = args.seed + args.train_episodes + args.dagger_rounds * args.dagger_episodes
    validation_start, test_start = args.seed + 100000, args.seed + 200000
    if train_end >= validation_start or args.validation_episodes >= 100000:
        parser.error('Episode counts would overlap training/validation/test seed intervals')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    teacher, digest = load_teacher(args.teacher)
    with environment(args.stage, not args.nominal, teacher) as env:
        check_spaces(teacher, env)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = provenance(args, digest, teacher)
    (out / 'config.json').write_text(json.dumps(report, indent=2) + '\n')
    histories = []
    if args.command == 'train':
        print('Collecting teacher training trajectories', flush=True)
        obs, targets = collect(teacher, args.stage, not args.nominal,
                               range(args.seed, args.seed + args.train_episodes))
        print('Collecting held-out validation trajectories', flush=True)
        validation = collect(teacher, args.stage, not args.nominal,
                             range(validation_start, validation_start + args.validation_episodes))
        scale, thresholds = calibrate(obs, args.bits)
        q = quantize(obs, scale)
        enc = (q[..., None] >= thresholds).reshape(len(q), -1)
        eligible = np.flatnonzero(enc.any(0) != enc.all(0))
        if not len(eligible):
            raise ValueError('No varying input bits in training trajectories')
        model = Controller(scale, thresholds, width=args.width, candidates=args.candidates,
                           seed=args.seed, eligible=eligible)
        with torch.no_grad():
            logits = np.arctanh(np.clip(targets, -0.999, 0.999))
            model.beta.copy_(torch.from_numpy(logits.mean(0)))
        for iteration in range(args.dagger_rounds + 1):
            print(f'Distillation round {iteration}: {len(obs)} samples', flush=True)
            histories.append(fit(model, obs, targets, validation, args.epochs,
                                 args.batch_size, args.lr, args.seed + iteration))
            # Keep each round for review; no checkpoint is overwritten.
            student = model.export(out / f'round_{iteration}.npz')
            (out / 'training_history.json').write_text(json.dumps(histories, indent=2) + '\n')
            if iteration < args.dagger_rounds:
                first = args.seed + args.train_episodes + iteration * args.dagger_episodes
                more_obs, more_targets = collect(
                    teacher, args.stage, not args.nominal,
                    range(first, first + args.dagger_episodes), student.predict)
                obs = np.concatenate([obs, more_obs])
                targets = np.concatenate([targets, more_targets])
        student = model.export(out / 'model.npz')
        with torch.no_grad():
            vobs = torch.from_numpy(validation[0])
            native = torch.cat([model(vobs[i:i+args.batch_size])
                                for i in range(0, len(vobs), args.batch_size)]).numpy()
        exported = student.predict(validation[0])
        max_error = float(np.max(abs(native - exported)))
        if max_error > 0.5001 / ACTION_MAX + 1e-6:
            raise AssertionError(f'PyTorch/NumPy export mismatch: {max_error}')
        report.update(train_samples=len(obs), validation_samples=len(vobs),
                      validation=error_metrics(validation[1], exported),
                      export_max_action_error=max_error, history=histories)
        np.savez_compressed(out / 'dataset.npz', obs=obs, targets=targets,
                            validation_obs=validation[0], validation_targets=validation[1])
        torch.save(dict(state_dict=model.state_dict(), width=args.width, bits=args.bits,
                        candidates=args.candidates), out / 'student.pt')
        (out / 'training_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    else:
        student = DiscreteController(args.student)
    if len(student.scale) != teacher.observation_space.shape[0]:
        raise ValueError('DWC observation dimension does not match teacher')
    print('Comparing paired held-out closed-loop episodes', flush=True)
    comparison, teacher_obs, student_obs = compare(
        teacher, student, args.stage, not args.nominal,
        range(test_start, test_start + args.test_episodes), out)
    report['comparison'] = comparison
    plot_comparison(out, comparison)
    # Actual states plus random integer lattice inputs and exact threshold boundaries.
    rng = np.random.default_rng(args.seed)
    state_vectors = np.concatenate([teacher_obs, student_obs])
    state_vectors = state_vectors[np.linspace(0, len(state_vectors)-1,
                                             min(256, len(state_vectors)), dtype=int)]
    random_q = rng.integers(-32767, 32768, size=(128, len(student.scale)))
    boundary_q = np.zeros((64, len(student.scale)), dtype=np.int64)
    for row in boundary_q:
        d = rng.integers(len(student.scale))
        row[d] = np.clip(rng.choice(student.thresholds[d]) + rng.integers(-1, 2), -32767, 32767)
    vectors = np.concatenate([state_vectors, random_q * student.scale, boundary_q * student.scale])
    report['rtl_vectors'] = export_rtl(student, out / 'rtl', vectors)
    report['rtl_simulation'] = 'not run'
    try:
        if args.rtl_sim:
            report['rtl_simulation'] = 'started; no successful result'
            report['rtl_simulation'] = simulate(out / 'rtl')
    finally:
        report['wall_seconds'] = time.monotonic() - start
        (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: comparison[k] for k in ('teacher', 'dwc',
          'action_error_on_teacher_states', 'action_error_on_dwc_states',
          'same_outcome_fraction')}, indent=2), flush=True)
    print(f"Report: {out / 'report.json'}\nRTL: {report['rtl_simulation']}", flush=True)


if __name__ == '__main__':
    main()
