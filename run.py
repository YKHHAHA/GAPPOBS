"""Unified training and evaluation entry point for GAPPO+BS, ablations, and baselines.

Usage examples:
  # List all available model and baseline configuration files
  python run.py list-configs

  # Train GAPPO on DC IEEE-39 with a user-chosen integer seed (default: 0)
  python run.py train --config configs/gappo/dc39_gappo.json --output runs/dc39_gappo --seed 0 --device cuda

  # Train multiple runs sequentially with user-specified seeds
  python run.py train --config configs/gappo/dc39_gappo.json --output runs/dc39_gappo --seeds 0,1,2,3,4 --device cuda

  # Train any external baseline (GRNN, Islanding, GCAPS, Q-learning, R-DQN, SAC, TD3)
  python run.py train --config configs/baselines/dc39_gcaps.json --output runs/dc39_gcaps --seed 0 --device cpu

  # Evaluate a trained GAPPO checkpoint with policy-guided beam search (budget 2,446, width 1,200)
  python run.py evaluate --run runs/dc39_gappo/run_0 --output eval/dc39_gappo/run_0 --decoder beam --budget 2446 --width 1200

  # Evaluate a baseline or GAPPO sampling policy
  python run.py evaluate --run runs/dc39_gcaps/run_0 --output eval/dc39_gcaps/run_0 --decoder sample --budget 2446 --eval-seeds 0,1,2
"""
import argparse
import importlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OFF_POLICY_METHODS = {'qlearning', 'r-dqn', 'sac', 'td3'}


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def training_module(method):
    key = method.lower()
    if key == 'grnn':
        return 'gappo_revision.train_grnn'
    if key in OFF_POLICY_METHODS:
        return 'gappo_revision.train_offpolicy'
    return 'gappo_revision.train'


def strip_metadata(cfg):
    clean = dict(cfg)
    clean.pop('evaluation_defaults', None)
    return clean


def cmd_list_configs(_args):
    cfg_root = ROOT / 'configs'
    for group in ('gappo', 'ablations', 'baselines'):
        files = sorted((cfg_root / group).glob('*.json'))
        print(f'=== {group} ({len(files)} configs) ===')
        for f in files:
            print(f'  configs/{group}/{f.name}')


def cmd_train(args):
    template = load_json(args.config)
    if args.seeds:
        seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
    else:
        seeds = [int(args.seed)]
    out_root = Path(args.output)
    train_fn = importlib.import_module(training_module(template['method'])).train
    for idx, seed in enumerate(seeds):
        run_dir = out_root / f'run_{idx}' if len(seeds) > 1 or args.seeds else out_root / f'run_{seed}'
        if run_dir.exists() and any(run_dir.iterdir()) and not args.resume:
            raise FileExistsError(f'Output directory is not empty: {run_dir} (pass --resume or choose a new output path)')
        cfg = strip_metadata(template)
        cfg['seed'] = seed
        if args.device is not None:
            cfg['device'] = args.device
        print(f'Training {cfg["method"]} ({cfg["physics"].upper()}-{cfg["case"]}) -> {run_dir}', flush=True)
        train_fn(cfg, str(run_dir), resume=args.resume)


def cmd_evaluate(args):
    run_dir = Path(args.run)
    cfg = load_json(run_dir / 'config.json')
    method = cfg['method'].lower()
    if args.decoder == 'beam' and method != 'gappo':
        raise ValueError('Beam search decoder is for GAPPO; use --decoder sample for baselines or PPO ablation.')

    if args.eval_seeds:
        eval_seeds = [int(s.strip()) for s in args.eval_seeds.split(',') if s.strip()]
    else:
        eval_seeds = [int(args.eval_seed)]

    if method == 'grnn':
        eval_fn = importlib.import_module('gappo_revision.evaluate_grnn').evaluate
        for idx, eseed in enumerate(eval_seeds):
            out_dir = Path(args.output) / f'grnn_eval_{idx}'
            print(f'Evaluating GRNN -> {out_dir}', flush=True)
            eval_fn(
                run=str(run_dir),
                output=str(out_dir),
                budget=args.budget,
                seed=eseed,
                device=args.device,
                cuts=str(args.budget),
                capacity_multiplier=args.capacity_multiplier,
            )
        return

    eval_fn = importlib.import_module('gappo_revision.evaluate').evaluate
    if args.decoder == 'beam':
        out_dir = Path(args.output) / f'beam_w{args.width}'
        print(f'Evaluating {cfg["method"]} beam (width={args.width}, budget={args.budget}) -> {out_dir}', flush=True)
        eval_fn(
            run=str(run_dir),
            output=str(out_dir),
            decoder='beam',
            budget=args.budget,
            seed=eval_seeds[0],
            width=args.width,
            score=args.score,
            device=args.device,
            cuts=str(args.budget),
            capacity_multiplier=args.capacity_multiplier,
        )
    else:
        for idx, eseed in enumerate(eval_seeds):
            out_dir = Path(args.output) / f'sample_eval_{idx}'
            print(f'Evaluating {cfg["method"]} sample (budget={args.budget}) -> {out_dir}', flush=True)
            eval_fn(
                run=str(run_dir),
                output=str(out_dir),
                decoder='sample',
                budget=args.budget,
                seed=eseed,
                width=args.width,
                score=args.score,
                device=args.device,
                cuts=str(args.budget),
                capacity_multiplier=args.capacity_multiplier,
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description='GAPPO+BS and baseline code entry point')
    sub = parser.add_subparsers(dest='command', required=True)

    p_ls = sub.add_parser('list-configs', help='List all configuration files under configs/')
    p_ls.set_defaults(func=cmd_list_configs)

    p_tr = sub.add_parser('train', help='Train GAPPO, PPO ablation, or any external baseline')
    p_tr.add_argument('--config', required=True, help='Path to JSON config under configs/')
    p_tr.add_argument('--output', required=True, help='Output directory root')
    p_tr.add_argument('--seed', type=int, default=0, help='Integer random seed (default: 0)')
    p_tr.add_argument('--seeds', type=str, default=None, help='Optional comma-separated list of integer seeds')
    p_tr.add_argument('--device', choices=['cpu', 'cuda'], default=None)
    p_tr.add_argument('--resume', action='store_true', help='Resume from existing checkpoint if present')
    p_tr.set_defaults(func=cmd_train)

    p_ev = sub.add_parser('evaluate', help='Evaluate a trained checkpoint under a fixed interaction budget')
    p_ev.add_argument('--run', required=True, help='Trained checkpoint directory containing config.json & checkpoint.pt')
    p_ev.add_argument('--output', required=True, help='Evaluation output directory')
    p_ev.add_argument('--decoder', choices=['beam', 'sample'], default='beam')
    p_ev.add_argument('--budget', type=int, default=2446)
    p_ev.add_argument('--width', type=int, default=1200)
    p_ev.add_argument('--score', choices=['log_probability', 'realized_loss'], default='log_probability')
    p_ev.add_argument('--eval-seed', type=int, default=0, help='Integer evaluation seed (default: 0)')
    p_ev.add_argument('--eval-seeds', type=str, default=None, help='Optional comma-separated list of evaluation seeds')
    p_ev.add_argument('--capacity-multiplier', type=float, default=None, help='Override line capacity multiplier (e.g. 0.8 or 1.2)')
    p_ev.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p_ev.set_defaults(func=cmd_evaluate)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
