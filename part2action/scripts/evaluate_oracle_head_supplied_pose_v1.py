"""Evaluate the GT-pose-trained visual Transformer with a supplied static grasp goal.

Read-only use of results/diagnostics/visual_oracle_pose_20261110_01 (plan, frozen
sources, oracle_pose checkpoint, oracle references). Outputs go to a fresh study.

Goal sources:
  gt       GT reference goal, optionally perturbed by a fixed-magnitude position offset
           and/or a fixed-angle world-frame rotation (direction/axis deterministic per trial).
  learned  Cascade: the grounded_visual_pose_v1 pose head is run once on the first
           observation; its world pose and predicted applicability (>0.5) become the
           static goal. No GT pose, phase or validity is used.
"""
from __future__ import annotations
import argparse
from pathlib import Path

from run_visual_oracle_pose_v1 import ROOT, read, dump, sha, verify, oracle_path

ORACLE_ROOT = Path('/p/part2action/results/diagnostics/visual_oracle_pose_20261110_01')
IDENTITY_GOAL = [0., 0., 0., 1., 0., 0., 0.]


def perturb(goal, index, pos_noise_m, rot_noise_deg, noise_seed):
    import numpy as np
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng([noise_seed, index])
    direction = rng.normal(size=3); direction /= np.linalg.norm(direction)
    axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
    goal = np.asarray(goal, dtype=float)
    rotation = Rotation.from_rotvec(axis * np.radians(rot_noise_deg)) * Rotation.from_quat(goal[:4])
    return rotation.as_quat().tolist() + (goal[4:] + pos_noise_m * direction).tolist()


def goal_error(goal, reference):
    import numpy as np
    from scipy.spatial.transform import Rotation
    goal, reference = np.asarray(goal, float), np.asarray(reference, float)
    angle = (Rotation.from_quat(goal[:4]) * Rotation.from_quat(reference[:4]).inv()).magnitude()
    return dict(position_m=float(np.linalg.norm(goal[4:] - reference[4:])), rotation_deg=float(np.degrees(angle)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--goal-source', choices=('gt', 'learned'), required=True)
    parser.add_argument('--pos-noise-m', type=float, default=0.)
    parser.add_argument('--rot-noise-deg', type=float, default=0.)
    parser.add_argument('--noise-seed', type=int, default=0)
    parser.add_argument('--grounded-config', type=Path)
    parser.add_argument('--grounded-ckpt', type=Path)
    parser.add_argument('--grounded-ckpt-sha256')
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--trial-indices', type=int, nargs='+', help='Explicit smoke subset only')
    args = parser.parse_args()
    if args.goal_source == 'learned' and not (args.grounded_config and args.grounded_ckpt and args.grounded_ckpt_sha256):
        parser.error('learned goals need --grounded-config, --grounded-ckpt and --grounded-ckpt-sha256')
    if args.goal_source == 'learned' and (args.pos_noise_m or args.rot_noise_deg):
        parser.error('Noise applies to GT goals only')
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError('Use a fresh per-shard output directory')

    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from scipy.spatial.transform import Rotation
    from _common import load_yaml, resolve_paths
    import train_visual_pose_v1 as train
    import rollout_partgym as rollout
    from generate_logged_references import native_classes
    if not torch.cuda.is_available():
        raise RuntimeError('Use a Slurm GPU allocation')
    device = torch.device('cuda')

    plan = read(ORACLE_ROOT/'plan.json'); verify(ORACLE_ROOT, plan)
    checkpoint = ORACLE_ROOT/'models'/'oracle_pose'/'last.pt'
    checkpoint_sha = sha(checkpoint)
    if read(checkpoint.parent/'completed.json')['checkpoint_sha256'] != checkpoint_sha:
        raise RuntimeError('Oracle-pose checkpoint changed')
    cfg = resolve_paths(load_yaml(plan['configs']['oracle_pose']), train.ROOT)
    model = train.build_model(cfg).cuda()
    missing, unexpected = model.load_state_dict(
        torch.load(checkpoint, map_location='cpu', weights_only=False)['model'], strict=False)
    if unexpected or any(not k.startswith(('visual.model.', 'text.model.')) for k in missing):
        raise ValueError('Oracle-pose checkpoint lacks policy weights')
    model.eval()

    grounded = None
    if args.goal_source == 'learned':
        if sha(args.grounded_ckpt) != args.grounded_ckpt_sha256:
            raise RuntimeError('Grounded checkpoint hash mismatch')
        from _common import ROOT as COMMON_ROOT
        from evaluate_grounded_visual_pose_v1 import load_model as load_grounded
        gcfg = resolve_paths(load_yaml(args.grounded_config), COMMON_ROOT)
        gcfg['model']['text_device'] = 'cuda'
        grounded = load_grounded(gcfg, args.grounded_ckpt, device)

    env_cls = rollout._load_partgym_env(ROOT/'PartInstruct')
    _, planner_cls = native_classes()
    simcfg = OmegaConf.load(ROOT/'PartInstruct/PartInstruct/PartGym/config/config_oracle.yaml')
    simcfg.data_root = plan['config']['data_root']; simcfg.device = 'cpu'
    fullcfg = OmegaConf.load(ROOT/'PartInstruct/PartInstruct/PartGym/config/config.yaml')
    rollout.configure_partgym_agentview_pcd(simcfg, fullcfg)

    indices = args.trial_indices if args.trial_indices else range(args.shard_index, len(plan['trials']), args.shards)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(goal_source=args.goal_source, pos_noise_m=args.pos_noise_m, rot_noise_deg=args.rot_noise_deg,
                    noise_seed=args.noise_seed, oracle_checkpoint_sha256=checkpoint_sha,
                    grounded_checkpoint_sha256=args.grounded_ckpt_sha256, shards=args.shards,
                    shard_index=args.shard_index, trial_indices=list(indices))
    dump(args.out_dir/'settings.json', settings)
    records = []
    for index in indices:
        trial = plan['trials'][index]; scenario = plan['scenarios'][trial['scenario_index']]
        ref = read(oracle_path(ORACLE_ROOT, index)) if oracle_path(ORACLE_ROOT, index).exists() else None
        available = bool(ref and ref['status'] == 'completed')
        base = dict(trial_index=index, **trial, obj_class=scenario['obj_class'],
                    ep_id=scenario['episode']['ep_id'], oracle_available=available, **settings)
        if args.goal_source == 'gt' and trial['needs_grasp_pose'] and not available:
            record = dict(status='blocked_missing_oracle', **base)
            records.append(record); dump(args.out_dir/f'trial_{index:03d}.json', record); continue
        tracker = {'phase': 0, 'grasp_acquired': False, 'initial_phase_last_grasp': False, 'grasp_steps': []}
        part = scenario['episode']['chain_params'][0]['params'].get('part_grasp', '')
        goal_info = {}
        if args.goal_source == 'gt':
            goal_list = ref['goal_pose'] if available else IDENTITY_GOAL
            if available:
                goal_list = perturb(goal_list, index, args.pos_noise_m, args.rot_noise_deg, args.noise_seed)
            goal_state = dict(goal=torch.tensor(goal_list, device=device, dtype=torch.float32).reshape(1, 7),
                              valid=torch.tensor([float(available)], device=device))
        else:
            goal_state = {}

        class MonitoredEnv(env_cls):
            def reset(self, *values, **kwargs):
                obs = super().reset(*values, **kwargs)
                if available:
                    from diagnostics.execution_trace import physical_state
                    state = physical_state(self)
                    for key in ('tcp_xyzw_xyz', 'robot_q', 'object_xyz', 'object_xyzw'):
                        np.testing.assert_allclose(state[key], ref['initial_state'][key], atol=1e-6, rtol=0)
                return obs

            def step(self, action, *values, **kwargs):
                result = super().step(action, *values, **kwargs)
                if trial['needs_grasp_pose'] and tracker['phase'] == 0:
                    before = self.world.sim_time
                    grasp = bool(planner_cls.predicate_grasping(self, part_name=part)) and float(action[6]) <= .02
                    if self.world.sim_time != before:
                        raise ValueError('Read-only grasp scoring advanced physics')
                    tracker['grasp_acquired'] |= grasp
                    tracker['initial_phase_last_grasp'] = grasp
                    tracker['grasp_steps'].append(grasp)
                return result

        class Policy(torch.nn.Module):
            use_action_deltas = model.use_action_deltas

            def forward(self, rgb, instructions, **kwargs):
                if not goal_state:  # learned cascade: one prediction on the first observation
                    g = grounded(rgb, instructions, **kwargs)
                    position = g['predicted_pose_position_world'][0].float().cpu().numpy()
                    rotation = g['predicted_pose_rotation_world'][0].float().cpu().numpy()
                    applicability = float(g['pose_applicability_logits'][0].float().sigmoid())
                    goal_list = Rotation.from_matrix(rotation).as_quat().tolist() + position.tolist()
                    valid = applicability > .5
                    goal_state.update(goal=torch.tensor(goal_list if valid else IDENTITY_GOAL, device=device,
                                                        dtype=torch.float32).reshape(1, 7),
                                      valid=torch.tensor([float(valid)], device=device))
                    goal_info.update(predicted_goal=goal_list, predicted_applicability=applicability,
                                     predicted_valid=valid)
                out = model(rgb, instructions, goal_pose=goal_state['goal'], goal_valid=goal_state['valid'], **kwargs)
                tracker['phase'] = int(out['predicted_phase'][0])
                return out

        try:
            result = rollout.rollout_one(env_cls=MonitoredEnv, model=Policy(), model_cfg=cfg, partgym_cfg=simcfg,
                config_path=Path(plan['configs']['oracle_pose']), obj_class=scenario['obj_class'],
                task_type=scenario['task_type'], split='test1', trial_index=index, episode_seed=trial['seed'],
                device=device, max_steps=plan['config']['evaluation']['max_steps'], execute_steps=1, record=False,
                gif_fps=10., gif_width=400., gif_every_n=2, diagnostics=False, predicate_diagnostics=False,
                contact_diagnostics=False, diagnostic_every=20, termination_mode='legacy', min_phase_cycles=2,
                out_dir=args.out_dir, selected_episode=scenario['episode'])
            used = goal_state['goal'][0].cpu().tolist()
            if available and float(goal_state['valid'][0]) > 0:
                goal_info['used_goal_error_vs_gt'] = goal_error(used, ref['goal_pose'])
            record = dict(status='completed', **base, goal_used=used, goal_valid_used=float(goal_state['valid'][0]),
                          **goal_info, grasp=tracker, **result)
        except Exception as error:
            record = dict(status='runtime_error', **base, error=repr(error))
        records.append(record)
        dump(args.out_dir/f'trial_{index:03d}.json', record)
    completed = [r for r in records if r['status'] == 'completed']
    grasp_rows = [r for r in completed if r['needs_grasp_pose']]
    dump(args.out_dir/'summary.json', dict(**settings, planned=len(records), completed=len(completed),
        blocked=sum(r['status'] == 'blocked_missing_oracle' for r in records),
        unknown=sum(r['status'] == 'runtime_error' for r in records),
        completed_task_successes=sum(bool(r['success']) for r in completed), grasp_trials=len(grasp_rows),
        grasp_acquired=sum(r['grasp']['grasp_acquired'] for r in grasp_rows),
        initial_phase_end_grasp=sum(r['grasp']['initial_phase_last_grasp'] for r in grasp_rows),
        note='Runtime errors are unknown, not failures. Pair with visual_oracle_pose_20261110_01 by trial_index.'))


if __name__ == '__main__':
    main()
