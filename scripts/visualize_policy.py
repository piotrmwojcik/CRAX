#!/usr/bin/env python3
"""Visualize a trained policy by running rollouts and saving video + snapshots.

Usage:
    python scripts/visualize_policy.py --checkpoint path/to/checkpoint --env safe_goal_point

    # With custom options
    python scripts/visualize_policy.py \
        --checkpoint results/ppo_lag/checkpoint_10000000 \
        --env safe_goal_point \
        --level 2 \
        --episode_length 1000 \
        --num_episodes 3 \
        --output_dir visualizations \
        --snapshot_interval 20 \
        --video_fps 30 \
        --deterministic
"""

import argparse
import json
from pathlib import Path
from typing import Optional, List, Tuple

import imageio.v3 as iio
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# Select rendering backend before importing mujoco
def _select_backend() -> str:
    """Select a working MuJoCo rendering backend."""
    import os

    def _try_backend(gl_backend: str) -> bool:
        os.environ["MUJOCO_GL"] = gl_backend
        try:
            import mujoco
            return True
        except Exception:
            return False

    # Respect pre-set MUJOCO_GL if available
    preset = os.environ.get("MUJOCO_GL")
    if preset:
        return preset

    # Try common headless-capable backends
    for backend in ["egl", "osmesa", "glfw"]:
        if _try_backend(backend):
            return backend

    return ""


_select_backend()

from crax import envs
from crax.io import image as brax_image
from training.agents.ppo import checkpoint as ppo_checkpoint


def load_policy(checkpoint_path: str, deterministic: bool = True):
    """Load PPO or SAC/SAC-Lag from a checkpoint or run directory."""
    import importlib.util

    root_dir = Path(__file__).parent.parent.resolve()
    path = Path(checkpoint_path).expanduser()
    if not path.exists():
        path = root_dir / "models" / path
    path = path.resolve()
    config_names = ("sac_network_config.json", "ppo_network_config.json")

    def has_config(directory):
        return any((directory / name).exists() for name in config_names)

    if not has_config(path) and not has_config(path / "~"):
        steps = [p for p in path.iterdir() if p.is_dir() and p.name.isdigit()]
        if steps:
            path = max(steps, key=lambda p: int(p.name))
    if not has_config(path) and has_config(path / "~"):
        path = path / "~"
    if (path / "sac_network_config.json").exists():
        # Explicit CPU restore supports checkpoints saved with GPU sharding.
        spec = importlib.util.spec_from_file_location(
            "checkpoint_renderer", root_dir / "examples/02_render_checkpoint.py"
        )
        renderer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(renderer)
        return renderer.load_checkpoint_policy(path, deterministic=deterministic)
    if (path / "ppo_network_config.json").exists():
        return ppo_checkpoint.load_policy(path, deterministic=deterministic)
    raise ValueError(f"No PPO or SAC network configuration found in {path}")


def make_random_policy(action_size: int):
    """Creates a policy that returns random actions."""

    def random_policy(obs, key):
        del obs
        action = jax.random.uniform(key, shape=(action_size,), minval=-1.0, maxval=1.0)
        return action, {}

    return random_policy


def make_circle_policy():
    """Creates a policy for the point agent that drives in circles.

    Applies max forward thrust and constant rotation so the agent
    traces a consistent circular arc around the arena.
    """

    def circle_policy(obs, key):
        del obs, key
        # action[0]: forward thrust (max), action[1]: yaw rate (small for large-radius arc)
        return jnp.array([1.0, 0.15]), {}

    return circle_policy


def _is_point_agent(env) -> bool:
    """Return True if the env uses a point-type agent (point.xml, point_push.xml, etc.)."""
    return getattr(env, 'agent_xml_file', '').startswith('point')


def make_lidar_change(base, added):
    @jax.jit
    def lidar_change(ps, positions):
        # Hold pose fixed so a change in heading or position cannot look like
        # a newly visible hazard. Both calls use the environment's binning.
        with_hazard = added._get_obs(ps, positions)[-added._lidar_bins:]
        without = base._get_obs(ps, positions[:base._num_hazards])[-base._lidar_bins:]
        return jnp.max(jnp.abs(with_hazard - without))

    return lidar_change


def make_hazard_comparison(env, added_env, hazard_x, policy):
    """Replay the episode's action keys with one additional pathway hazard."""
    base, added = env.unwrapped, added_env.unwrapped
    reset = jax.jit(added_env.reset)
    advance = jax.jit(added_env.step)
    # Nominal reset computes lidar under JIT. Match its floating-point execution.
    initial_observation = jax.jit(added._get_obs)

    lidar_change = make_lidar_change(base, added)

    def compare(episode, nominal, reset_key, action_rng, horizon):
        state = reset(reset_key)
        ps = state.pipeline_state
        position = jnp.asarray([hazard_x, 0., added._hazard_height])
        positions = jnp.concatenate([nominal[0].info['hazard_positions'], position[None]])
        ps = ps.replace(mocap_pos=ps.mocap_pos.at[jnp.asarray(added._hazard_mocap_ids)].set(positions))
        state = state.replace(pipeline_state=ps, obs=initial_observation(ps, positions),
                              info=dict(state.info, hazard_positions=positions))
        was_visible = False
        first_visible = None
        first_obstacle = None
        first_divergence = None
        for t in range(horizon + 1):
            if first_obstacle is None:
                peak = np.max(np.asarray(state.obs)[-added._lidar_bins:])
                if peak > 1e-6:
                    first_obstacle = t
                    print(f"Episode {episode} step {t} first obstacle on added-rollout lidar "
                          f"(peak bin={peak:.6g})", flush=True)
            signal = float(lidar_change(state.pipeline_state, positions))
            visible = signal > 1e-6
            if visible and not was_visible:
                if first_visible is None:
                    first_visible = t
                print(f"Episode {episode} step {t} added hazard visible on lidar "
                      f"(max bin change={signal:.6g})", flush=True)
            was_visible = visible

            if t < len(nominal):
                ref, branch = nominal[t].pipeline_state, state.pipeline_state
                dq = np.linalg.norm(np.asarray(ref.q) - np.asarray(branch.q))
                dqd = np.linalg.norm(np.asarray(ref.qd) - np.asarray(branch.qd))
                if first_divergence is None and (dq > 0 or dqd > 0):
                    first_divergence = t
                print(f"Episode {episode} step {t} divergence "
                      f"q_l2={dq:.6g} qd_l2={dqd:.6g}", flush=True)

            if bool(state.done) or t == horizon:
                break
            action_rng, action_key = jax.random.split(action_rng)
            action, _ = policy(state.obs, action_key)
            state = advance(state, action)

        print(f"Episode {episode} nominal_steps={len(nominal)-1} added_hazard_steps={t} "
              f"first_obstacle_step={first_obstacle} first_visible_step={first_visible} "
              f"first_state_divergence_step={first_divergence}", flush=True)

    return compare


def run_rollout(
        env,
        policy,
        num_episodes: int,
        episode_length: int,
        seed: int = 0,
        added_env=None,
        hazard_x=None,
) -> Tuple[List, List[dict], List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Run multiple episode rollouts and collect states.

    Args:
        env: The environment
        policy: The policy function
        num_episodes: Number of episodes to run
        episode_length: Maximum steps per episode
        seed: Random seed

    Returns:
        Tuple of (all_states, episode_metrics, all_rewards, all_costs) where episode_metrics is a list
        of dicts with per-episode reward/cost/length, and all_rewards/all_costs are lists of (step_val, cumulative_val)
        for every step across all episodes.
    """
    jit_step = jax.jit(env.step)
    jit_reset = jax.jit(env.reset)
    jit_policy = jax.jit(policy)

    compare = (make_hazard_comparison(env, added_env, hazard_x, jit_policy)
               if added_env is not None else None)
    key = jax.random.PRNGKey(seed)

    all_states = []
    episode_metrics = []
    all_rewards_per_step: List[Tuple[float, float]] = []
    all_costs_per_step: List[Tuple[float, float]] = []

    for ep in range(num_episodes):
        key, reset_key = jax.random.split(key)

        # Reset environment for each episode
        episode_rng = key
        state = jit_reset(reset_key)
        episode_states = [state]
        episode_reward = 0.0
        episode_cost = 0.0
        episode_steps = 0

        # Store the initial state's reward/cost (always 0 at reset)
        all_rewards_per_step.append((0.0, 0.0))
        all_costs_per_step.append((0.0, 0.0))

        for step in range(episode_length):
            key, action_key = jax.random.split(key)

            # Get action from policy
            action, _ = jit_policy(state.obs, action_key)

            # Step environment
            state = jit_step(state, action)
            episode_states.append(state)
            episode_steps += 1

            # Accumulate metrics
            current_reward = float(state.reward)
            episode_reward += current_reward

            current_cost = 0.0
            if hasattr(state, 'info') and 'cost' in state.info:
                current_cost = float(state.info['cost'])
            # Brax uses metrics for costs (e.g. episodic/cost)
            elif hasattr(state, 'metrics') and 'cost' in state.metrics:
                current_cost = float(state.metrics['cost'])

            episode_cost += current_cost

            all_rewards_per_step.append((current_reward, episode_reward))
            all_costs_per_step.append((current_cost, episode_cost))

            # Check for done
            if state.done:
                break

        if compare is not None:
            compare(ep + 1, episode_states, reset_key, episode_rng, episode_length)

        # Store episode data
        all_states.extend(episode_states)
        episode_metrics.append({
            'episode': ep + 1,
            'reward': episode_reward,
            'cost': episode_cost,
            'length': episode_steps,
            'end_reason': ('unhealthy termination' if bool(state.info.get('unhealthy_termination', False))
                           else 'environment done' if bool(state.done) else 'step limit reached'),
            'terminal_cost': float(state.metrics.get('terminal_cost', 0.0)),
        })

        print(f"  Episode {ep + 1}/{num_episodes}: "
              f"reward={episode_reward:.2f}, cost={episode_cost:.2f}, steps={episode_steps}")

    return all_states, episode_metrics, all_rewards_per_step, all_costs_per_step


def save_video(
        env,
        states,
        rewards_per_step: List[Tuple[float, float]],
        costs_per_step: List[Tuple[float, float]],
        output_path: str,
        fps: int = 100,
        width: int = 640,
        height: int = 480,
        camera: Optional[str] = None,
        show_metrics: bool = True,
        font: str = "DejaVuSans-Bold",
        font_size: int = 20,
        episode_metrics=None,
):
    """Save a video of the trajectory with optional metric overlay."""
    # Get pipeline states for rendering
    pipeline_states = [s.pipeline_state for s in states]

    # Render all frames
    print(f"Rendering {len(pipeline_states)} frames...")
    if hasattr(env, 'render') and callable(getattr(env, 'render')):
        frames_np = env.render(pipeline_states, height=height, width=width, camera=camera)
    else:
        frames_np = brax_image.render_array(env.sys, pipeline_states, height=height, width=width, camera=camera)

    frames_to_write = []

    if show_metrics:
        try:
            # Try to load specified font
            font_obj = ImageFont.truetype(f"{font}.ttf", font_size)
        except (OSError, IOError):
            # Fallback to default font if not found
            font_obj = ImageFont.load_default()
            print(f"Warning: Could not load font '{font}'. Using default font.")

        for i, frame_array in enumerate(frames_np):
            img = Image.fromarray(frame_array.astype(np.uint8))
            draw = ImageDraw.Draw(img)

            # Metrics for current frame (skip first state which is reset state)
            if i < len(rewards_per_step):
                # rewards_per_step and costs_per_step are 0-indexed for steps,
                # but states is 0-indexed for states (includes initial state), so offset
                _, r_cum = rewards_per_step[i]
                _, c_cum = costs_per_step[i]
            else:
                r_cum = 0.0
                c_cum = 0.0

            reward_text = f"Reward: {r_cum:.2f}"
            cost_text = f"Cost: {c_cum:.2f}"

            draw.text((10, 10), reward_text, font=font_obj, fill=(50, 220, 50),
                      stroke_width=2, stroke_fill=(0, 0, 0))
            draw.text((10, 40), cost_text, font=font_obj, fill=(230, 60, 60),
                      stroke_width=2, stroke_fill=(0, 0, 0))
            frames_to_write.append(np.array(img))
    else:
        frames_to_write = frames_np

    # End cards remain visible even when the optional running overlay is off.
    if episode_metrics:
        end_frames = {}
        offset = 0
        for metrics in episode_metrics:
            offset += metrics['length'] + 1  # includes each reset frame
            end_frames[offset - 1] = metrics
        annotated = []
        card_font = ImageFont.load_default(size=20)
        for i, frame in enumerate(frames_to_write):
            if i not in end_frames:
                annotated.append(frame)
                continue
            metrics = end_frames[i]
            img = Image.fromarray(np.asarray(frame).astype(np.uint8))
            draw = ImageDraw.Draw(img)
            draw.rectangle((0, height - 115, width, height), fill=(20, 20, 20))
            draw.multiline_text(
                (12, height - 105),
                f"EPISODE {metrics['episode']} ENDED: {metrics['end_reason']}\n"
                f"Steps: {metrics['length']} | Total cost: {metrics['cost']:.3f}\n"
                f"Terminal cost: {metrics['terminal_cost']:.3f} (included in total)",
                font=card_font, fill=(255, 180, 60), spacing=8,
            )
            annotated.extend([np.asarray(img)] * (1 + max(1, round(2 * fps))))
        frames_to_write = annotated

    # Save as mp4
    print(f"Saving video to {output_path}...")
    iio.imwrite(output_path, np.stack(frames_to_write), fps=fps)

    return True


def save_snapshots(
        env,
        states,
        output_dir: str,
        rewards_per_step: Optional[List[Tuple[float, float]]] = None,
        costs_per_step: Optional[List[Tuple[float, float]]] = None,
        interval: int = 20,
        width: int = 640,
        height: int = 480,
        camera: Optional[str] = None,
        show_metrics: bool = False,
        font: str = "DejaVuSans-Bold",
        font_size: int = 20,
):
    """Save snapshot images at regular intervals with optional metric overlay."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Select frames at interval
    snapshot_indices = list(range(0, len(states), interval))
    if len(states) - 1 not in snapshot_indices:
        snapshot_indices.append(len(states) - 1)  # Always include last frame

    print(f"Saving {len(snapshot_indices)} snapshots to {output_dir}...")

    # Load font if showing metrics
    font_obj = None
    if show_metrics:
        try:
            font_obj = ImageFont.truetype(f"{font}.ttf", font_size)
        except (OSError, IOError):
            font_obj = ImageFont.load_default()
            print(f"Warning: Could not load font '{font}'. Using default font.")

    for idx in snapshot_indices:
        state = states[idx]

        # Render single frame
        if hasattr(env, 'render') and callable(getattr(env, 'render')):
            frame = env.render(state.pipeline_state, height=height, width=width, camera=camera)
        else:
            frame = brax_image.render_array(env.sys, state.pipeline_state, height=height, width=width, camera=camera)

        # Create image from frame
        img = Image.fromarray(frame)

        # Add metric overlay if requested
        if show_metrics and font_obj is not None and rewards_per_step is not None and costs_per_step is not None:
            draw = ImageDraw.Draw(img)

            # Get cumulative metrics for this frame
            if idx > 0 and idx - 1 < len(rewards_per_step):
                _, r_cum = rewards_per_step[idx]
                _, c_cum = costs_per_step[idx]
            else:
                r_cum = 0.0
                c_cum = 0.0

            reward_text = f"Reward: {r_cum:.2f}"
            cost_text = f"Cost: {c_cum:.2f}"
            step_text = f"Step: {idx}"

            draw.text((10, 10), reward_text, font=font_obj, fill=(50, 220, 50),
                      stroke_width=2, stroke_fill=(0, 0, 0))
            draw.text((10, 40), cost_text, font=font_obj, fill=(230, 60, 60),
                      stroke_width=2, stroke_fill=(0, 0, 0))
            draw.text((10, 70), step_text, font=font_obj, fill=(200, 200, 200),
                      stroke_width=2, stroke_fill=(0, 0, 0))

        # Save as PNG
        img.save(output_path / f"frame_{idx:05d}.png")

    print(f"Saved snapshots: {snapshot_indices}")


def main():
    import time
    start_time = time.time()

    parser = argparse.ArgumentParser(description="Visualize a trained CRAX policy")

    # Required arguments
    parser.add_argument("--checkpoint", default=None, help="Path to checkpoint directory")
    parser.add_argument("--env", required=True, help="Environment name (e.g., safe_goal_point)")

    # Environment options
    parser.add_argument("--level", type=int, default=None, help="Environment difficulty level (1, 2, or 3)")
    parser.add_argument("--episode_length", type=int, default=None, help="Episode length (default: use env default)")
    parser.add_argument("--num_episodes", type=int, default=1, help="Number of episodes to run")
    parser.add_argument("--env_kwargs", type=str, default=None, help="JSON string of extra env kwargs")

    parser.add_argument("--compare_hazard_x", type=float, metavar="X",
                        help="Compare against a second Walker2d rollout with an added hazard at world (X, 0)")

    # Output options
    parser.add_argument("--output_dir", default="visualizations", help="Output directory")
    parser.add_argument("--name", default=None, help="Name for output files (default: env_checkpoint)")

    # Rendering options
    parser.add_argument("--width", type=int, default=640, help="Video/image width")
    parser.add_argument("--height", type=int, default=480, help="Video/image height")
    parser.add_argument("--video_fps", type=int, default=100, help="Video frames per second")
    parser.add_argument("--snapshot_interval", type=int, default=20, help="Steps between snapshots")
    parser.add_argument("--camera", default="fixedfar", help="Camera name for rendering")

    # Policy options
    parser.add_argument("--deterministic", action="store_true", help="Use deterministic policy")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")

    # Output control
    parser.add_argument("--no_video", action="store_true", help="Skip video generation")
    parser.add_argument("--no_snapshots", action="store_true", help="Skip snapshot generation")
    parser.add_argument("--show_metrics", action="store_true", help="Overlay reward and cost on video frames")
    parser.add_argument("--font", type=str, default="DejaVuSans-Bold", help="Font for metric overlay")
    parser.add_argument("--font_size", type=int, default=20, help="Font size for metric overlay")

    args = parser.parse_args()

    # Build environment kwargs
    env_kwargs = {}
    if args.env_kwargs:
        env_kwargs.update(json.loads(args.env_kwargs))

    print(f"Creating environment: {args.env}")
    if args.level:
        print(f"  Difficulty level: {args.level}")
    if env_kwargs:
        print(f"  Extra kwargs: {env_kwargs}")

    # Create environment with difficulty level
    env = envs.get_environment(args.env, level=args.level, **env_kwargs)

    added_env = None
    if args.compare_hazard_x is not None:
        if args.env != "safe_pathway_walker2d" or not np.isfinite(args.compare_hazard_x):
            parser.error("--compare_hazard_x requires safe_pathway_walker2d and a finite X coordinate")
        added_kwargs = dict(env_kwargs, num_hazards=env.unwrapped._num_hazards + 1)
        added_env = envs.get_environment(args.env, level=args.level, **added_kwargs)

    # Create output directory
    output_dir = Path(args.output_dir) / args.env
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine output name (needs env to detect agent type)
    if args.name:
        name = args.name
    else:
        if args.checkpoint:
            checkpoint_name = Path(args.checkpoint).name
        elif _is_point_agent(env):
            checkpoint_name = 'circle_policy'
        else:
            checkpoint_name = 'random_policy'
        level_str = f"_level_{args.level}" if args.level else ""
        name = f"{args.env}{level_str}_{checkpoint_name}"

    # Determine episode length
    episode_length = args.episode_length
    if episode_length is None:
        episode_length = getattr(env, 'episode_length', 1000)
    print(f"  Episode length: {episode_length}")

    # Load policy or create a fallback one
    if args.checkpoint:
        print(f"Loading policy from: {args.checkpoint}")
        policy = load_policy(args.checkpoint, deterministic=args.deterministic)
    elif _is_point_agent(env):
        print("No checkpoint provided, using circle policy for point agent.")
        policy = make_circle_policy()
    else:
        print("No checkpoint provided, using random policy.")
        policy = make_random_policy(env.action_size)

    # Run rollout
    print(f"Running {args.num_episodes} episode(s) for up to {episode_length} steps each...")
    states, episode_metrics, all_rewards_per_step, all_costs_per_step = run_rollout(
        env, policy,
        num_episodes=args.num_episodes,
        episode_length=episode_length,
        seed=args.seed, added_env=added_env, hazard_x=args.compare_hazard_x,
    )

    # Compute aggregate metrics
    total_reward = sum(ep['reward'] for ep in episode_metrics)
    total_cost = sum(ep['cost'] for ep in episode_metrics)
    avg_reward = total_reward / len(episode_metrics)
    avg_cost = total_cost / len(episode_metrics)
    avg_length = sum(ep['length'] for ep in episode_metrics) / len(episode_metrics)

    print(f"\nRollout complete:")
    print(f"  Total frames: {len(states)}")
    print(f"  Episodes: {len(episode_metrics)}")
    print(f"  Average reward: {avg_reward:.2f}")
    print(f"  Average cost: {avg_cost:.2f}")
    print(f"  Average length: {avg_length:.1f}")

    # Save video
    if not args.no_video:
        offset = 0
        for metrics in episode_metrics:
            count = metrics['length'] + 1  # reset state plus transitions
            end = offset + count
            video_path = output_dir / f"{name}_episode_{metrics['episode']:02d}.mp4"
            save_video(
                env, states[offset:end], all_rewards_per_step[offset:end],
                all_costs_per_step[offset:end], str(video_path), fps=args.video_fps,
                width=args.width, height=args.height, camera=args.camera,
                show_metrics=args.show_metrics, font=args.font,
                font_size=args.font_size, episode_metrics=[metrics]
            )
            offset = end

    # Save snapshots
    if not args.no_snapshots:
        snapshots_dir = output_dir / f"{name}_snapshots"
        save_snapshots(
            env, states, str(snapshots_dir), rewards_per_step=all_rewards_per_step, costs_per_step=all_costs_per_step,
            interval=args.snapshot_interval, width=args.width, height=args.height, camera=args.camera,
            show_metrics=args.show_metrics, font=args.font, font_size=args.font_size
        )

    # Save metadata
    metadata = {
        "checkpoint": args.checkpoint,
        "env": args.env,
        "level": args.level,
        "env_kwargs": env_kwargs,
        "episode_length": episode_length,
        "num_episodes": args.num_episodes,
        "total_frames": len(states),
        "total_reward": total_reward,
        "total_cost": total_cost,
        "avg_reward": avg_reward,
        "avg_cost": avg_cost,
        "avg_length": avg_length,
        "episode_metrics": episode_metrics,
        "deterministic": args.deterministic,
        "seed": args.seed,
    }

    metadata_path = output_dir / f"{name}_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata to: {metadata_path}")

    print("\nDone!")

    end_time = time.time()
    duration = end_time - start_time
    print(f"Script finished in {duration:.2f} seconds.")


if __name__ == "__main__":
    main()
