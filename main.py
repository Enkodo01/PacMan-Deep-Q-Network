import argparse
import multiprocessing as mp
import os
import queue
import time
import traceback
from collections import defaultdict
from multiprocessing import Queue as mp_Queue

import numpy as np
import pygame
import torch.optim as optim

from ai_agent import DQNAgent, QLearningAgent, RuleBasedAgent
from game import GameState, PacmanGame


# ----------------------------------------------------------------------
# Q-Learning workers (multi-process)
# ----------------------------------------------------------------------

def worker_qlearning(worker_id, experience_queue, q_table_queue, stop_event,
                     max_steps_per_episode=5000):
    print(f"[Worker {worker_id}] starting...")
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"

    try:
        env = GameState(training_mode=True)
        local_agent = QLearningAgent()
        print(f"[Worker {worker_id}] environment and agent ready.")

        episode = 0
        while not stop_event.is_set():
            # Pick up the latest Q-table from the trainer if one is waiting.
            if not q_table_queue.empty():
                try:
                    payload = q_table_queue.get_nowait()
                    if isinstance(payload, dict):
                        local_agent.epsilon = payload.pop("epsilon", local_agent.epsilon)
                        valid_entries = {
                            k: v for k, v in payload.items()
                            if isinstance(v, np.ndarray) and v.shape == (local_agent.action_size,)
                        }
                        local_agent.q_table = defaultdict(
                            lambda: np.zeros(local_agent.action_size, dtype=np.float32)
                        )
                        local_agent.q_table.update(valid_entries)
                except queue.Empty:
                    pass
                except Exception as e:
                    print(f"[Worker {worker_id}] error while reading Q-table: {e}")
                    traceback.print_exc()

            env.reset()
            done = False
            episode_steps = 0
            total_reward = 0
            info = {}

            while not done:
                if stop_event.is_set():
                    break

                # Snapshot the simplified state BEFORE we step the env.
                s_prev = local_agent._simplify_state(env)
                action = local_agent.get_action(None, env)
                _, reward, done, info = env.update(action)
                s_next = local_agent._simplify_state(env)
                total_reward += reward

                try:
                    experience_queue.put((s_prev, action, reward, s_next, done), timeout=2.0)
                except queue.Full:
                    print(f"[Worker {worker_id}] experience queue full.")
                    time.sleep(0.1)

                episode_steps += 1
                if episode_steps > max_steps_per_episode:
                    print(f"[Worker {worker_id}] episode {episode + 1} exceeded "
                          f"{max_steps_per_episode} steps. Forcing done.")
                    done = True

            if not stop_event.is_set():
                episode += 1
                if episode % 20 == 0:
                    print(f"[Worker {worker_id}] episode {episode} done. "
                          f"score={info.get('score', 'N/A')}, "
                          f"total_reward={total_reward:.1f}, steps={episode_steps}")

    except Exception as e:
        print(f"[Worker {worker_id}] CRITICAL ERROR: {e}")
        traceback.print_exc()
    finally:
        print(f"[Worker {worker_id}] stopping.")


def train_parallel_qlearning(num_workers=4, episodes=1000, target_experiences=None):
    print(f"\n--- Parallel Q-Learning training ({num_workers} workers) ---")
    if target_experiences is None:
        target_experiences = episodes * 200
        print(f"No experience target provided. Aiming for ~{target_experiences} "
              f"(based on {episodes} master episodes).")
    else:
        print(f"Aiming for {target_experiences} experiences.")

    experience_queue = mp_Queue(maxsize=30000)
    q_table_queue = mp_Queue(maxsize=num_workers + 2)
    stop_event = mp.Event()
    agent = QLearningAgent()
    print(f"Master agent ready. epsilon={agent.epsilon:.4f}, lr={agent.learning_rate}")

    workers = []
    for i in range(num_workers):
        p = mp.Process(target=worker_qlearning,
                       args=(i, experience_queue, q_table_queue, stop_event, 6000))
        p.daemon = True
        p.start()
        workers.append(p)
    print(f"{num_workers} Q-Learning workers spawned.")

    experiences_processed = 0
    last_sync = 0
    last_log = 0
    last_save = -1
    start_time = time.time()
    last_log_time = start_time
    last_experience_time = start_time
    sync_interval = 1500
    log_interval = 5000
    save_freq_exp = 50000

    try:
        while experiences_processed < target_experiences:
            try:
                s_prev, action, reward, s_next, done = experience_queue.get(timeout=10.0)
                last_experience_time = time.time()

                # Apply the Q-update directly on the master table.
                td_target = reward + agent.gamma * float(np.max(agent.q_table[s_next])) * (1 - int(done))
                current = agent.q_table[s_prev][action]
                agent.q_table[s_prev][action] = current + agent.learning_rate * (td_target - current)
                experiences_processed += 1

                if experiences_processed - last_sync >= sync_interval:
                    snapshot = dict(agent.q_table)
                    snapshot["epsilon"] = agent.epsilon
                    while not q_table_queue.empty():
                        try:
                            q_table_queue.get_nowait()
                        except Exception:
                            break
                    try:
                        q_table_queue.put(snapshot, timeout=1.0)
                    except queue.Full:
                        print("WARNING: q_table_queue full during sync.")
                    last_sync = experiences_processed
                    agent._decay_epsilon()

                if experiences_processed - last_log >= log_interval:
                    elapsed_total = time.time() - start_time
                    elapsed_interval = time.time() - last_log_time
                    in_interval = experiences_processed - last_log
                    speed = in_interval / elapsed_interval if elapsed_interval > 0 else 0
                    print(f"--- QL exp: {experiences_processed}/{target_experiences} | "
                          f"speed: {speed:.1f} exp/s | "
                          f"epsilon: {agent.epsilon:.4f} | "
                          f"|Q|: {len(agent.q_table)} | "
                          f"elapsed: {elapsed_total:.1f}s")
                    last_log = experiences_processed
                    last_log_time = time.time()

                if experiences_processed % save_freq_exp == 0 and experiences_processed > last_save:
                    save_path = f"models/qlearning_agent_parallel_{experiences_processed}.pkl"
                    print(f"\nSaving Q-Learning model -> {save_path}")
                    os.makedirs("models", exist_ok=True)
                    agent.save(save_path)
                    last_save = experiences_processed

            except queue.Empty:
                idle = time.time() - last_experience_time
                alive = sum(1 for p in workers if p.is_alive())
                print(f"Experience queue empty (idle {idle:.1f}s). Workers alive: {alive}/{num_workers}")
                if alive == 0 and experiences_processed > 0:
                    print("ERROR: no workers alive; aborting.")
                    break
                if idle > 60:
                    print("ERROR: no experience in >60s; aborting.")
                    break
                time.sleep(1.0)

        if experiences_processed >= target_experiences:
            print(f"\nReached Q-Learning experience target ({target_experiences}).")
        else:
            print(f"\nExited Q-Learning loop early: {experiences_processed}/{target_experiences}.")

    except KeyboardInterrupt:
        print("\nQ-Learning training interrupted by user.")
    except Exception as e:
        print(f"\nFATAL: Q-Learning training: {e}")
        traceback.print_exc()
    finally:
        _shutdown_workers(workers, stop_event, [experience_queue, q_table_queue], label="QL")
        os.makedirs("models", exist_ok=True)
        final_path = f"models/qlearning_agent_parallel_final_{experiences_processed}.pkl"
        try:
            agent.save(final_path)
        except Exception as e:
            print(f"Could not save final Q-Learning model: {e}")
    print("--- Parallel Q-Learning training done ---")
    return agent


# ----------------------------------------------------------------------
# DQN workers (multi-process)
# ----------------------------------------------------------------------

def worker_dqn(worker_id, experience_queue, model_queue, stop_event,
               max_steps_per_episode=5000):
    print(f"[DQN Worker {worker_id}] starting...")
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"

    try:
        env = GameState(training_mode=True)
        local_agent = DQNAgent()
        print(f"[DQN Worker {worker_id}] environment and agent ready.")

        episode = 0
        while not stop_event.is_set():
            if not model_queue.empty():
                try:
                    weights = model_queue.get_nowait()
                    local_agent.model.load_state_dict(weights)
                except queue.Empty:
                    pass
                except Exception as e:
                    print(f"[DQN Worker {worker_id}] failed to apply model weights: {e}")

            state = env.reset()
            done = False
            episode_steps = 0
            total_reward = 0
            info = {}

            while not done:
                if stop_event.is_set():
                    break
                action = local_agent.get_action(state)
                next_state, reward, done, info = env.update(action)
                total_reward += reward
                try:
                    experience_queue.put((state, action, reward, next_state, done), timeout=2.0)
                except queue.Full:
                    print(f"[DQN Worker {worker_id}] experience queue full.")
                    time.sleep(0.1)

                state = next_state
                episode_steps += 1
                if episode_steps > max_steps_per_episode:
                    print(f"[DQN Worker {worker_id}] episode {episode + 1} exceeded "
                          f"{max_steps_per_episode} steps. Forcing done.")
                    done = True

            if not stop_event.is_set():
                episode += 1
                if episode % 20 == 0:
                    print(f"[DQN Worker {worker_id}] episode {episode} done. "
                          f"score={info.get('score', 'N/A')}, "
                          f"reward={total_reward:.1f}, steps={episode_steps}")
    except Exception as e:
        print(f"[DQN Worker {worker_id}] CRITICAL ERROR: {e}")
        traceback.print_exc()
    finally:
        print(f"[DQN Worker {worker_id}] stopping.")


def train_parallel_dqn(num_workers=4, episodes=1000, target_experiences=None):
    print(f"\n--- Parallel DQN training ({num_workers} workers) ---")
    if target_experiences is None:
        target_experiences = episodes * 200
        print(f"No experience target provided. Aiming for ~{target_experiences}.")
    else:
        print(f"Aiming for {target_experiences} experiences.")

    experience_queue = mp_Queue(maxsize=50000)
    model_queue = mp_Queue(maxsize=num_workers)
    stop_event = mp.Event()
    agent = DQNAgent()
    print(f"Master DQN ready. device={agent.device}, epsilon={agent.epsilon:.4f}, "
          f"lr={agent.learning_rate}")

    workers = []
    for i in range(num_workers):
        p = mp.Process(target=worker_dqn,
                       args=(i, experience_queue, model_queue, stop_event, 6000))
        p.daemon = True
        p.start()
        workers.append(p)
    print(f"{num_workers} DQN workers spawned.")

    experiences_processed = 0
    last_sync = 0
    last_log = 0
    last_save = -1
    start_time = time.time()
    last_log_time = start_time
    last_experience_time = start_time
    # Sync the model to workers more often than the target net updates,
    # so workers explore with reasonably fresh weights.
    sync_interval = agent.target_update_freq * agent.batch_size // 2
    log_interval = 5000
    save_freq_exp = 50000

    try:
        while experiences_processed < target_experiences:
            processed_in_cycle = 0
            cycle_budget = agent.batch_size * 8
            cycle_start = time.time()

            while processed_in_cycle < cycle_budget and time.time() - cycle_start < 1.0:
                try:
                    state, action, reward, next_state, done = experience_queue.get(timeout=0.05)
                    last_experience_time = time.time()
                    agent.remember(state, action, reward, next_state, done)
                    experiences_processed += 1
                    processed_in_cycle += 1
                    if (len(agent.memory) >= agent.batch_size
                            and experiences_processed % agent.learn_every == 0):
                        agent.learn()
                except queue.Empty:
                    break

            if processed_in_cycle == 0:
                idle = time.time() - last_experience_time
                alive = sum(1 for p in workers if p.is_alive())
                print(f"DQN experience queue empty (idle {idle:.1f}s). "
                      f"Workers alive: {alive}/{num_workers}")
                if alive == 0 and experiences_processed > 0:
                    print("ERROR: no DQN workers alive; aborting.")
                    break
                if idle > 60:
                    print("ERROR: no DQN experience in >60s; aborting.")
                    break
                time.sleep(0.5)
                continue

            if experiences_processed - last_sync >= sync_interval:
                weights = agent.model.state_dict()
                while not model_queue.empty():
                    try:
                        model_queue.get_nowait()
                    except Exception:
                        break
                try:
                    model_queue.put(weights, timeout=1.0)
                except queue.Full:
                    print("WARNING: model_queue full during sync.")
                last_sync = experiences_processed

            if experiences_processed - last_log >= log_interval:
                elapsed_total = time.time() - start_time
                elapsed_interval = time.time() - last_log_time
                in_interval = experiences_processed - last_log
                speed = in_interval / elapsed_interval if elapsed_interval > 0 else 0
                print(f"--- DQN exp: {experiences_processed}/{target_experiences} | "
                      f"speed: {speed:.1f} exp/s | "
                      f"epsilon: {agent.epsilon:.4f} | "
                      f"memory: {len(agent.memory)} | "
                      f"elapsed: {elapsed_total:.1f}s")
                last_log = experiences_processed
                last_log_time = time.time()

            if experiences_processed % save_freq_exp == 0 and experiences_processed > last_save:
                save_path = f"models/dqn_agent_parallel_{experiences_processed}.pth"
                print(f"\nSaving DQN model -> {save_path}")
                os.makedirs("models", exist_ok=True)
                agent.save(save_path)
                last_save = experiences_processed

        if experiences_processed >= target_experiences:
            print(f"\nReached DQN experience target ({target_experiences}).")
        else:
            print(f"\nExited DQN loop early: {experiences_processed}/{target_experiences}.")

    except KeyboardInterrupt:
        print("\nDQN training interrupted by user.")
    except Exception as e:
        print(f"\nFATAL: DQN training: {e}")
        traceback.print_exc()
    finally:
        _shutdown_workers(workers, stop_event, [experience_queue, model_queue], label="DQN")
        os.makedirs("models", exist_ok=True)
        final_path = f"models/dqn_agent_parallel_final_{experiences_processed}.pth"
        try:
            agent.save(final_path)
        except Exception as e:
            print(f"Could not save final DQN model: {e}")
    print("--- Parallel DQN training done ---")
    return agent


def _shutdown_workers(workers, stop_event, queues, label=""):
    print(f"\nShutting down {label} workers...")
    stop_event.set()
    for i, p in enumerate(workers):
        p.join(timeout=10.0)
        if p.is_alive():
            print(f"WARNING: {label} worker {i} did not stop; killing.")
            p.terminate()
            p.join(timeout=1.0)
    for q in queues:
        while not q.empty():
            try:
                q.get_nowait()
            except Exception:
                break


# ----------------------------------------------------------------------
# Single-process training and evaluation
# ----------------------------------------------------------------------

def train_dqn_agent(episodes=1000, render=False, speed_factor=5.0,
                    model_path_to_load=None, ft_lr=None, ft_epsilon_start=None,
                    ft_reset_optimizer=False):
    print("\n--- Single-process DQN training ---")
    agent = DQNAgent()

    if model_path_to_load:
        print(f"Loading existing model: {model_path_to_load}")
        agent.load(model_path_to_load)

        if ft_lr is not None:
            print(f"Fine-tuning: setting learning rate to {ft_lr}")
            for group in agent.optimizer.param_groups:
                group["lr"] = ft_lr

        if ft_epsilon_start is not None:
            print(f"Fine-tuning: setting epsilon to {ft_epsilon_start}")
            agent.epsilon = ft_epsilon_start

        if ft_reset_optimizer:
            print("Fine-tuning: resetting optimizer state")
            agent.optimizer = optim.Adam(
                agent.model.parameters(),
                lr=(ft_lr if ft_lr is not None else agent.learning_rate),
            )

    print(f"Training start. epsilon={agent.epsilon:.4f}, "
          f"lr={agent.optimizer.param_groups[0]['lr']:.6f}")

    env = GameState(training_mode=(not render))
    best_avg_score = -float("inf")
    scores, all_steps = [], []
    screen, clock = None, None
    avg_score_100 = 0.0

    if render:
        try:
            pygame.init()
            sw = env.maze.shape[1] * 20
            sh = env.maze.shape[0] * 20 + 40
            screen = pygame.display.set_mode((sw, sh))
            pygame.display.set_caption("Pacman DQN training")
            clock = pygame.time.Clock()
        except Exception as e:
            print(f"Pygame error (DQN single): {e}. Rendering disabled.")
            render, screen, clock = False, None, None

    start_time = time.time()
    try:
        for episode in range(1, episodes + 1):
            state = env.reset()
            total_reward = 0
            steps = 0
            done = False
            info = {}

            while not done:
                if render:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT or (
                            event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                        ):
                            if pygame.get_init():
                                pygame.quit()
                            print("Training interrupted (window closed).")
                            return agent

                action = agent.get_action(state)
                next_state, reward, done, info = env.update(action)
                agent.learn(state, action, reward, next_state, done)

                state = next_state
                total_reward += reward
                steps += 1

                if render and screen and clock:
                    env.render(screen)
                    clock.tick(30 * speed_factor)

                if steps > 10000:
                    print(f"Episode {episode}: step cap reached.")
                    done = True

            scores.append(info.get("score", 0))
            all_steps.append(steps)

            if episode % 10 == 0:
                avg_score_100 = float(np.mean(scores[-100:])) if scores else 0.0
                avg_steps_100 = float(np.mean(all_steps[-100:])) if all_steps else 0.0
                elapsed = time.time() - start_time
                print(f"Ep: {episode}/{episodes} | Score: {info.get('score', 0):<5} | "
                      f"Steps: {steps:<5} | Epsilon: {agent.epsilon:.3f} | "
                      f"AvgScore(100): {avg_score_100:<6.1f} | "
                      f"AvgSteps(100): {avg_steps_100:<6.1f} | "
                      f"Mem: {len(agent.memory)} | t={elapsed:.1f}s")

            if episode >= 100 and avg_score_100 > best_avg_score:
                best_avg_score = avg_score_100
                print(f"\nNew best avg score; saving -> models/dqn_agent_best.pth")
                os.makedirs("models", exist_ok=True)
                agent.save("models/dqn_agent_best.pth")

            if episode % 1000 == 0 or episode == episodes:
                save_path = f"models/dqn_agent_episode_{episode}.pth"
                print(f"\nCheckpointing -> {save_path}")
                os.makedirs("models", exist_ok=True)
                agent.save(save_path)

        print("\nDQN training done. Final save.")
        agent.save("models/dqn_agent_final.pth")

    except KeyboardInterrupt:
        print("\nDQN training interrupted by user.")
        agent.save("models/dqn_agent_interrupted.pth")
    except Exception as e:
        print(f"\nError during DQN training: {e}")
        traceback.print_exc()
        try:
            agent.save("models/dqn_agent_error.pth")
        except Exception:
            print("Could not save after error.")
    finally:
        if render and pygame.get_init():
            pygame.quit()
    print("--- Single-process DQN training done ---")
    return agent


def train_qlearning_agent(episodes=1000, render=False, speed_factor=5.0):
    print("\n--- Single-process Q-Learning training ---")
    agent = QLearningAgent()
    env = GameState(training_mode=(not render))
    scores, all_steps = [], []
    screen, clock = None, None

    if render:
        try:
            pygame.init()
            sw = env.maze.shape[1] * 20
            sh = env.maze.shape[0] * 20 + 40
            screen = pygame.display.set_mode((sw, sh))
            pygame.display.set_caption("Pacman Q-Learning training")
            clock = pygame.time.Clock()
        except Exception as e:
            print(f"Pygame error (QL single): {e}. Rendering disabled.")
            render, screen, clock = False, None, None

    start_time = time.time()
    try:
        for episode in range(1, episodes + 1):
            env.reset()
            total_reward = 0
            steps = 0
            done = False
            info = {}

            while not done:
                if render:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT or (
                            event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                        ):
                            if pygame.get_init():
                                pygame.quit()
                            print("Training interrupted (window closed).")
                            return agent

                # Simplify BEFORE the env updates; env.update mutates in place.
                s_prev = agent._simplify_state(env)
                action = agent.get_action(None, env)
                _, reward, done, info = env.update(action)
                s_next = agent._simplify_state(env)
                agent.learn(s_prev, action, reward, s_next, done)

                total_reward += reward
                steps += 1

                if render and screen and clock:
                    env.render(screen)
                    clock.tick(30 * speed_factor)

                if steps > 10000:
                    print(f"Episode {episode}: step cap reached.")
                    done = True

            agent._decay_epsilon()
            scores.append(info.get("score", 0))
            all_steps.append(steps)

            if episode % 10 == 0:
                avg_score_100 = float(np.mean(scores[-100:])) if scores else 0.0
                avg_steps_100 = float(np.mean(all_steps[-100:])) if all_steps else 0.0
                elapsed = time.time() - start_time
                print(f"Ep: {episode}/{episodes} | Score: {info.get('score', 0):<5} | "
                      f"Steps: {steps:<5} | Epsilon: {agent.epsilon:.3f} | "
                      f"|Q|: {len(agent.q_table):<7} | "
                      f"AvgScore(100): {avg_score_100:<6.1f} | "
                      f"AvgSteps(100): {avg_steps_100:<6.1f} | t={elapsed:.1f}s")

            if episode % 1000 == 0 or episode == episodes:
                save_path = f"models/qlearning_agent_episode_{episode}.pkl"
                print(f"\nCheckpointing -> {save_path}")
                os.makedirs("models", exist_ok=True)
                agent.save(save_path)

        print("\nQ-Learning training done. Final save.")
        agent.save("models/qlearning_agent_final.pkl")

    except KeyboardInterrupt:
        print("\nQ-Learning training interrupted by user.")
        agent.save("models/qlearning_agent_interrupted.pkl")
    except Exception as e:
        print(f"\nError during Q-Learning training: {e}")
        traceback.print_exc()
        try:
            agent.save("models/qlearning_agent_error.pkl")
        except Exception:
            print("Could not save after error.")
    finally:
        if render and pygame.get_init():
            pygame.quit()
    print("--- Single-process Q-Learning training done ---")
    return agent


def evaluate_agent(agent_type="dqn", model_path=None, episodes=10, map_file=None):
    print(f"\n--- Evaluating {agent_type.upper()} agent for {episodes} episode(s) ---")

    if agent_type == "dqn":
        agent = DQNAgent()
    elif agent_type == "qlearning":
        agent = QLearningAgent()
    elif agent_type == "rule":
        agent = RuleBasedAgent()
        print("Using rule-based agent.")
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")

    if model_path and agent_type != "rule":
        try:
            agent.load(model_path)
            print(f"Loaded {agent_type} model from {model_path}")
        except Exception as e:
            print(f"Failed to load model '{model_path}': {e}. Using untrained agent.")

    if hasattr(agent, "epsilon"):
        agent.epsilon = 0.0
        print(f"Evaluation mode: epsilon=0 for {agent_type}.")
    if hasattr(agent, "model") and hasattr(agent.model, "eval"):
        agent.model.eval()

    loaded_maze = load_map_from_npy(map_file) if map_file else None

    try:
        game = PacmanGame(use_ai=True, ai_agent=agent, maze=loaded_maze)
        game.run_evaluation(num_episodes=episodes)
    except Exception as e:
        print(f"Error during evaluation: {e}")
        traceback.print_exc()
    finally:
        if pygame.get_init():
            pygame.quit()
    print(f"--- Evaluation of {agent_type.upper()} agent done ---")


def play_game():
    print("\n--- Human play mode ---")
    try:
        game = PacmanGame(use_ai=False)
        game.run()
    except Exception as e:
        print(f"Error during play: {e}")
        traceback.print_exc()
    finally:
        if pygame.get_init():
            pygame.quit()
    print("--- Play session done ---")


def load_map_from_npy(filepath):
    try:
        maze = np.load(filepath)
        print(f"Map loaded from {filepath}")
        return maze
    except FileNotFoundError:
        print(f"Map file not found: {filepath}")
        return None
    except Exception as e:
        print(f"Error loading map from {filepath}: {e}")
        return None


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------

def _configure_multiprocessing():
    # 'spawn' is the safe choice on macOS/Windows with PyTorch + Pygame.
    try:
        if mp.get_start_method(allow_none=True) != "spawn":
            mp.set_start_method("spawn", force=True)
            print("multiprocessing start method set to 'spawn'.")
    except RuntimeError:
        method = mp.get_start_method(allow_none=True)
        print(f"multiprocessing start method already set ({method}).")
    except AttributeError:
        print("mp.set_start_method unavailable; using default.")


if __name__ == "__main__":
    if os.name == "nt":
        mp.freeze_support()
    _configure_multiprocessing()

    parser = argparse.ArgumentParser(description="Pac-Man AI (DQN, Q-Learning, Rule-Based)")
    parser.add_argument("--mode", type=str, default="play",
                        choices=["play", "train_dqn", "train_qlearning",
                                 "train_qlearning_parallel", "train_dqn_parallel",
                                 "evaluate"],
                        help="What to do.")
    parser.add_argument("--agent", type=str, default="dqn",
                        choices=["dqn", "qlearning", "rule"],
                        help="Agent type for evaluation/training.")
    parser.add_argument("--episodes", type=int, default=1000,
                        help="Number of episodes for single-process training/evaluation.")
    parser.add_argument("--experiences", type=int, default=None,
                        help="Target number of experiences for parallel training.")
    parser.add_argument("--render", action="store_true",
                        help="Render the Pygame window during single-process training.")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Render speed multiplier (single-process training).")
    parser.add_argument("--model", type=str, default=None,
                        help="Pre-trained model checkpoint for evaluation or fine-tuning.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2),
                        help="Number of parallel workers (default: half the CPUs).")

    parser.add_argument("--ft_lr", type=float, default=None,
                        help="Override the learning rate when fine-tuning from --model.")
    parser.add_argument("--ft_epsilon_start", type=float, default=None,
                        help="Reset epsilon when fine-tuning from --model (e.g. 0.1, 0.5).")
    parser.add_argument("--ft_reset_optimizer", action="store_true",
                        help="Re-create the optimizer state when fine-tuning from --model.")
    parser.add_argument("--eval_map", type=str, default=None,
                        help="Path to a .npy maze file to use for evaluation.")

    args = parser.parse_args()

    if args.mode == "play":
        play_game()
    elif args.mode == "train_dqn":
        train_dqn_agent(episodes=args.episodes, render=args.render, speed_factor=args.speed,
                        model_path_to_load=args.model, ft_lr=args.ft_lr,
                        ft_epsilon_start=args.ft_epsilon_start,
                        ft_reset_optimizer=args.ft_reset_optimizer)
    elif args.mode == "train_dqn_parallel":
        train_parallel_dqn(num_workers=args.workers, episodes=args.episodes,
                           target_experiences=args.experiences)
    elif args.mode == "train_qlearning":
        train_qlearning_agent(episodes=args.episodes, render=args.render,
                              speed_factor=args.speed)
    elif args.mode == "train_qlearning_parallel":
        train_parallel_qlearning(num_workers=args.workers, episodes=args.episodes,
                                 target_experiences=args.experiences)
    elif args.mode == "evaluate":
        evaluate_agent(agent_type=args.agent, model_path=args.model,
                       episodes=args.episodes, map_file=args.eval_map)
    else:
        print(f"Unknown mode '{args.mode}'.")

    print("\nDone.")
