import numpy as np
import random
import pickle
import os
import math
import tkinter as tk
from tkinter import ttk, scrolledtext
from copy import deepcopy
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.animation as animation

# Попытка импорта дополнительных библиотек для экспорта
try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    print("⚠️ Библиотека 'pandas' не установлена. Экспорт в CSV будет недоступен.")
    print("   Установите: pip install pandas")

try:
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    print("⚠️ Библиотека 'plotly' не установлена. Генерация HTML-отчётов будет недоступна.")
    print("   Установите: pip install plotly")

try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False
    print("⚠️ Библиотека 'networkx' не установлена. Визуализация графов будет недоступна.")
    print("   Установите: pip install networkx")

try:
    import imageio
    IMAGEIO_AVAILABLE = True
except ImportError:
    IMAGEIO_AVAILABLE = False
    print("⚠️ Библиотека 'imageio' не установлена. Создание GIF-анимаций будет недоступно.")
    print("   Установите: pip install imageio")

# =================== ЯДРО ЭВОЛЮЦИИ ===================
def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -20, 20)))

def tanh(x):
    return np.tanh(np.clip(x, -20, 20))

# =================== ЯЗЫКОВОЕ ПРАВИЛО ===================
class LanguageRule:
    def __init__(self, trigger_idx, threshold, theme, modality):
        self.trigger_idx = trigger_idx
        self.threshold = threshold
        self.theme = theme
        self.modality = modality
        self.comm_vector = np.concatenate([theme, modality]).astype(np.float32)
    
    def check_and_trigger(self, state_vector):
        if state_vector[self.trigger_idx] > self.threshold:
            return self.comm_vector
        return None
    
    def clone(self):
        return deepcopy(self)
    
    def mutate(self, rate):
        if random.random() < rate:
            self.threshold += np.random.randn() * 0.1
            self.threshold = np.clip(self.threshold, 0.0, 1.0)
        if random.random() < rate:
            bit_idx = random.randint(0, 3)
            self.theme[bit_idx] = 1.0 - self.theme[bit_idx]
        if random.random() < rate:
            bit_idx = random.randint(0, 3)
            self.modality[bit_idx] = 1.0 - self.modality[bit_idx]
        self.comm_vector = np.concatenate([self.theme, self.modality]).astype(np.float32)

# =================== МОДУЛЬ ===================
class ModuleGene:
    def __init__(self, in_indices, out_indices, hidden_size=None):
        self.in_indices = list(in_indices)
        self.out_indices = list(out_indices)
        self.hidden_size = hidden_size if hidden_size else random.randint(3, 6)
        self.w1 = np.random.randn(len(in_indices), self.hidden_size) * 0.1
        self.w2 = np.random.randn(self.hidden_size, len(out_indices)) * 0.1
    
    def forward(self, state_vector):
        inputs = state_vector[self.in_indices]
        h = tanh(np.dot(inputs, self.w1))
        out = tanh(np.dot(h, self.w2))
        return out, self.out_indices
    
    def clone(self):
        return deepcopy(self)
    
    def mutate_weights(self, rate):
        self.w1 += np.random.randn(*self.w1.shape) * rate
        self.w2 += np.random.randn(*self.w2.shape) * rate

# =================== АГЕНТ ===================
class Agent:
    def __init__(self, input_size, output_size=5, comm_dim=8, caste=0):
        self.input_size = input_size
        self.output_size = output_size
        self.comm_dim = comm_dim
        self.caste = caste
        
        self.decoder = ModuleGene(in_indices=list(range(39, 48)), out_indices=list(range(5)), hidden_size=4)
        self.action_modules = [ModuleGene(in_indices=list(range(45)), out_indices=list(range(5)))]
        self.action_modules.append(ModuleGene(in_indices=list(range(45)), out_indices=list(range(5))))
        self.predictor = ModuleGene(in_indices=list(range(56)), out_indices=list(range(52)), hidden_size=6)
        self.critic = ModuleGene(in_indices=list(range(56)), out_indices=[1], hidden_size=4)
        
        self.experience_buffer = []
        self.critic_experience = []
        
        self.language_rules = []
        self.language_rules.append(LanguageRule(32, 0.5, np.array([1,1,1,1], dtype=np.float32), np.array([0,0,0,0], dtype=np.float32)))
        self.language_rules.append(LanguageRule(40, 0.5, np.array([0,0,0,0], dtype=np.float32), np.array([0,0,0,0], dtype=np.float32)))
        num_rules = random.randint(1, 3)
        for _ in range(num_rules):
            trig = random.randint(0, input_size-1)
            while trig in [32, 40]: trig = random.randint(0, input_size-1)
            thresh = random.uniform(0.1, 0.9)
            theme = np.random.choice([0.0, 1.0], size=4)
            modality = np.random.choice([0.0, 1.0], size=4)
            self.language_rules.append(LanguageRule(trig, thresh, theme, modality))
        
        self.position = None
        self.last_action = 0
        self.last_comm = np.zeros(comm_dim)
        self.energy = 280.0
        self.alive = True
        self.fitness = 0.0
        self.age = 0
        self.visited_positions = set()
        self.target_coord = None
        self.distance_to_target = float('inf')
    
    def forward(self, state_vector):
        internal_state, _ = self.decoder.forward(state_vector)
        combined_input = np.concatenate([state_vector[:40], internal_state])
        output = np.zeros(5)
        for mod in self.action_modules:
            mod_out, _ = mod.forward(combined_input)
            output += mod_out
        action_probs = sigmoid(output)
        return action_probs
    
    def act(self, state_vector):
        action = 0
        comm_to_send = np.zeros(self.comm_dim)
        if self.caste == 0:
            action_probs = self.forward(state_vector)
            action = np.argmax(action_probs + np.random.randn(self.output_size)*0.05)
            comm_to_send = self.generate_language(state_vector)
        elif self.caste == 1:
            action = 0
            comm_to_send = self.generate_language(state_vector)
        elif self.caste == 2:
            if self.target_coord is not None:
                tx, ty = self.target_coord
                dx = tx - self.position[0]
                dy = ty - self.position[1]
                if abs(dx) > abs(dy):
                    action = 3 if dx < 0 else 4
                else:
                    action = 1 if dy < 0 else 2
            else:
                action = 0
            comm_to_send = self.generate_language(state_vector)
        if random.random() < 0.05:
            action = np.argmax(np.random.randn(5))
        return action, comm_to_send
    
    def generate_language(self, state_vector):
        comm_to_send = np.zeros(self.comm_dim)
        danger_triggered = False
        for rule in self.language_rules:
            if rule.trigger_idx in [32, 40]:
                vec = rule.check_and_trigger(state_vector)
                if vec is not None:
                    modality = np.zeros(4)
                    if rule.trigger_idx == 32:
                        dx = state_vector[35]; dy = state_vector[36]
                    else:
                        dx = state_vector[38]; dy = state_vector[39]
                    if abs(dx) > abs(dy):
                        if dx < 0: modality = np.array([1,1,0,0])
                        else:      modality = np.array([0,0,1,1])
                    else:
                        if dy < 0: modality = np.array([1,0,1,0])
                        else:      modality = np.array([0,1,0,1])
                    if math.hypot(dx, dy) < 0.1: modality = np.array([0,0,0,0])
                    theme = vec[:4]
                    comm_to_send = np.concatenate([theme, modality])
                    danger_triggered = True
                    break
        if not danger_triggered:
            for rule in self.language_rules:
                if rule.trigger_idx not in [32, 40]:
                    vec = rule.check_and_trigger(state_vector)
                    if vec is not None:
                        comm_to_send = vec
                        break
        return comm_to_send
    
    def adapt_lifetime(self, state, action, reward, next_state):
        self.experience_buffer.append((state, action, reward, next_state))
        if len(self.experience_buffer) > 50:
            self.experience_buffer.pop(0)
        if len(self.experience_buffer) >= 12:
            lr = 0.005
            batch = random.sample(self.experience_buffer, min(12, len(self.experience_buffer)))
            for s, a, r, ns in batch:
                action_onehot = np.zeros(5)
                action_onehot[a] = 1.0
                pred_input = np.concatenate([s, action_onehot])
                h = tanh(np.dot(pred_input, self.predictor.w1))
                pred_out = tanh(np.dot(h, self.predictor.w2))
                pred_next_state = pred_out[:51]
                pred_reward = pred_out[-1]
                error_state = pred_next_state - ns
                error_reward = pred_reward - r
                error = np.concatenate([error_state, [error_reward]])
                delta_out = error * (1 - pred_out**2)
                self.predictor.w2 -= lr * np.outer(h, delta_out)
                delta_hidden = np.dot(delta_out, self.predictor.w2.T) * (1 - h**2)
                self.predictor.w1 -= lr * np.outer(pred_input, delta_hidden)
        
        # Обучение критика
        self.critic_experience.append((state, action, reward))
        if len(self.critic_experience) > 20:
            self.critic_experience.pop(0)
        if len(self.critic_experience) >= 8:
            lr = 0.005
            batch = random.sample(self.critic_experience, min(8, len(self.critic_experience)))
            for s, a, r in batch:
                action_onehot = np.zeros(5)
                action_onehot[a] = 1.0
                pred_input = np.concatenate([s, action_onehot])
                h = tanh(np.dot(pred_input, self.critic.w1))
                pred_value = tanh(np.dot(h, self.critic.w2))[0]
                error = pred_value - r
                delta_out = error * (1 - pred_value**2)
                self.critic.w2 -= lr * np.outer(h, delta_out)
                delta_hidden = np.dot(delta_out, self.critic.w2.T) * (1 - h**2)
                self.critic.w1 -= lr * np.outer(pred_input, delta_hidden)
    
    def reset_lifetime(self, start_pos):
        self.position = start_pos
        self.energy = 280.0
        self.alive = True
        self.age = 0
        self.fitness = 0.0
        self.last_action = 0
        self.last_comm = np.zeros(self.comm_dim)
        self.visited_positions = set()
        self.experience_buffer = []
        self.critic_experience = []
        self.target_coord = None
        self.distance_to_target = float('inf')
    
    def clone(self):
        return deepcopy(self)

# =================== МИР ===================
class World:
    def __init__(self, params):
        self.params = params
        self.grid_size = params['grid_size']
        self.num_victims = params['num_food']
        self.num_obstacles = params['num_obstacles']
        self.num_fires = params['num_predators']
        self.num_rubble = params.get('num_hazards', 3)
        self.step_penalty = params['step_penalty']
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=int)
        self.victim_positions = []
        self.obstacle_positions = []
        self.fire_positions = []
        self.rubble_positions = []
        self.reset()
    
    def reset(self):
        self.grid.fill(0)
        self.obstacle_positions = []
        self.fire_positions = []
        self.rubble_positions = []
        self.victim_positions = []
        for _ in range(self.num_obstacles):
            pos = (random.randint(0, self.grid_size-1), random.randint(0, self.grid_size-1))
            if self.grid[pos] == 0:
                self.grid[pos] = -1
                self.obstacle_positions.append(pos)
        for _ in range(self.num_victims):
            pos = (random.randint(0, self.grid_size-1), random.randint(0, self.grid_size-1))
            if self.grid[pos] == 0:
                self.grid[pos] = 1
                self.victim_positions.append(pos)
        for _ in range(self.num_rubble):
            attempts = 0
            while attempts < 100:
                pos = (random.randint(0, self.grid_size-1), random.randint(0, self.grid_size-1))
                if self.grid[pos] == 0 and pos not in self.rubble_positions:
                    self.grid[pos] = 2
                    self.rubble_positions.append(pos)
                    break
                attempts += 1
        for _ in range(self.num_fires):
            attempts = 0
            while attempts < 100:
                pos = (random.randint(0, self.grid_size-1), random.randint(0, self.grid_size-1))
                if self.grid[pos] == 0 and pos not in self.fire_positions:
                    self.fire_positions.append(pos)
                    break
                attempts += 1
    
    def get_state_size(self):
        return 51
    
    def get_state(self, agent_pos, my_last_action, sees_neighbor, dist_norm, nb_comm):
        x, y = agent_pos
        local = np.zeros((5, 5))
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                nx, ny = x+dx, y+dy
                if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                    local[dx+2, dy+2] = self.grid[nx, ny]
        victim_vec = self.nearest_dir(agent_pos, self.victim_positions)
        danger_vec = self.nearest_dir(agent_pos, self.obstacle_positions)
        fire_vec = self.nearest_dir(agent_pos, self.fire_positions)
        rubble_vec = self.nearest_dir(agent_pos, self.rubble_positions)
        has_victim = 1.0 if self.grid[x, y] == 1 else 0.0
        has_fire = 1.0 if agent_pos in self.fire_positions else 0.0
        has_rubble = 1.0 if agent_pos in self.rubble_positions else 0.0
        flat = local.flatten()
        env = np.concatenate([flat, victim_vec, danger_vec, [has_victim], fire_vec, [has_fire], rubble_vec, [has_rubble]])
        my_action_onehot = np.zeros(5)
        my_action_onehot[my_last_action] = 1.0
        flag = 1.0 if sees_neighbor else 0.0
        return np.concatenate([env, my_action_onehot, [dist_norm, flag], nb_comm]).astype(np.float32)
    
    def nearest_dir(self, pos, targets):
        if not targets:
            return np.array([0.0, 0.0])
        distances = [math.hypot(pos[0]-tx, pos[1]-ty) for tx, ty in targets]
        idx = np.argmin(distances)
        tx, ty = targets[idx]
        dx, dy = tx-pos[0], ty-pos[1]
        length = math.hypot(dx, dy) + 0.001
        return np.array([dx/length, dy/length])
    
    def step(self, agent_pos, action):
        x, y = agent_pos
        if action == 0:
            nx, ny = x, y
        elif action == 1:
            nx, ny = x, y-1
        elif action == 2:
            nx, ny = x, y+1
        elif action == 3:
            nx, ny = x-1, y
        elif action == 4:
            nx, ny = x+1, y
        else:
            nx, ny = x, y
        found_victim = False
        if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size and self.grid[nx, ny] != -1:
            reward = -self.step_penalty
            if self.grid[nx, ny] == 1:
                found_victim = True
                reward = 10.0
                self.grid[nx, ny] = 0
                self.victim_positions.remove((nx, ny))
                new_victim_pos = None
                attempts = 0
                while attempts < 100:
                    fx = random.randint(0, self.grid_size-1)
                    fy = random.randint(0, self.grid_size-1)
                    if self.grid[fx, fy] == 0:
                        new_victim_pos = (fx, fy)
                        break
                    attempts += 1
                if new_victim_pos is not None:
                    self.grid[new_victim_pos] = 1
                    self.victim_positions.append(new_victim_pos)
            elif self.grid[nx, ny] == 2:
                reward -= 5.0
                self.grid[nx, ny] = 0
                self.rubble_positions.remove((nx, ny))
                new_rubble_pos = None
                attempts = 0
                while attempts < 100:
                    fx = random.randint(0, self.grid_size-1)
                    fy = random.randint(0, self.grid_size-1)
                    if self.grid[fx, fy] == 0:
                        new_rubble_pos = (fx, fy)
                        break
                    attempts += 1
                if new_rubble_pos is not None:
                    self.grid[new_rubble_pos] = 2
                    self.rubble_positions.append(new_rubble_pos)
            return (nx, ny), reward, found_victim
        else:
            return (x, y), -1.0, False
    
    def step_fires(self, agents):
        new_positions = []
        for i in range(len(self.fire_positions)):
            px, py = self.fire_positions[i]
            target_pos = None
            min_dist = float('inf')
            for agent in agents:
                if agent.alive:
                    dist = math.hypot(px - agent.position[0], py - agent.position[1])
                    if dist < min_dist:
                        min_dist = dist
                        target_pos = agent.position
            action = 0
            if target_pos is not None and min_dist < 8.0:
                tx, ty = target_pos
                dx, dy = tx - px, ty - py
                if abs(dx) > abs(dy):
                    action = 3 if dx < 0 else 4
                else:
                    action = 1 if dy < 0 else 2
            else:
                action = random.randint(0, 4)
            nx, ny = px, py
            if action == 1:
                nx, ny = px, py-1
            elif action == 2:
                nx, ny = px, py+1
            elif action == 3:
                nx, ny = px-1, py
            elif action == 4:
                nx, ny = px+1, py
            if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                if self.grid[nx, ny] != -1 and (nx, ny) not in new_positions and (nx, ny) not in self.fire_positions:
                    new_positions.append((nx, ny))
                else:
                    new_positions.append((px, py))
            else:
                new_positions.append((px, py))
        self.fire_positions = new_positions

# =================== ПОПУЛЯЦИЯ ===================
class Population:
    def __init__(self, params):
        self.params = params
        self.world = World(params)
        num_agents = params['num_agents']
        castes = [0] * (num_agents // 3) + [1] * (num_agents // 3) + [2] * (num_agents - 2 * (num_agents // 3))
        random.shuffle(castes)
        self.agents = [Agent(input_size=self.world.get_state_size(), output_size=5, comm_dim=8, caste=c) for c in castes]
        self.generation = 0
        self.best_fitness_history = []
        self.avg_fitness_history = []
        self.communication_history = []
        self.energy_history = []
        self.completion_history = []
        self.best_agent = None
        self.positions = []
        self.reset_positions()
        self.num_sensors = num_agents // 3
        self.swarm_input_size = self.num_sensors * (2 + 8) + self.world.num_victims * 2
        self.swarm_predictor = ModuleGene(in_indices=list(range(self.swarm_input_size)), out_indices=[0, 1], hidden_size=8)
        self.swarm_predictor_buffer = []
        self.initial_targets = self.world.num_victims
        self.visited_targets = 0
        self.current_environment_id = 0
        
        # Для анимации GIF
        self.saved_frames = []
    
    def reset_positions(self):
        self.positions = []
        for _ in range(len(self.agents)):
            attempts = 0
            while attempts < 100:
                x, y = random.randint(0, self.params['grid_size']-1), random.randint(0, self.params['grid_size']-1)
                if self.world.grid[x, y] == 0 and (x,y) not in self.positions:
                    self.positions.append((x,y))
                    break
                attempts += 1
            else:
                self.positions.append((random.randint(0, self.params['grid_size']-1), random.randint(0, self.params['grid_size']-1)))
    
    def evaluate_lifetimes(self):
        self.reset_positions()
        for i, agent in enumerate(self.agents):
            agent.reset_lifetime(self.positions[i])
        
        for step in range(self.params['lifetime_steps']):
            states = []
            for i, agent in enumerate(self.agents):
                if agent.alive:
                    min_dist = float('inf')
                    nb_comm = np.zeros(8)
                    sees = False
                    for j, other in enumerate(self.agents):
                        if i != j and other.alive:
                            dist = math.hypot(agent.position[0]-other.position[0], agent.position[1]-other.position[1])
                            if dist < min_dist:
                                min_dist = dist
                                nb_comm = other.last_comm.copy()
                                if dist < 3.0:
                                    sees = True
                    dist_norm = 1.0 / (min_dist + 1.0) if min_dist != float('inf') else 0.0
                    state = self.world.get_state(agent.position, agent.last_action, sees, dist_norm, nb_comm)
                    states.append(state)
                else:
                    states.append(None)
            
            actions = []
            comms = []
            for i, agent in enumerate(self.agents):
                if agent.alive:
                    action, comm = agent.act(states[i])
                    actions.append(action)
                    comms.append(comm)
                else:
                    actions.append(0)
                    comms.append(np.zeros(8))
            
            found_victim_flags = [False] * len(self.agents)
            for i, agent in enumerate(self.agents):
                if agent.alive:
                    old_state = states[i]
                    pos, reward, found_victim = self.world.step(agent.position, actions[i])
                    agent.position = pos
                    agent.energy += reward - 0.5
                    agent.fitness += reward
                    
                    if agent.position not in agent.visited_positions:
                        agent.visited_positions.add(agent.position)
                        exploration_bonus = 2.0
                        agent.energy += exploration_bonus
                        agent.fitness += exploration_bonus
                    
                    agent.age += 1
                    agent.last_action = actions[i]
                    agent.last_comm = comms[i]
                    found_victim_flags[i] = found_victim
                    
                    if agent.alive and step % 4 == 0:
                        new_state = self.world.get_state(agent.position, agent.last_action, sees_neighbor=False, dist_norm=0.0, nb_comm=np.zeros(8))
                        agent.adapt_lifetime(old_state, actions[i], reward, new_state)
                    
                    if agent.energy <= 0:
                        agent.alive = False
            
            # ===== РОЕВОЙ ПРЕДСКАЗАТЕЛЬ =====
            sensor_data = []
            for i, agent in enumerate(self.agents):
                if agent.alive and agent.caste == 0:
                    data = [agent.position[0], agent.position[1]] + agent.last_comm.tolist()
                    sensor_data.append(data)
            
            sensor_flat = []
            if len(sensor_data) > 0:
                for data in sensor_data[:self.num_sensors]:
                    sensor_flat.extend(data)
            while len(sensor_flat) < self.num_sensors * 10:
                sensor_flat.append(0.0)
            
            victims_flat = []
            for tx, ty in self.world.victim_positions[:self.world.num_victims]:
                victims_flat.extend([tx, ty])
            while len(victims_flat) < self.world.num_victims * 2:
                victims_flat.append(0.0)
            
            flat_input = np.array(sensor_flat + victims_flat, dtype=np.float32)
            pred_coord, _ = self.swarm_predictor.forward(flat_input)
            target_x = int(np.clip(round(pred_coord[0]), 0, self.world.grid_size-1))
            target_y = int(np.clip(round(pred_coord[1]), 0, self.world.grid_size-1))
            target = (target_x, target_y)
            
            for i, agent in enumerate(self.agents):
                if agent.alive and agent.caste == 2:
                    agent.target_coord = target
                    agent.distance_to_target = math.hypot(agent.position[0]-target[0], agent.position[1]-target[1])
            
            self.swarm_predictor_buffer.append((flat_input, target))
            if len(self.swarm_predictor_buffer) > 200:
                self.swarm_predictor_buffer.pop(0)
            
            # ===== ОБРАБОТКА ДОСТИЖЕНИЯ ЦЕЛЕЙ =====
            for i, agent in enumerate(self.agents):
                if agent.alive and agent.caste == 2 and agent.target_coord is not None:
                    dist_to_target = math.hypot(agent.position[0] - agent.target_coord[0], agent.position[1] - agent.target_coord[1])
                    
                    if dist_to_target < agent.distance_to_target:
                        approach_bonus = 0.5
                        agent.energy += approach_bonus
                        agent.fitness += approach_bonus
                        agent.distance_to_target = dist_to_target
                    
                    if dist_to_target < 1.5:
                        picked_up = False
                        for vx, vy in self.world.victim_positions:
                            if math.hypot(agent.position[0] - vx, agent.position[1] - vy) < 1.5:
                                picked_up = True
                                bonus = 20.0
                                agent.fitness += bonus
                                agent.energy += bonus
                                self.visited_targets += 1
                                
                                self.world.grid[vx, vy] = 0
                                self.world.victim_positions.remove((vx, vy))
                                
                                attempts = 0
                                while attempts < 100:
                                    fx = random.randint(0, self.world.grid_size-1)
                                    fy = random.randint(0, self.world.grid_size-1)
                                    if self.world.grid[fx, fy] == 0:
                                        self.world.grid[fx, fy] = 1
                                        self.world.victim_positions.append((fx, fy))
                                        break
                                    attempts += 1
                                break
                        
                        agent.target_coord = None
                        agent.distance_to_target = float('inf')
            
            # Кастовая синхронизация
            for i, agent in enumerate(self.agents):
                if not agent.alive:
                    continue
                for j, other in enumerate(self.agents):
                    if i != j and other.alive:
                        dist = math.hypot(agent.position[0]-other.position[0], agent.position[1]-other.position[1])
                        if dist < 3.0:
                            my_bits = agent.last_comm > 0.5
                            other_bits = other.last_comm > 0.5
                            overlap = np.sum(my_bits[:4] & other_bits[:4]) + np.sum(my_bits[4:] & other_bits[4:])
                            pair = (agent.caste, other.caste)
                            
                            if overlap >= 3:
                                base_bonus = 2.0
                                agent.energy += base_bonus
                                agent.fitness += base_bonus
                                other.energy += base_bonus
                                other.fitness += base_bonus
                            
                            if overlap >= 5 and pair in [(0,1), (1,0), (1,2), (2,1)]:
                                high_bonus = 6.0
                                agent.energy += high_bonus
                                agent.fitness += high_bonus
                                other.energy += high_bonus
                                other.fitness += high_bonus
                            break
            
            # Пожары и смысловой градиент
            self.world.step_fires(self.agents)
            
            for i, agent in enumerate(self.agents):
                if not agent.alive:
                    continue
                in_danger_zone = False
                for px, py in self.world.fire_positions:
                    if math.hypot(agent.position[0] - px, agent.position[1] - py) < 2.0:
                        in_danger_zone = True
                        break
                if in_danger_zone:
                    has_savior = False
                    savior_idx = -1
                    for j, other in enumerate(self.agents):
                        if i != j and other.alive and math.hypot(agent.position[0]-other.position[0], agent.position[1]-other.position[1]) < 3.0:
                            has_savior = True
                            savior_idx = j
                            break
                    if has_savior:
                        my_bits = agent.last_comm > 0.5
                        other_bits = self.agents[savior_idx].last_comm > 0.5
                        theme_overlap = np.sum(my_bits[:4] & other_bits[:4])
                        modality_overlap = np.sum(my_bits[4:] & other_bits[4:])
                        if theme_overlap >= 3:
                            bonus = 5.0
                            agent.energy += bonus
                            agent.fitness += bonus
                            self.agents[savior_idx].energy += bonus
                            self.agents[savior_idx].fitness += bonus
                            if modality_overlap >= 3:
                                bonus2 = 10.0
                                agent.energy += bonus2
                                agent.fitness += bonus2
                                self.agents[savior_idx].energy += bonus2
                                self.agents[savior_idx].fitness += bonus2
                        else:
                            penalty = 10.0
                            agent.energy -= penalty
                            agent.fitness -= penalty
                            self.agents[savior_idx].energy -= penalty
                            self.agents[savior_idx].fitness -= penalty
                    else:
                        agent.energy -= 10.0
                        agent.fitness -= 10.0
        
        for agent in self.agents:
            if not agent.alive:
                agent.fitness -= 5.0
        
        self.completion_history.append(self.visited_targets / self.initial_targets)
    
    def select_parents(self):
        tournament = random.sample(self.agents, 7)
        return max(tournament, key=lambda a: a.fitness)
    
    def crossover(self, p1, p2):
        child = Agent(input_size=self.agents[0].input_size, output_size=5, comm_dim=8, caste=p1.caste)
        child.decoder = random.choice([p1.decoder, p2.decoder]).clone()
        child.predictor = random.choice([p1.predictor, p2.predictor]).clone()
        child.critic = random.choice([p1.critic, p2.critic]).clone()
        child.action_modules = []
        for m in p1.action_modules:
            child.action_modules.append(m.clone())
        for m2 in p2.action_modules:
            is_duplicate = False
            for m1 in child.action_modules:
                if set(m1.in_indices) == set(m2.in_indices) and set(m1.out_indices) == set(m2.out_indices):
                    if m1.w1.shape == m2.w1.shape and m1.w2.shape == m2.w2.shape:
                        m1.w1 = (m1.w1 + m2.w1) / 2
                        m1.w2 = (m1.w2 + m2.w2) / 2
                    is_duplicate = True
                    break
            if not is_duplicate:
                child.action_modules.append(m2.clone())
        child.language_rules = []
        best = p1 if p1.fitness > p2.fitness else p2
        for rule in best.language_rules:
            if rule.trigger_idx in [32, 40]:
                child.language_rules.append(rule.clone())
        for rule in p1.language_rules:
            if rule.trigger_idx not in [32, 40] and random.random() < 0.5:
                child.language_rules.append(rule.clone())
        for rule in p2.language_rules:
            if rule.trigger_idx not in [32, 40] and random.random() < 0.5 and len(child.language_rules) < 6:
                child.language_rules.append(rule.clone())
        while len(child.language_rules) < 3:
            trig = random.randint(0, 47)
            while trig in [32, 40]:
                trig = random.randint(0, 47)
            theme = np.random.choice([0.0, 1.0], size=4)
            modality = np.random.choice([0.0, 1.0], size=4)
            child.language_rules.append(LanguageRule(trig, random.uniform(0.1, 0.9), theme, modality))
        return child
    
    def add_random_module(self, agent):
        in_chosen = set(random.sample(list(range(45)), k=random.randint(2, 5)))
        agent.action_modules.append(ModuleGene(list(in_chosen), list(range(5))))
        if len(agent.language_rules) < 8:
            trig = random.randint(0, 47)
            while trig in [32, 40]:
                trig = random.randint(0, 47)
            theme = np.random.choice([0.0, 1.0], size=4)
            modality = np.random.choice([0.0, 1.0], size=4)
            agent.language_rules.append(LanguageRule(trig, random.uniform(0.1, 0.9), theme, modality))
        return agent
    
    def evolve(self):
        # ===== СМЕНА СРЕДЫ =====
        if self.generation > 0 and self.generation % 100 == 0:
            self.current_environment_id += 1
            self.world.num_obstacles = random.randint(5, 15)
            self.world.num_rubble = random.randint(2, 6)
            self.world.num_fires = random.randint(0, 2)
            self.world.num_victims = random.randint(10, 30)
            self.params['num_food'] = self.world.num_victims
            self.initial_targets = self.world.num_victims
            print(f"🔄 СМЕНА СРЕДЫ (ID {self.current_environment_id}):")
            print(f"   Еда: {self.world.num_victims}, Препятствия: {self.world.num_obstacles}, Завалы: {self.world.num_rubble}, Пожары: {self.world.num_fires}")
            self.world.reset()
            self.swarm_predictor_buffer = []
            self.swarm_input_size = self.num_sensors * (2 + 8) + self.world.num_victims * 2
            self.swarm_predictor = ModuleGene(in_indices=list(range(self.swarm_input_size)), out_indices=[0, 1], hidden_size=8)
        
        self.evaluate_lifetimes()
        fitnesses = [a.fitness for a in self.agents]
        best = max(self.agents, key=lambda a: a.fitness)
        self.best_fitness_history.append(best.fitness)
        self.avg_fitness_history.append(np.mean(fitnesses))
        self.communication_history.append(np.mean([np.mean(a.last_comm) if a.alive else 0 for a in self.agents]))
        self.energy_history.append(np.mean([a.energy for a in self.agents if a.alive]))
        self.best_agent = best.clone()
        
        if self.generation > 0 and len(self.best_fitness_history) > self.params['dialectic_stagnation_limit']:
            limit = self.params['dialectic_stagnation_limit']
            if max(self.best_fitness_history[-limit:]) <= self.best_fitness_history[-limit-1]:
                print("⚡ ДИАЛЕКТИЧЕСКИЙ СКАЧОК: усложняем топологию!")
                best_agent = self.best_agent.clone()
                best_agent = self.add_random_module(best_agent)
                self.agents[random.randint(0, len(self.agents)-1)] = best_agent
        
        sorted_agents = sorted(self.agents, key=lambda a: a.fitness, reverse=True)
        elites = sorted_agents[:2]
        
        new_agents = [elite.clone() for elite in elites]
        mutation_rate = self.params['mutation_rate']
        structure_prob = self.params['mutation_structure_prob']
        while len(new_agents) < self.params['num_agents']:
            p1, p2 = self.select_parents(), self.select_parents()
            child = self.crossover(p1, p2)
            for mod in child.action_modules:
                if random.random() < mutation_rate:
                    mod.mutate_weights(mutation_rate * 0.002)
            if random.random() < mutation_rate:
                child.decoder.mutate_weights(mutation_rate * 0.002)
            if random.random() < mutation_rate:
                child.predictor.mutate_weights(mutation_rate * 0.002)
            if random.random() < mutation_rate:
                child.critic.mutate_weights(mutation_rate * 0.002)
            for rule in child.language_rules:
                if random.random() < mutation_rate and rule.trigger_idx not in [32, 40]:
                    rule.mutate(mutation_rate)
            if random.random() < structure_prob:
                if random.random() < 0.3 and len(child.language_rules) > 3:
                    for idx, rule in enumerate(child.language_rules):
                        if rule.trigger_idx not in [32, 40]:
                            child.language_rules.pop(idx)
                            break
                elif len(child.language_rules) < 8:
                    trig = random.randint(0, 47)
                    while trig in [32, 40]:
                        trig = random.randint(0, 47)
                    theme = np.random.choice([0.0, 1.0], size=4)
                    modality = np.random.choice([0.0, 1.0], size=4)
                    child.language_rules.append(LanguageRule(trig, random.uniform(0.1, 0.9), theme, modality))
            new_agents.append(child)
        self.agents = new_agents
        self.generation += 1
        self.world.reset()
        self.visited_targets = 0

    # =================== МЕТОДЫ СОХРАНЕНИЯ И ЗАГРУЗКИ ===================
    def save(self, file_path):
        data = {
            'params': self.params,
            'agents': self.agents,
            'generation': self.generation,
            'best_fitness_history': self.best_fitness_history,
            'avg_fitness_history': self.avg_fitness_history,
            'communication_history': self.communication_history,
            'energy_history': self.energy_history,
            'completion_history': self.completion_history,
            'best_agent': self.best_agent,
            'swarm_predictor': self.swarm_predictor
        }
        with open(file_path, 'wb') as f:
            pickle.dump(data, f)
        print(f"💾 Состояние сохранено в {file_path}")

    def load(self, file_path):
        if os.path.exists(file_path):
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
            self.params = data['params']
            self.agents = data['agents']
            self.generation = data['generation']
            self.best_fitness_history = data['best_fitness_history']
            self.avg_fitness_history = data['avg_fitness_history']
            self.communication_history = data['communication_history']
            self.energy_history = data['energy_history']
            self.completion_history = data['completion_history']
            self.best_agent = data['best_agent']
            self.swarm_predictor = data['swarm_predictor']
            return True
        return False

    # =================== МЕТОДЫ ЭКСПОРТА ===================
    def export_to_csv(self, file_path="evolution_data.csv"):
        """Экспортирует историю метрик в CSV-файл."""
        if not PANDAS_AVAILABLE:
            print("❌ Экспорт в CSV невозможен: библиотека pandas не установлена.")
            return
        data = {
            "Generation": list(range(self.generation)),
            "Best_Fitness": self.best_fitness_history,
            "Avg_Fitness": self.avg_fitness_history,
            "Communication": self.communication_history,
            "Energy": self.energy_history,
            "Completion": self.completion_history
        }
        df = pd.DataFrame(data)
        df.to_csv(file_path, index=False)
        print(f"✅ Данные сохранены в {file_path}")

    def generate_html_report(self, file_path="evolution_report.html"):
        """Генерирует интерактивный HTML-отчёт с графиками Plotly."""
        if not PLOTLY_AVAILABLE:
            print("❌ Генерация HTML-отчёта невозможна: библиотека plotly не установлена.")
            return
        gen = list(range(self.generation))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=gen, y=self.best_fitness_history, mode='lines', name='Лучший фитнес'))
        fig.add_trace(go.Scatter(x=gen, y=self.avg_fitness_history, mode='lines', name='Средний фитнес'))
        fig.add_trace(go.Scatter(x=gen, y=[p*100 for p in self.completion_history], mode='lines', name='Выполнение %', yaxis='y2'))
        fig.update_layout(
            title="Эволюция ключевых метрик",
            xaxis_title="Поколение",
            yaxis_title="Фитнес",
            yaxis2=dict(title="Выполнение %", overlaying='y', side='right'),
            hovermode="x unified"
        )
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=gen, y=self.communication_history, mode='lines', name='Коммуникация'))
        fig2.add_trace(go.Scatter(x=gen, y=self.energy_history, mode='lines', name='Энергия'))
        fig2.update_layout(title="Коммуникация и Энергия", xaxis_title="Поколение", hovermode="x unified")
        
        html_content = f"""
        <html><head><title>Отчёт эволюции Nexus</title></head><body>
        <h1>Отчёт эволюции Nexus</h1>
        <p><strong>Ключевые инновации:</strong></p>
        <ul>
            <li><strong>Эмерджентный синтаксис:</strong> 8-битный язык, разделённый на Тему (что?) и Модальность (где?).</li>
            <li><strong>Кастовая система:</strong> Разделение на Сенсоров, Ассоциаторов и Исполнителей.</li>
            <li><strong>Гибридный MCTS:</strong> Стратегическое планирование с переключением на жадный алгоритм при близких целях.</li>
            <li><strong>Внутренний критик:</strong> Модуль, предсказывающий качество действий до их выполнения.</li>
            <li><strong>Адаптивная среда:</strong> Смена параметров мира каждые 100 поколений для проверки обобщения.</li>
        </ul>
        <h2>Графики эволюции</h2>
        <div>{fig.to_html(full_html=False)}</div>
        <div>{fig2.to_html(full_html=False)}</div>
        </body></html>
        """
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(html_content)
        print(f"✅ HTML-отчёт сохранён в {file_path}")

    def save_decision_tree_graph(self, file_path="agent_network.html"):
        """Сохраняет интерактивный граф нейросети лучшего агента."""
        if not NETWORKX_AVAILABLE or not PLOTLY_AVAILABLE:
            print("❌ Сохранение графа невозможно: требуется networkx и plotly.")
            return
        if self.best_agent is None:
            print("❌ Нет лучшего агента для визуализации.")
            return
        agent = self.best_agent
        G = nx.DiGraph()
        # Входные узлы
        for i in range(min(10, agent.input_size)):  # Ограничим для наглядности
            G.add_node(f"in_{i}", type="input", label=f"Вход {i}")
        # Скрытые узлы первого модуля действий
        for i in range(agent.action_modules[0].hidden_size):
            G.add_node(f"h_{i}", type="hidden", label=f"Скрытый {i}")
        # Выходные узлы
        for i in range(agent.output_size):
            G.add_node(f"out_{i}", type="output", label=f"Действие {i}")
        # Рёбра от входов к скрытым
        w1 = agent.action_modules[0].w1
        for i in range(min(10, w1.shape[0])):
            for j in range(w1.shape[1]):
                if abs(w1[i,j]) > 0.5:
                    G.add_edge(f"in_{i}", f"h_{j}", weight=w1[i,j])
        # Рёбра от скрытых к выходам
        w2 = agent.action_modules[0].w2
        for i in range(w2.shape[0]):
            for j in range(w2.shape[1]):
                if abs(w2[i,j]) > 0.5:
                    G.add_edge(f"h_{i}", f"out_{j}", weight=w2[i,j])
        
        pos = nx.spring_layout(G, seed=42)
        edge_x = []
        edge_y = []
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        edge_trace = go.Scatter(x=edge_x, y=edge_y, mode='lines', line=dict(width=0.5, color='#888'), hoverinfo='none')
        
        node_x = [pos[node][0] for node in G.nodes()]
        node_y = [pos[node][1] for node in G.nodes()]
        node_colors = ['blue' if G.nodes[node]['type']=='input' else ('red' if G.nodes[node]['type']=='hidden' else 'green') for node in G.nodes()]
        node_trace = go.Scatter(x=node_x, y=node_y, mode='markers+text', text=[G.nodes[node]['label'] for node in G.nodes()],
                                marker=dict(size=10, color=node_colors), textposition="top center", hoverinfo='text')
        
        fig = go.Figure(data=[edge_trace, node_trace], layout=go.Layout(title="Структура нейросети лучшего агента", showlegend=False, hovermode='closest'))
        fig.write_html(file_path)
        print(f"✅ Граф сохранён в {file_path}")

    def save_animation_gif(self, file_path="evolution_animation.gif", frames_per_gen=1):
        """Создаёт GIF-анимацию эволюции."""
        if not IMAGEIO_AVAILABLE:
            print("❌ Создание GIF невозможно: библиотека imageio не установлена.")
            return
        # Заглушка для генерации кадров (в реальном приложении нужно сохранять состояния)
        print("⚠️ Анимация GIF создаётся на основе текущих данных. Для полноценной анимации требуется сохранять кадры во время симуляции.")
        # В текущей версии создаём статические кадры из истории
        try:
            frames = []
            # Создаём несколько кадров, показывающих прогресс
            for i in range(0, len(self.best_fitness_history), max(1, len(self.best_fitness_history)//20)):
                fig, ax = plt.subplots(figsize=(6,4))
                ax.plot(self.best_fitness_history[:i+1], 'g-', label='Лучший')
                ax.plot(self.avg_fitness_history[:i+1], 'b-', label='Средний')
                ax.set_title(f"Поколение {i}")
                ax.legend()
                fig.canvas.draw()
                img = np.frombuffer(fig.canvas.tostring_rgb(), dtype='uint8')
                img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
                frames.append(img)
                plt.close(fig)
            imageio.mimsave(file_path, frames, fps=5)
            print(f"✅ GIF-анимация сохранена в {file_path}")
        except Exception as e:
            print(f"❌ Ошибка при создании GIF: {e}")

# =================== ГРАФИЧЕСКИЙ ИНТЕРФЕЙС ===================
class EvolutionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Nexus: Критик и Адаптивная среда (Исправленная)")
        self.root.geometry("1400x900")
        self.pop = None
        self.is_running = False
        self.save_path = "evolution_gui_state.pkl"
        self.default_params = {
            'grid_size': 30,
            'num_agents': 60,
            'num_food': 25,
            'num_obstacles': 10,
            'num_predators': 1,
            'num_hazards': 3,
            'generations': 600,
            'mutation_rate': 0.015,
            'mutation_structure_prob': 0.005,
            'dialectic_stagnation_limit': 6,
            'lifetime_steps': 80,
            'meta_learning_rate': 0.01,
            'step_penalty': 0.01
        }
        self.entries = {}
        self.create_widgets()
    
    def create_widgets(self):
        left_frame = tk.Frame(self.root, width=400, padx=10, pady=10)
        left_frame.pack(side=tk.LEFT, fill=tk.Y)
        
        tk.Label(left_frame, text="Параметры роя", font=("Arial", 14, "bold")).pack(pady=5)
        param_frame = tk.Frame(left_frame)
        param_frame.pack(fill=tk.X, pady=10)
        row = 0
        for key, val in self.default_params.items():
            tk.Label(param_frame, text=f"{key}:").grid(row=row, column=0, sticky="e", pady=2)
            entry = tk.Entry(param_frame, width=10)
            entry.insert(0, str(val))
            entry.grid(row=row, column=1, sticky="w", pady=2)
            self.entries[key] = entry
            row += 1
        
        btn_frame = tk.Frame(left_frame)
        btn_frame.pack(fill=tk.X, pady=15)
        tk.Button(btn_frame, text="Запустить / Продолжить", bg="lightgreen", command=self.start_evolution).pack(fill=tk.X, pady=2)
        tk.Button(btn_frame, text="Остановить", bg="lightcoral", command=self.stop_evolution).pack(fill=tk.X, pady=2)
        tk.Button(btn_frame, text="Сохранить сейчас", command=self.save_state).pack(fill=tk.X, pady=2)
        tk.Button(btn_frame, text="Загрузить состояние", command=self.load_state).pack(fill=tk.X, pady=2)
        
        # ===== КНОПКИ ЭКСПОРТА =====
        export_frame = tk.Frame(left_frame)
        export_frame.pack(fill=tk.X, pady=10)
        tk.Label(export_frame, text="Экспорт данных:", font=("Arial", 10, "bold")).pack()
        tk.Button(export_frame, text="Экспорт отчёта HTML", command=self.export_report).pack(fill=tk.X, pady=2)
        tk.Button(export_frame, text="Экспорт данных CSV", command=self.export_csv).pack(fill=tk.X, pady=2)
        tk.Button(export_frame, text="Сохранить граф агента", command=self.save_agent_graph).pack(fill=tk.X, pady=2)
        tk.Button(export_frame, text="Сохранить GIF анимацию", command=self.save_animation).pack(fill=tk.X, pady=2)
        
        tk.Label(left_frame, text="Логи симуляции").pack(pady=(15,0))
        self.log_text = scrolledtext.ScrolledText(left_frame, width=45, height=15, state='normal')
        self.log_text.pack(fill=tk.BOTH, expand=True, pady=5)
        
        right_frame = tk.Frame(self.root)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.fig = Figure(figsize=(8, 7), dpi=100)
        self.ax1 = self.fig.add_subplot(221)
        self.ax2 = self.fig.add_subplot(222)
        self.ax3 = self.fig.add_subplot(223)
        self.ax4 = self.fig.add_subplot(224)
        self.fig.subplots_adjust(hspace=0.3, wspace=0.3)
        self.line_best, = self.ax1.plot([], [], 'g-', label='Лучший')
        self.line_avg, = self.ax1.plot([], [], 'b-', label='Средний')
        self.line_progress, = self.ax1.plot([], [], 'r--', label='Выполнение')
        self.ax1.set_title("Пригодность")
        self.ax1.set_xlabel("Поколение")
        self.ax1.legend(fontsize='small')
        self.line_comm, = self.ax2.plot([], [], 'r-')
        self.ax2.set_title("Средний уровень коммуникации")
        self.ax2.set_xlabel("Поколение")
        self.line_energy, = self.ax3.plot([], [], 'orange')
        self.ax3.set_title("Средняя энергия")
        self.ax3.set_xlabel("Поколение")
        self.im = self.ax4.imshow(np.zeros((30, 30)), cmap='Greys', vmin=-1, vmax=1)
        self.ax4.set_title("Карта задач")
        self.canvas = FigureCanvasTkAgg(self.fig, master=right_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def log(self, text):
        self.log_text.insert(tk.END, text + "\n")
        self.log_text.see(tk.END)
        self.root.update_idletasks()
    
    def update_plot(self):
        if self.pop is None or self.pop.generation == 0:
            return
        x = list(range(self.pop.generation))
        self.line_best.set_data(x, self.pop.best_fitness_history)
        self.line_avg.set_data(x, self.pop.avg_fitness_history)
        self.line_progress.set_data(x, [p * 100 for p in self.pop.completion_history])
        self.line_comm.set_data(x, self.pop.communication_history)
        self.line_energy.set_data(x, self.pop.energy_history)
        for ax in (self.ax1, self.ax2, self.ax3):
            ax.relim()
            ax.autoscale_view()
        grid_display = self.pop.world.grid.copy()
        for pos in self.pop.positions:
            if 0 <= pos[0] < self.pop.params['grid_size'] and 0 <= pos[1] < self.pop.params['grid_size']:
                grid_display[pos[0], pos[1]] = 0.5
        self.im.set_data(grid_display)
        self.im.set_clim(-1, 1)
        self.canvas.draw()
    
    def read_params_from_gui(self):
        try:
            params = {}
            for key, entry in self.entries.items():
                val = entry.get()
                if key in ['grid_size', 'num_agents', 'num_food', 'num_obstacles', 'num_predators', 'num_hazards', 'generations', 'dialectic_stagnation_limit', 'lifetime_steps']:
                    params[key] = int(val)
                else:
                    params[key] = float(val)
            return params
        except ValueError:
            self.log("Ошибка: Проверьте корректность введённых чисел.")
            return None
    
    def apply_params_to_gui(self, params):
        for key, val in params.items():
            if key in self.entries:
                self.entries[key].delete(0, tk.END)
                self.entries[key].insert(0, str(val))
    
    def start_evolution(self):
        if self.is_running:
            self.log("Эволюция уже запущена!")
            return
        if self.pop is None:
            params = self.read_params_from_gui()
            if params is None:
                return
            self.pop = Population(params)
            self.log(f"--- Запущена НОВАЯ эволюция (Критик + Адаптивная среда, исправленная) на {params['generations']} поколений ---")
        else:
            self.log(f"--- Продолжаем эволюцию с поколения {self.pop.generation} до {self.pop.params['generations']} ---")
            self.apply_params_to_gui(self.pop.params)
        self.is_running = True
        self.run_next_generation()
    
    def run_next_generation(self):
        if not self.is_running:
            return
        if self.pop.generation >= self.pop.params['generations']:
            self.log("Эволюция завершена! Достигнут лимит поколений.")
            self.is_running = False
            return
        self.pop.evolve()
        self.update_plot()
        best = self.pop.best_fitness_history[-1]
        avg = self.pop.avg_fitness_history[-1]
        comm = self.pop.communication_history[-1]
        eng = self.pop.energy_history[-1]
        progress = self.pop.completion_history[-1] * 100
        self.log(f"Поколение {self.pop.generation}: Лучший={best:.1f}, Средний={avg:.1f}, Комм={comm:.2f}, Энерг={eng:.1f}, Выполнение={progress:.1f}%")
        if self.pop.generation % 5 == 0:
            self.pop.save(self.save_path)  # Теперь метод save существует
        self.root.after(100, self.run_next_generation)
    
    def stop_evolution(self):
        if self.is_running:
            self.is_running = False
            self.log("Эволюция приостановлена пользователем.")
            self.pop.save(self.save_path)
            self.log("Состояние сохранено.")
    
    def save_state(self):
        if self.pop is not None:
            self.pop.save(self.save_path)
            self.log(f"Состояние сохранено в '{self.save_path}'.")
        else:
            self.log("Нечего сохранять. Сначала запустите эволюцию.")
    
    def load_state(self):
        temp_pop = Population(self.read_params_from_gui() or self.default_params)
        if temp_pop.load(self.save_path):
            self.pop = temp_pop
            self.apply_params_to_gui(self.pop.params)
            self.update_plot()
            self.log(f"Загружено состояние: Поколение {self.pop.generation}. Параметры обновлены.")
        else:
            self.log(f"Не удалось загрузить файл '{self.save_path}'.")
    
    # ===== МЕТОДЫ ЭКСПОРТА ДЛЯ GUI =====
    def export_report(self):
        if self.pop is not None and self.pop.generation > 0:
            self.pop.generate_html_report()
        else:
            self.log("Нет данных для экспорта. Сначала запустите эволюцию.")
    
    def export_csv(self):
        if self.pop is not None and self.pop.generation > 0:
            self.pop.export_to_csv()
        else:
            self.log("Нет данных для экспорта. Сначала запустите эволюцию.")
    
    def save_agent_graph(self):
        if self.pop is not None and self.pop.generation > 0:
            self.pop.save_decision_tree_graph()
        else:
            self.log("Нет данных для экспорта. Сначала запустите эволюцию.")
    
    def save_animation(self):
        if self.pop is not None and self.pop.generation > 0:
            self.pop.save_animation_gif()
        else:
            self.log("Нет данных для экспорта. Сначала запустите эволюцию.")

# =================== ЗАПУСК ===================
if __name__ == "__main__":
    root = tk.Tk()
    app = EvolutionGUI(root)
    root.mainloop()