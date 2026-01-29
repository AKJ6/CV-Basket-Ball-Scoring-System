import numpy as np
import math


class AppearanceIDManager:
    def __init__(self, max_memory=50):
        self.memory = {}          # global_id -> signature
        self.next_gid = 1
        self.max_memory = max_memory

    # ----------------------------
    # Utility
    # ----------------------------
    def cosine_sim(self, a, b):
        a = np.array(a)
        b = np.array(b)
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)

    # ----------------------------
    # Signature builder
    # ----------------------------
    def build_signature(
        self,
        team,
        area,
        height_ratio,
        motion_vec
    ):
        team_code = {
            "BLUE": 1.0,
            "BLACK": -1.0,
            "UNKNOWN": 0.0
        }.get(team, 0.0)

        dx, dy = motion_vec
        motion_mag = math.hypot(dx, dy)

        return np.array([
            team_code,
            area / 10000.0,
            height_ratio,
            dx / (motion_mag + 1e-6),
            dy / (motion_mag + 1e-6)
        ])

    # ----------------------------
    # ID assignment
    # ----------------------------
    def assign_id(self, signature):
        best_gid = None
        best_score = 0.0

        for gid, stored_sig in self.memory.items():
            score = self.cosine_sim(signature, stored_sig)
            if score > best_score:
                best_score = score
                best_gid = gid

        if best_score > 0.85:
            return best_gid

        gid = self.next_gid
        self.next_gid += 1

        if len(self.memory) >= self.max_memory:
            self.memory.pop(next(iter(self.memory)))

        self.memory[gid] = signature
        return gid

    def update_memory(self, gid, signature):
        self.memory[gid] = signature


    def reset(self):
        self.memory.clear()
        self.next_gid = 1
