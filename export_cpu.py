"""CPU-only DreamWaQ policy exporter (no IsaacGym, no GPU).

Reads a training checkpoint, rebuilds ActorCriticDreamWaQ on CPU with the
go2_stand dimensions, loads the weights, and exports the deployment model to
logs/go2_stand/exported/policies/policy_dwaq.pt.

This runs WITHOUT touching the GPU, so it can be used WHILE training is
running. Usage:
    python export_cpu.py <run_dir> <checkpoint>
    e.g. python export_cpu.py Nov11_17-38-31_ 13000
"""
import copy
import os
import sys

import torch

# Make rsl_rl importable without importing isaacgym.
REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO, "rsl_rl"))
from rsl_rl.modules import ActorCriticDreamWaQ  # noqa: E402


# --- go2_stand fixed dimensions (must match Go2_Stand_Config.py) ---
NUM_OBS = 54               # num_single_obs
NUM_PRIVILEGED_OBS = 106   # single_num_privileged_obs
NUM_ACTIONS = 12
NUM_HISTORY_OBS = 270      # num_obs_hist(5) * num_single_obs(54)
NUM_LATENT_DIMS = 16
NUM_EXPLICIT_DIMS = 3      # estimated base lin_vel
CENET_OUT_DIM = NUM_LATENT_DIMS + NUM_EXPLICIT_DIMS  # 19

POLICY_CFG = dict(
    init_noise_std=1.0,
    actor_hidden_dims=[512, 256, 128],
    critic_hidden_dims=[512, 256, 128],
    activation="elu",
)


class PolicyExporterDWAQ(torch.nn.Module):
    """Mirror of legged_gym.utils.helpers.PolicyExporterDWAQ (no isaacgym import)."""

    def __init__(self, actor_critic):
        super().__init__()
        self.actor = copy.deepcopy(actor_critic.actor)
        self.encoder = copy.deepcopy(actor_critic.encoder)
        self.encode_mean_latent = copy.deepcopy(actor_critic.encode_mean_latent)
        self.encode_mean_vel = copy.deepcopy(actor_critic.encode_mean_vel)
        self.num_obs = int(actor_critic.num_obs)
        self.actor.eval()
        self.encoder.eval()

    def forward(self, obs_history):
        # obs_history: [hist_frames..., current_obs(num_obs)] — means for deterministic deploy
        hist = obs_history[:, : -self.num_obs]
        obs = obs_history[:, -self.num_obs:]
        h = self.encoder(hist)
        mean_latent = self.encode_mean_latent(h)
        mean_vel = self.encode_mean_vel(h)
        code = torch.cat((mean_vel, mean_latent), dim=-1)
        actor_input = torch.cat((code, obs), dim=1)
        return self.actor(actor_input)

    def export(self, path):
        os.makedirs(path, exist_ok=True)
        export_path = os.path.join(path, "policy_dwaq.pt")
        self.to("cpu")
        self.eval()
        with torch.no_grad():
            traced = torch.jit.script(self)
            traced.save(export_path)
        print(f"模型已导出至: {export_path}")


def main():
    if len(sys.argv) != 3:
        print("用法: python export_cpu.py <run_dir> <checkpoint>")
        sys.exit(1)
    run_dir, ckpt = sys.argv[1], sys.argv[2]

    ckpt_path = os.path.join(REPO, "logs", "go2_stand", run_dir, f"model_{ckpt}.pt")
    if not os.path.isfile(ckpt_path):
        print(f"找不到 checkpoint: {ckpt_path}")
        sys.exit(1)

    print(f"加载 checkpoint: {ckpt_path}")
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = loaded["model_state_dict"]
    print(f"checkpoint 迭代: {loaded.get('iter', '?')}")

    actor_critic = ActorCriticDreamWaQ(
        NUM_OBS + CENET_OUT_DIM,   # num_actor_obs = 54 + 19 = 73
        NUM_PRIVILEGED_OBS,        # num_critic_obs = 106
        NUM_ACTIONS,               # num_actions = 12
        NUM_HISTORY_OBS,           # cenet_in_dim = 270
        CENET_OUT_DIM,             # cenet_out_dim = 19
        decode_dim=NUM_OBS,        # decode_dim = 54
        **POLICY_CFG,
    )

    # 严格加载，若 key 不匹配会报错（与训练 runner 的 strict=False 不同，这里希望尽早暴露问题）
    missing, unexpected = actor_critic.load_state_dict(state, strict=False)
    if missing:
        print(f"警告 - 缺失的 key({len(missing)}): {missing[:5]}")
    if unexpected:
        print(f"警告 - 多余的 key({len(unexpected)}): {unexpected[:5]}")

    out_dir = os.path.join(REPO, "logs", "go2_stand", "exported", "policies")
    exporter = PolicyExporterDWAQ(actor_critic)
    exporter.export(out_dir)


if __name__ == "__main__":
    main()
