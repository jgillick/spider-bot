import torch
import genesis as gs
from genesis_forge import GenesisEnv
from genesis.utils.geom import transform_by_quat, inv_quat
from genesis_forge.utils import links_by_name_pattern


# Knee joint and foot center in the foot link frame (meters), from model/v2/SpiderBot.xml
KNEE_POS_IN_FOOT = [-0.0186, 0.0, 0.215]
FOOT_POS_IN_FOOT = [-0.0101, -0.0811, -0.0213]


class FootAngleMdp:
    """
    A class that tracks the angle of the tibia, and provides penalties and termination conditions
    if the leg is angled under the body.
    The penalty is the sum of how far each tibia leans in, under the body.

    Args:
        env: The environment to penalize.
        target_angle: The target foot angle. Anything less than this will be penalized.
    """

    def __init__(self, env: GenesisEnv, foot_name_pattern: str):
        self.env = env
        self.foot_name_pattern = foot_name_pattern

    def build(self):
        # Get foot link indices
        self._foot_links_idx = []
        for link in links_by_name_pattern(self.env.robot, self.foot_name_pattern):
            self._foot_links_idx.append(link.idx_local)

        # Buffers
        self.step_leg_angle = torch.zeros(
            self.env.num_envs, len(self._foot_links_idx), device=gs.device
        )

    def calculate_leg_angle(self):
        robot = self.env.robot
        self.step_leg_angle = calculate_leg_angles(
            robot.get_links_pos(links_idx_local=self._foot_links_idx),
            robot.get_links_quat(links_idx_local=self._foot_links_idx),
            robot.get_pos(),
            robot.get_quat(),
        )

    def terminate(self, env: GenesisEnv, angle_threshold: float = -0.75):
        """
        Terminate if any leg is angled under the body by more than the threshold.
        """
        self.calculate_leg_angle()
        return torch.sum(self.step_leg_angle <= angle_threshold, dim=-1) > 0

    def reward(self, env: GenesisEnv, target_angle: float = 0.0):
        """
        Calculate the reward for the leg angle.
        """
        angles = self.step_leg_angle
        return torch.abs(torch.sum(angles * (angles < target_angle), dim=1))


def calculate_leg_angles(
    foot_pos: torch.Tensor,
    foot_quats: torch.Tensor,
    body_pos: torch.Tensor,
    body_quat: torch.Tensor,
) -> torch.Tensor:
    """
    Calculate how far each tibia leans out from (positive) or in under (negative) the body.

    This is the component of the knee-to-foot direction, in the body frame, that points
    horizontally away from the body center (the sine of the lean angle from vertical).

    Args:
        foot_pos: World-frame positions of the foot links, shape (..., n_feet, 3).
        foot_quats: World-frame quaternions of the foot links, shape (..., n_feet, 4).
        body_pos: World-frame position of the body, shape (..., 3).
        body_quat: World-frame quaternion of the body, shape (..., 4).

    Returns:
        The leg angle of each foot, shape (..., n_feet), in the range [-1, 1].
    """
    knee = torch.tensor(KNEE_POS_IN_FOOT, device=foot_quats.device)
    foot = torch.tensor(FOOT_POS_IN_FOOT, device=foot_quats.device)
    knee = foot_pos + transform_by_quat(knee.expand_as(foot_pos), foot_quats)
    foot = foot_pos + transform_by_quat(foot.expand_as(foot_pos), foot_quats)

    # Move into the body frame
    inv_body_quat = inv_quat(body_quat).unsqueeze(-2).expand_as(foot_quats).contiguous()
    tibia = transform_by_quat(foot - knee, inv_body_quat)
    knee = transform_by_quat(knee - body_pos.unsqueeze(-2), inv_body_quat)

    # Project the tibia direction onto the horizontal direction from the body center to the knee
    tibia = tibia / torch.linalg.norm(tibia, dim=-1, keepdim=True)
    outward = knee[..., :2] / torch.linalg.norm(knee[..., :2], dim=-1, keepdim=True)
    return torch.sum(tibia[..., :2] * outward, dim=-1)
