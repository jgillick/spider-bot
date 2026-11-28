from collections.abc import Callable

import torch
import genesis as gs

from genesis_forge import GenesisEnv
from genesis_forge.managers import CommandManager, AttitudeCommandManager
from genesis_forge.managers.command.attitude_command import AttitudeCommandRange
from genesis_forge.managers.command.command_manager import CommandRange

# Takes the environment ids being resampled, returns a bool tensor of which are on flat terrain
FlatTerrainFn = Callable[[torch.Tensor], torch.Tensor]


def _off_flat(env_ids: torch.Tensor, on_flat: FlatTerrainFn) -> torch.Tensor:
    env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=gs.device)
    return env_ids[~on_flat(env_ids)]


class FlatTerrainHeightCommandManager(CommandManager):
    """
    A height command that is only sampled from the range on flat terrain.
    Everywhere else it's held at `default_height`.

    Args:
        env: The environment to control
        range: The height range used on flat terrain
        default_height: The height commanded off flat terrain
        on_flat: Returns which of the given environment ids are on flat terrain
        resample_time_sec: The time interval between changing the command
    """

    def __init__(
        self,
        env: GenesisEnv,
        range: CommandRange,
        default_height: float,
        on_flat: FlatTerrainFn,
        resample_time_sec: float | None = 5.0,
    ):
        super().__init__(env, range=range, resample_time_sec=resample_time_sec)
        self.default_height = default_height
        self.on_flat = on_flat

    def resample_command(self, env_ids: torch.Tensor):
        super().resample_command(env_ids)
        self._command[_off_flat(env_ids, self.on_flat), :] = self.default_height


class FlatTerrainAttitudeCommandManager(AttitudeCommandManager):
    """
    An attitude command that is only sampled from the range on flat terrain.
    Everywhere else the robot is commanded to stay level.

    Args:
        env: The environment to control
        range: The pitch and roll ranges used on flat terrain, in radians
        on_flat: Returns which of the given environment ids are on flat terrain
        resample_time_sec: The time interval between changing the command
        level_probability: The probability of a flat terrain environment being
                           commanded to stay level
    """

    def __init__(
        self,
        env: GenesisEnv,
        range: AttitudeCommandRange,
        on_flat: FlatTerrainFn,
        resample_time_sec: float | None = 5.0,
        level_probability: float = 0.0,
    ):
        super().__init__(
            env,
            range=range,
            resample_time_sec=resample_time_sec,
            level_probability=level_probability,
        )
        self.on_flat = on_flat

    def resample_command(self, env_ids: torch.Tensor):
        super().resample_command(env_ids)
        self._command[_off_flat(env_ids, self.on_flat), :] = 0.0
