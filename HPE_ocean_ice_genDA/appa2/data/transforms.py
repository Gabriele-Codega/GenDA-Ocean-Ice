r"""Custom Data transformations."""

import torch
import xarray as xr

from pathlib import Path
from torch import Tensor
from typing import Optional, Sequence


class StandardizeTransform:
    r"""Creates a standardization tranform with pre-computed statistics.

    Arguments:
        path: NetCDF file or Zarr store containing mean and standard deviation statistics.
            Zarr stores are detected by a .zarr suffix or local store metadata.
        state_variables: Variables present in the non-standardized dataset for the state. if None, all variables are used.
        forcing_variables: Variables present in the non-standardized dataset for the forcing. If None, no forcing is used.
        depths: Depths to select from the dataset. If None, all depths are used.
        depth_dim_name: Name of the depth coordinate.
    """

    def __init__(
        self,
        path: str | Path,
        state_variables: Optional[Sequence[str]] = None,
        forcing_variables: Optional[Sequence[str]] = None,
        depths: Optional[Sequence[str]] = None,
        depth_dim_name: Optional[str] = 'depth'
    ):
        with self._open_stats(path) as source:
            stats = source
            if depths is not None:
                stats = stats.sel(**{depth_dim_name:depths})

            self.state_mean, self.state_std = self._stats_to_tensor(stats, state_variables)
            self._ice_channels = []
            offset = 0
            variables = stats.data_vars if state_variables is None else state_variables
            for name in variables:
                field = stats[name]
                channels = field.size // field.sizes["statistic"]
                if name in ("siconc", "sithick") and channels == 1:
                    self._ice_channels.append((name, offset))
                offset += channels
            if forcing_variables is not None:
                self.forcing_mean, self.forcing_std = self._stats_to_tensor(
                    stats, forcing_variables
                )
            else:
                self.forcing_mean = None
                self.forcing_std = None

    @staticmethod
    def _open_stats(path: str | Path) -> xr.Dataset:
        """Detect Zarr stores by path/metadata; let xarray detect NetCDF engines."""
        local_path = Path(path)
        is_zarr = str(path).rstrip("/").lower().endswith(".zarr") or (
            local_path.is_dir()
            and any((local_path / marker).is_file()
                    for marker in (".zgroup", ".zmetadata", "zarr.json"))
        )
        if is_zarr:
            return xr.open_zarr(path)
        return xr.open_dataset(path)

    @staticmethod
    def _stats_to_tensor(
        stats: xr.Dataset, variables: Optional[Sequence[str]] = None
    ) -> tuple[Tensor, Tensor]:
        r"""Converts Zarr statistics to a tensor.

        Args:
            stats: Zarr dataset containing mean and standard deviation statistics.
            variables: Variables present in the non-standardized dataset.

        Returns:
            A tuple of tensors containing mean and standard deviation statistics.
        """
        if variables is not None:
            stats = stats[variables]
        if "statistic" in stats.indexes and {"mean", "std"}.issubset(stats.indexes["statistic"]):
            stats = stats.sel(statistic=["mean", "std"])

        stats_array = stats.to_stacked_array(
            new_dim="z_total",
            sample_dims=("statistic",),
        ).transpose("z_total", ...)
        stats_tensor = torch.tensor(stats_array.load().data)
        stats_tensor = stats_tensor[None, :, :, None, None]  # [1, n_vars, 2, 1, 1]

        return stats_tensor[:, :, 0], stats_tensor[:, :, 1]

    def __call__(self, state: Tensor, forcing: Optional[Tensor] = None) -> tuple[Tensor, Optional[Tensor]]:
        r"""Applies standardization to the input tensor.

        Args:
            state: Input tensor representing the state, of shape :math:`(T, Z, Lat, Lon)`.
            forcing: Input tensor representing the forcing, of shape :math:`(T, Z, Lat, Lon)`.

        Returns:
            A tuple of tensors representing the standardized state and forcing, both of shape :math:`(T, Z, Lat, Lon)`.
        """
        state = (state - self.state_mean) / self.state_std
        if forcing is not None and self.forcing_mean is not None:
            forcing = (forcing - self.forcing_mean) / self.forcing_std

        return state, forcing

    def unstandardize(self, state: Tensor, forcing: Optional[Tensor] = None) -> tuple[Tensor, Optional[Tensor]]:
        r"""Applies unstandardization to the input tensor.

        Args:
            state: Input tensor representing the state, of shape :math:`(T, Z, Lat, Lon)`.
            forcing: Input tensor representing the forcing, of shape :math:`(T, Z, Lat, Lon)`.

        Returns:
            A tuple of tensors representing the unstandardized state and forcing, both of shape :math:`(T, Z, Lat, Lon)`.
        """
        state = (state * self.state_std.to(state.device)) + self.state_mean.to(state.device)
        if forcing is not None and self.forcing_mean is not None:
            forcing = (forcing * self.forcing_std.to(forcing.device)) + self.forcing_mean.to(forcing.device)

        return state, forcing


def postprocess_ice_outputs(
    state: Tensor,
    forcing: Optional[Tensor] = None,
    ice_presence_logits: Optional[Tensor] = None,
    *,
    transform: Optional[StandardizeTransform] = None,
    valid_mask: Optional[Tensor] = None,
) -> tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
    """Return physical-unit state and forcing, and optional ice probabilities.

    State and forcing use (..., channels, latitude, longitude) layout.
    Logits use the state layout without the channel axis. Supply a Boolean
    keep mask broadcastable to the logits for padded or otherwise invalid
    cells. Excluded probabilities are NaN. Concentration must be a fraction.
    """
    if transform is not None:
        state, forcing = transform.unstandardize(state, forcing)
    valid_sic = None
    for name, channel in transform._ice_channels:
        values = state[..., channel, :, :]
        if name == "siconc":
            valid_sic = torch.isfinite(values)
            state[..., channel, :, :] = values.clamp(0, 1)
        else:
            state[..., channel, :, :] = values.clamp_min(0)

    probabilities = None
    if ice_presence_logits is not None:
        expected_shape = (*state.shape[:-3], *state.shape[-2:])
        if ice_presence_logits.shape != expected_shape:
            raise ValueError(f"Ice-presence logits must have shape {expected_shape}.")
        probabilities = ice_presence_logits.sigmoid()
        if valid_sic is not None:
            probabilities = probabilities.masked_fill(~valid_sic, torch.nan)
        if valid_mask is not None:
            if valid_mask.dtype != torch.bool:
                raise ValueError("valid_mask must be Boolean, with True for valid cells.")
            probabilities = probabilities.masked_fill(~valid_mask.to(probabilities.device), torch.nan)

    return state, forcing, probabilities
