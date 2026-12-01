"""Fill missing GLORYS concentration and thickness over ocean, in place."""

import dask
import xarray as xr

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

DATA_DIR = Path("/lus/scratch/PGooya/data/glorys/glorys_daily_25")
MASK_FILE = Path("/lus/scratch/PGooya/data/glorys/static_25/glorys_mask_3D.nc")
MASK_VARIABLE = "mask"
OCEAN_VALUE = 1  # Set to 0 for a mask with 0=ocean and 1=land.
VARIABLES = ("siconc", "sithick")
GRID_DIMS = ("latitude", "longitude")


def main():
    if OCEAN_VALUE not in (0, 1):
        raise ValueError("OCEAN_VALUE must be 0 or 1.")
    sources = []
    for variable in VARIABLES:
        matches = sorted(DATA_DIR.glob(f"glorys_daily_{variable}_*.nc"))
        if not matches:
            raise FileNotFoundError(f"No GLORYS {variable} files found in {DATA_DIR}.")
        sources.extend((source, variable) for source in matches)

    with xr.open_dataset(MASK_FILE) as mask_ds:
        mask = mask_ds[MASK_VARIABLE].load()
    if "depth" in mask.dims:
        mask = mask.isel(depth = 0)
    if set(mask.dims) != set(GRID_DIMS) or any(dim not in mask.indexes for dim in GRID_DIMS):
        raise ValueError("Expected a 2D mask with latitude and longitude coordinates.")
    if not bool((mask.isnull() | mask.isin([0, 1])).all()):
        raise ValueError("Expected only 0, 1, or missing values in the surface mask.")
    ocean = (mask == OCEAN_VALUE).reset_coords(drop=True)
    if not bool(ocean.any()):
        raise ValueError("The surface mask contains no ocean cells.")

    staged = []
    with ExitStack() as stack, dask.config.set(scheduler="single-threaded"):
        for source, variable in sources:
            print(f"Staging {source}", flush=True)
            with xr.open_dataset(source, chunks={"time": 7}, engine="netcdf4") as ds:
                field = ds[variable]
                if set(field.dims) != {"time", *GRID_DIMS}:
                    raise ValueError(
                        f"Expected {variable} on a time/latitude/longitude grid: {source}"
                    )
                if any(
                    dim not in field.indexes or not field.indexes[dim].equals(ocean.indexes[dim])
                    for dim in GRID_DIMS
                ):
                    raise ValueError(f"Mask coordinates do not exactly match {source}.")

                filled = field.fillna(0).where(ocean).transpose(*field.dims)
                filled.attrs = field.attrs.copy()
                # Keep physical zero distinct from the on-disk missing value.
                filled.encoding = field.encoding.copy()
                for key in (
                    "dtype",
                    "_FillValue",
                    "missing_value",
                    "scale_factor",
                    "add_offset",
                    "_Unsigned",
                ):
                    filled.encoding.pop(key, None)
                updated = ds.assign({variable: filled})

                work = stack.enter_context(
                    TemporaryDirectory(dir=source.parent, prefix=".sea-ice-")
                )
                temporary = Path(work) / "updated.part"
                updated.to_netcdf(temporary, engine="netcdf4")
            staged.append((temporary, source))

        # All files have been written and closed before replacing any originals.
        for temporary, source in staged:
            temporary.replace(source)
            print(f"Replaced {source}", flush=True)


if __name__ == "__main__":
    main()
