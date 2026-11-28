"""A module to load ACORN data into a galaxy object.

ACORN is stored as MP-Gadget PIG (particles in group) bigfiles with SUBFIND
subhalo catalogues, ``PIG_<snapshot>_subfind``. A galaxy is a SUBFIND subhalo.
The reading itself is done by ``load_mp_gadget``.

Example usage::

    from synthesizer.load_data.load_acorn import load_ACORN

    # Load three subhaloes of snapshot 78
    galaxies = load_ACORN(78, [0, 1, 2])
"""

import os

import numpy as np

from .load_mp_gadget import MPGadgetDataHolder, load_mp_gadget

# Gravitational softening of ACORN in ckpc/h, as printed in the run log
# (1/30 of the mean dark matter separation, 100 Mpc/h / 4096 / 30)
ACORN_SOFTENING = 0.813802


class ACORNDataHolder(MPGadgetDataHolder):
    """A holder for one ACORN snapshot, see `MPGadgetDataHolder`."""

    def __init__(
        self,
        snapshot,
        acorn_data_folder="/hildafs/datasets/ACORN/PIG_subfind/",
        sunset_data_folder=None,
    ):
        """Initialize the ACORNDataHolder object.

        Args:
            snapshot (int):
                Snapshot number, e.g. 78 for `PIG_078_subfind`.
            acorn_data_folder (str):
                Location of the ACORN `PIG_<snapshot>_subfind` files.
            sunset_data_folder (str):
                Location of sunset files holding `PIG_<snapshot>_subfind/4/
                MetSurfaceDensity`. Optional (default is `None`: not loaded).
        """
        self.snapshot = int(snapshot)
        pig_name = f"PIG_{self.snapshot:03d}_subfind"
        super().__init__(
            os.path.join(acorn_data_folder, pig_name),
            sunset_path=None
            if sunset_data_folder is None
            else os.path.join(sunset_data_folder, pig_name),
            groups="subhalo",
            softening_length=ACORN_SOFTENING,
        )


def load_ACORN(
    snapshot,
    subhalo_ids,
    dataholder=None,
    acorn_data_folder="/hildafs/datasets/ACORN/PIG_subfind/",
    sunset_data_folder=None,
    center=False,
    load_gas=True,
    load_black_holes=True,
    dtype=np.float64,
):
    """Load ACORN galaxies (SUBFIND subhaloes) into a galaxy object.

    Args:
        snapshot (int):
            snapshot number to extract ACORN galaxies from, e.g. 78,
            note the exact redshift is pulled from the file header
        subhalo_ids (array):
            the subhalo indices (rows of the SubGroups blocks) to load
        dataholder (ACORNDataHolder object):
            gives access to all data of a particular ACORN snapshot
            (default is `None` and one is made for the given snapshot)
        acorn_data_folder (str):
            location of the ACORN `PIG_<snapshot>_subfind` files. Only
            required if dataholder is `None`
        sunset_data_folder (str):
            location of sunset files with `4/MetSurfaceDensity`. Only used
            if dataholder is `None` (default is `None`)
        center (bool):
            whether or not to center the galaxy on the subhalo position
            (SubhaloPos) (default is False)
        load_gas (bool):
            whether or not to load the gas particles (default is True)
        load_black_holes (bool):
            whether or not to load the black holes (default is True)
        dtype (type):
            The numpy dtype to cast all numerical particle arrays to.
            Defaults to np.float64 to match standard SPS grids. Set to
            np.float32 (with Grid(use_precision=np.float32)) to reduce
            memory.

    Returns:
        galaxies (list):
            `ParticleGalaxy` objects containing the stars, gas and black
            hole components
    """
    if dataholder is None:
        print(f"Loading in ACORN data from snapshot {snapshot}...")
        dataholder = ACORNDataHolder(
            snapshot,
            acorn_data_folder=acorn_data_folder,
            sunset_data_folder=sunset_data_folder,
        )
    return load_mp_gadget(
        dataholder,
        subhalo_ids,
        center=center,
        load_gas=load_gas,
        load_black_holes=load_black_holes,
        dtype=dtype,
    )
