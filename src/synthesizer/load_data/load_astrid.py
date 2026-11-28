"""A module to load ASTRID data into a galaxy object.

ASTRID is stored as MP-Gadget PIG (particles in group) bigfiles with SUBFIND
subhalo catalogues, ``PIG_<snapshot>_subfind``. A galaxy is a SUBFIND subhalo.
The reading itself is done by ``load_mp_gadget``.

Example usage::

    from synthesizer.load_data.load_astrid import load_Astrid

    # Load three subhaloes of snapshot 609 (z=0.7)
    galaxies = load_Astrid(609, [0, 1, 2])
"""

import os

import numpy as np

from .load_mp_gadget import MPGadgetDataHolder, load_mp_gadget

# Gravitational softening of ASTRID, 1.5 ckpc/h
ASTRID_SOFTENING = 1.5


class AstridDataHolder(MPGadgetDataHolder):
    """A holder for one ASTRID snapshot, see `MPGadgetDataHolder`."""

    def __init__(
        self,
        snapshot,
        astrid_data_folder="/hildafs/datasets/Asterix/PIG2/",
        sunset_data_folder=None,
    ):
        """Initialize the AstridDataHolder object.

        Args:
            snapshot (int):
                Snapshot number, e.g. 609 for `PIG_609_subfind` (z=0.7).
            astrid_data_folder (str):
                Location of the ASTRID `PIG_<snapshot>_subfind` files.
            sunset_data_folder (str):
                Location of the sunset files holding the line of sight metal
                surface density of each star, `PIG_<snapshot>_subfind/4/
                MetSurfaceDensity`. Optional (default is `None`: not loaded).
        """
        self.snapshot = int(snapshot)
        pig_name = f"PIG_{self.snapshot:03d}_subfind"
        super().__init__(
            os.path.join(astrid_data_folder, pig_name),
            sunset_path=None
            if sunset_data_folder is None
            else os.path.join(sunset_data_folder, pig_name),
            groups="subhalo",
            softening_length=ASTRID_SOFTENING,
        )


def load_Astrid(
    snapshot,
    subhalo_ids,
    dataholder=None,
    astrid_data_folder="/hildafs/datasets/Asterix/PIG2/",
    sunset_data_folder=None,
    center=False,
    load_gas=True,
    load_black_holes=True,
    dtype=np.float64,
):
    """Load ASTRID galaxies (SUBFIND subhaloes) into a galaxy object.

    Args:
        snapshot (int):
            snapshot number to extract ASTRID galaxies from, e.g. 609,
            note the exact redshift is pulled from the ASTRID file header
        subhalo_ids (array):
            contains all the subhalo indices (rows of the SubGroups blocks)
            to include in your galaxy object. Required: a snapshot holds
            tens of millions of subhaloes, so there is no "take every
            galaxy" default
        dataholder (AstridDataHolder object):
            gives access to all data of a particular ASTRID snapshot
            (default is `None` and dataholder class will be generated from
            the ASTRID file for the given snapshot)
        astrid_data_folder (str):
            location of the ASTRID `PIG_<snapshot>_subfind` files. Only
            required if dataholder is `None`
        sunset_data_folder (str):
            location of the sunset files with `4/MetSurfaceDensity`. If
            given, the stars get a `met_surface_densities` attribute (code
            units). Only used if dataholder is `None` (default is `None`)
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
        galaxies (object):
            `ParticleGalaxy` object containing specified
            stars, gas and black hole components
    """
    if dataholder is None:
        print(f"Loading in ASTRID data from snapshot {snapshot}...")
        dataholder = AstridDataHolder(
            snapshot,
            astrid_data_folder=astrid_data_folder,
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
