"""A module to load AMBRA data into a galaxy object.

AMBRA is stored as MP-Gadget PIG (particles in group) bigfiles with SUBFIND
subhalo catalogues, ``PIG_<snapshot>_subfind``. A galaxy is a SUBFIND subhalo.
The reading itself is done by ``load_mp_gadget``.

Example usage::

    from synthesizer.load_data.load_ambra import load_AMBRA

    # Load three subhaloes of snapshot 53
    galaxies = load_AMBRA(53, [0, 1, 2])
"""

import os

import numpy as np

from .load_mp_gadget import MPGadgetDataHolder, load_mp_gadget


class AMBRADataHolder(MPGadgetDataHolder):
    """A holder for one AMBRA snapshot, see `MPGadgetDataHolder`.

    No AMBRA run log with the softening was found, so it is MP-Gadget's
    default (1/30 of the mean dark matter separation) worked out from the
    header. Pass `softening_length` (ckpc/h) to override it.
    """

    def __init__(
        self,
        snapshot,
        ambra_data_folder="/hildafs/datasets/Asterix/AMBRA/PIG/",
        sunset_data_folder=None,
        softening_length=None,
    ):
        """Initialize the AMBRADataHolder object.

        Args:
            snapshot (int):
                Snapshot number, e.g. 53 for `PIG_053_subfind`.
            ambra_data_folder (str):
                Location of the AMBRA `PIG_<snapshot>_subfind` files.
            sunset_data_folder (str):
                Location of sunset files holding `PIG_<snapshot>_subfind/4/
                MetSurfaceDensity`. Optional (default is `None`: not loaded).
            softening_length (float):
                Gravitational softening in ckpc/h (default is `None`: from
                the header).
        """
        self.snapshot = int(snapshot)
        pig_name = f"PIG_{self.snapshot:03d}_subfind"
        super().__init__(
            os.path.join(ambra_data_folder, pig_name),
            sunset_path=None
            if sunset_data_folder is None
            else os.path.join(sunset_data_folder, pig_name),
            groups="subhalo",
            softening_length=softening_length,
        )


def load_AMBRA(
    snapshot,
    subhalo_ids,
    dataholder=None,
    ambra_data_folder="/hildafs/datasets/Asterix/AMBRA/PIG/",
    sunset_data_folder=None,
    center=False,
    load_gas=True,
    load_black_holes=True,
    dtype=np.float64,
):
    """Load AMBRA galaxies (SUBFIND subhaloes) into a galaxy object.

    Args:
        snapshot (int):
            snapshot number to extract AMBRA galaxies from, e.g. 53,
            note the exact redshift is pulled from the file header
        subhalo_ids (array):
            the subhalo indices (rows of the SubGroups blocks) to load
        dataholder (AMBRADataHolder object):
            gives access to all data of a particular AMBRA snapshot
            (default is `None` and one is made for the given snapshot)
        ambra_data_folder (str):
            location of the AMBRA `PIG_<snapshot>_subfind` files. Only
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
        print(f"Loading in AMBRA data from snapshot {snapshot}...")
        dataholder = AMBRADataHolder(
            snapshot,
            ambra_data_folder=ambra_data_folder,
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
