"""A module to load BlueTides data into a galaxy object.

BlueTides is stored as MP-Gadget PIG (particles in group) bigfiles with FOF
group catalogues, plus sunset files with the line of sight metal surface
density of each star. Galaxies are chosen by black hole: each galaxy is the
FOF group that holds one of the black holes, which are sorted by accretion
rate. The reading itself is done by ``load_mp_gadget``.

Example usage::

    from synthesizer.load_data.load_bluetides import load_BlueTides

    # Load Bluetides data for z=7
    galaxies = load_BlueTides("7")
"""

import os

import numpy as np
from unyt import Msun, c, yr

from synthesizer.exceptions import InconsistentArguments

from .load_mp_gadget import MPGadgetDataHolder, load_mp_gadget

# Location of the BlueTides PIG and sunset files (hildafs)
BLUETIDES_DATA_FOLDER = "/hildafs/datasets/public/BlueTides/"

# Snapshot of each supported redshift
BLUETIDES_SNAPSHOTS = {"6.5": 271, "7": 208, "7.5": 129, "8": 86}

# Gravitational softening of BlueTides, 1.5 ckpc/h
BLUETIDES_SOFTENING = 1.5

# Initial mass of a BlueTides gas particle, 2.36e6 Msun/h; each spawns 4
# star particles
BLUETIDES_GAS_PARTICLE_MASS = 2.36e6


def find_bluetides_file(folder, kind, snapshot):
    """Find a BlueTides PIG or sunset file of a snapshot.

    The files are either directly in the folder or in its `PIG_files` /
    `sunset` subfolder, and the snapshot number may or may not be padded
    with zeros (`PIG_086` or `PIG_86`).

    Args:
        folder (str):
            Location of the BlueTides files.
        kind (str):
            "PIG" or "sunset".
        snapshot (int):
            Snapshot number.

    Returns:
        path (str):
            Path of the file, or `None` if there is none.
    """
    subfolder = "PIG_files" if kind == "PIG" else "sunset"
    for directory in (folder, os.path.join(folder, subfolder)):
        for name in (f"{kind}_{snapshot:03d}", f"{kind}_{snapshot}"):
            path = os.path.join(directory, name)
            if os.path.isdir(path):
                return path
    return None


class BlueTidesDataHolder(MPGadgetDataHolder):
    """A holder for one BlueTides snapshot and its black holes.

    On top of `MPGadgetDataHolder`, it holds the first `end_of_arr` black
    holes (sorted by accretion rate if `sort_bhar`) and the FOF group that
    each lives in.

    The class can be pickled as follows::

        file_name = f'bluetides_{z}.pkl'
        with open(file_name, 'wb') as file:
            pickle.dump(
                BlueTidesDataHolder_instance,
                file,
                protocol=pickle.HIGHEST_PROTOCOL
            )
            print(f'Object successfully saved to "{file_name}"')

    Everything is in proper distance.
    """

    def __init__(
        self,
        z,
        bluetides_data_folder=BLUETIDES_DATA_FOLDER,
        end_of_arr=108001,
        sort_bhar=True,
        eta=0.1,
    ):
        """Initialize the BlueTidesDataHolder object.

        Args:
            z (str):
                Desired redshift to extract BlueTides galaxies, one of
                "6.5", "7", "7.5", "8".
            bluetides_data_folder (str):
                Location of BlueTides pig/sunset files
            end_of_arr (int):
                Number of black holes to include in BlueTides dataholder,
                selection of this value should be done with care to avoid
                galaxies with BHs too close to the seed mass (10^5.8 solar
                masses). This is ~160000 for z=6.5-7, ~90090 for z=7.5.
                (default=108001)
            sort_bhar (bool):
                Whether or not to sort the BlueTides data by BHAR
            eta (float):
                Radiative efficiency used for the quasar luminosities
                (default=0.1)
        """
        z = str(z)
        if z not in BLUETIDES_SNAPSHOTS:
            raise InconsistentArguments(
                f"BlueTides redshift {z!r} is not supported, choose one of "
                f"{sorted(BLUETIDES_SNAPSHOTS)}."
            )
        self.snapshot = BLUETIDES_SNAPSHOTS[z]
        pig_path = find_bluetides_file(
            bluetides_data_folder, "PIG", self.snapshot
        )
        if pig_path is None:
            raise InconsistentArguments(
                f"No BlueTides PIG_{self.snapshot:03d} in "
                f"{bluetides_data_folder}."
            )
        # Not every snapshot has a sunset file (None: not loaded)
        sunset_path = find_bluetides_file(
            bluetides_data_folder, "sunset", self.snapshot
        )
        if sunset_path is None:
            print(f"No sunset file for snapshot {self.snapshot}.")
        super().__init__(
            pig_path,
            sunset_path=sunset_path,
            groups="fof",
            softening_length=BLUETIDES_SOFTENING,
        )
        print(f"Chosen redshift = {z}")
        print(f"Actual bluetides redshift = {self.redshift}")

        # Black holes, in particle order, then sorted
        n_bh = int(end_of_arr)
        bhar = (
            self.read("5/BlackholeAccretionRate", 0, n_bh).astype(np.float64)
            * self.accretion_unit_conversion
        )  # solar masses per year
        if sort_bhar:
            # Indexes of BH with largest accretion rate,
            # everything is sorted by this array
            self.sorting_indices = np.argsort(-bhar)
        else:
            # In this case, an indexing array that does nothing is passed
            # to each array, i.e., no sorting
            self.sorting_indices = np.arange(len(bhar))

        self.bhar = bhar[self.sorting_indices]
        self.bh_mass = (
            self.read("5/BlackholeMass", 0, n_bh)[self.sorting_indices]
            * self.mass_unit_conversion
        )  # solar masses
        self.bhid = self.read("5/ID", 0, n_bh)[self.sorting_indices]
        # Kept in code units (ckpc/h), they are the centres of the galaxies
        self.bh_position_code = self.read("5/Position", 0, n_bh)[
            self.sorting_indices
        ].astype(np.float64)
        # Bolometric luminosity, eta c^2 Mdot, in erg/s
        self.quasar_luminosity = (
            (eta * c**2 * self.bhar * Msun / yr).to("erg/s").value
        )

        # FOF group of each black hole
        self.bh_group = self.get_bh_groups(self.sorting_indices)

    def get_bh_groups(self, bh_indices):
        """Find the FOF group holding each black hole particle.

        Args:
            bh_indices (np.ndarray of int):
                Index of each black hole in the 5/ blocks.

        Returns:
            groups (np.ndarray of int):
                Index of the FOF group of each black hole.
        """
        last = int(np.max(bh_indices))
        n_read = min(self.n_groups, last + 2)
        while True:
            if self.has("FOFGroups/OffsetByType"):
                offsets = self.pig.open("FOFGroups/OffsetByType")[0:n_read]
            else:
                offsets = self.get_fof_offsets(n_read)[:n_read]
            bh_offsets = offsets[:, 5].astype(np.int64)
            # Enough groups once one starts after the last black hole
            if bh_offsets[-1] > last or n_read == self.n_groups:
                break
            n_read = min(self.n_groups, 2 * n_read)
        return np.searchsorted(bh_offsets, bh_indices, side="right") - 1


def load_BlueTides(
    redshift,
    dataholder=None,
    galaxy_bhid=[],
    end_arr=108001,
    sort_bhar=True,
    bluetides_data_folder=BLUETIDES_DATA_FOLDER,
    center=False,
    load_gas=True,
    load_black_holes=False,
    star_smoothing="softening",
    n_neighbours=8,
    dtype=np.float64,
):
    """Load BlueTides galaxies into a galaxy object.

    Args:
        redshift (str):
            desired redshift to extract BlueTides galaxies,
            note the exact redshift is pulled from the BlueTides file header
        dataholder (BlueTidesDataHolder object):
            contains all data for a particular simulation of BlueTides
            (default is `None` and dataholder class will be generated from
            a BlueTides simulation file for the given redshift)
        galaxy_bhid (array):
            contains all the galaxy BHIDs to include in your galaxy object
            Note: each BlueTides dataholder has arrays sorted in descending
            bhar (default is an empty list: every black hole in the
            dataholder)
        end_arr (int):
            number of black holes to include in BlueTides dataholder,
            selection of this value should be done with care to avoid
            galaxies with BHs too close to the seed mass (10^5.8 solar
            masses). This is ~160000 for z=6.5-7, ~90090 for z=7.5.
            (default=108001)
        sort_bhar (bool):
            whether or not to sort the BlueTides data by BHAR
        bluetides_data_folder (str):
            location of BlueTides pig/sunset files. Only required if
            dataholder is `None`
        center (bool):
             whether or not to center the galaxy on the BH
             (default is False)
        load_gas (bool):
            whether or not to load the gas particles of the FOF group
            (default is True)
        load_black_holes (bool):
            whether or not to load the black holes (default is False)
        star_smoothing (str):
            smoothing length of the stars (BlueTides snapshots store none):
            "softening" (default) gives every star the softening length,
            1.5 ckpc/h; "nearest_neighbours" gives each star the distance
            to its `n_neighbours`-th nearest star in the galaxy, the FWHM
            of the Gaussian smoothing of Marshall et al. (2022)
        n_neighbours (int):
            which nearest star sets the smoothing length when
            `star_smoothing` is "nearest_neighbours" (default is 8)
        dtype (type):
            The numpy dtype to cast all numerical particle arrays to.
            Defaults to np.float64 to match standard SPS grids. Set to
            np.float32 (with Grid(use_precision=np.float32)) to reduce
            memory.

    Returns:
        galaxies (list):
            `ParticleGalaxy` objects, one per black hole, containing the
            stars and gas (and black holes if asked for) of its FOF group
    """
    if dataholder is None:
        print(f"Loading in BlueTides data from z = {redshift}...")
        dataholder = BlueTidesDataHolder(
            redshift,
            bluetides_data_folder=bluetides_data_folder,
            end_of_arr=end_arr,
            sort_bhar=sort_bhar,
        )

    if len(galaxy_bhid) == 0:
        bh_indices = np.arange(len(dataholder.bhid))  # take every galaxy
    else:
        # Get galaxies with the BHIDs you desire
        # (since the indices are different for each redshift)
        _, bh_indices, _ = np.intersect1d(
            dataholder.bhid, galaxy_bhid, return_indices=True
        )

    return load_mp_gadget(
        dataholder,
        dataholder.bh_group[bh_indices],
        center=center,
        load_gas=load_gas,
        load_black_holes=load_black_holes,
        centres=dataholder.bh_position_code[bh_indices],
        star_initial_mass=BLUETIDES_GAS_PARTICLE_MASS / dataholder.h / 4,
        star_smoothing=star_smoothing,
        n_neighbours=n_neighbours,
        dtype=dtype,
    )
