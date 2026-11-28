"""A submodule for loading MP-Gadget data into Synthesizer.

MP-Gadget writes its particles-in-groups (PIG) snapshots as bigfiles. This
module holds everything that is common to the MP-Gadget simulations run at
CMU in Tiziana Di Matteo's group (BlueTides, ASTRID, ACORN and AMBRA). The
simulation modules (``load_astrid``, ``load_acorn``, ``load_ambra``,
``load_bluetides``) only add where the files live and the choices that
differ between simulations.

A galaxy is either a SUBFIND subhalo or a FOF group:

- FOF group (``groups="fof"``, the ``FOFGroups`` blocks): a whole halo,
  central galaxy and satellites together. Used for **BlueTides**.
- SUBFIND subhalo (``groups="subhalo"``, the ``SubGroups`` blocks of a
  ``PIG_<snapshot>_subfind`` file): a single bound galaxy inside a FOF
  group, the central or a satellite. Used for **ASTRID, ACORN and AMBRA**.

Example usage:

    from synthesizer.load_data.load_mp_gadget import (
        MPGadgetDataHolder,
        load_mp_gadget,
    )

    # One snapshot is one redshift: PIG_609 is at z = 0.7 (from the header,
    # dataholder.redshift)
    dataholder = MPGadgetDataHolder("/path/to/PIG_609_subfind")

    # Galaxies 0, 1 and 2 of that snapshot: the indices are rows of the
    # SubGroups blocks (the FOFGroups blocks with groups="fof"), not
    # redshifts. This returns a list of three galaxies, all at z = 0.7.
    galaxies = load_mp_gadget(dataholder, [0, 1, 2])
"""

import numpy as np
from astropy.cosmology import LambdaCDM
from scipy.spatial import cKDTree
from unyt import Msun, Myr, km, kpc, s, unyt_array, unyt_quantity, yr

from synthesizer.exceptions import InconsistentArguments, UnmetDependency

from ..particle.blackholes import BlackHoles
from ..particle.galaxy import Galaxy

try:
    from bigfile import BigFile
except ImportError:
    raise UnmetDependency(
        "The `bigfile` module is required to load MP-Gadget data (ASTRID, "
        "ACORN, AMBRA, BlueTides). Install synthesizer with the `mpgadget` "
        "extra dependencies: `pip install .[mpgadget]`."
    )


class MPGadgetDataHolder:
    """A holder for one MP-Gadget PIG snapshot.

    A snapshot can be far too large to hold in memory (ASTRID has 4e10 star
    particles at z=0.7), so the holder keeps the bigfile open and reads only
    the particles that are asked for.

    The cosmology, the redshift and the unit conversions come from the
    snapshot header. MP-Gadget code units and what they are converted to:

        Position, SmoothingLength   ckpc/h          -> kpc (proper)
        Mass, BlackholeMass         1e10 Msun/h     -> Msun
        Velocity                    km/s, peculiar or a^2 dx/dt (BlueTides) -> peculiar
        BlackholeAccretionRate      1e10 Msun/h per (kpc/h)/(km/s) -> Msun/yr
        StarFormationRate           Msun/yr         -> unchanged
        StarFormationTime           scale factor    -> age at the snapshot
        Metallicity                 mass fraction   -> unchanged
    """

    def __init__(
        self,
        pig_path,
        sunset_path=None,
        groups="subhalo",
        softening_length=None,
    ):
        """Initialize the MPGadgetDataHolder object.

        Args:
            pig_path (str):
                Path of the PIG bigfile, e.g. `.../PIG_609_subfind`.
            sunset_path (str):
                Path of the sunset bigfile holding the line of sight metal
                surface density of each star, `4/MetSurfaceDensity`.
                Optional (default is `None`: not loaded).
            groups (str):
                What a galaxy is: "subhalo" for SUBFIND subhaloes or "fof"
                for FOF groups. Default is "subhalo".
            softening_length (float):
                Gravitational softening in code units (ckpc/h). Default is
                `None`: MP-Gadget's default of 1/30 of the mean dark matter
                particle separation, worked out from the header.
        """
        if groups not in ("subhalo", "fof"):
            raise InconsistentArguments(
                f"`groups` must be 'subhalo' or 'fof', not {groups!r}."
            )
        self.groups = groups
        self.pig = BigFile(pig_path)
        self.sunset = None if sunset_path is None else BigFile(sunset_path)
        self.blocks = set(self.pig.blocks)

        # Header: cosmology, box and the EXACT redshift
        header = self.pig.open("Header").attrs
        self.h = float(header["HubbleParam"][0])
        self.omm = float(header["Omega0"][0])
        self.oml = float(header["OmegaLambda"][0])
        self.scale_factor = float(header["Time"][0])
        self.redshift = 1.0 / self.scale_factor - 1.0
        self.box_size = float(header["BoxSize"][0])  # ckpc/h
        self.cosmo = LambdaCDM(H0=100.0 * self.h, Om0=self.omm, Ode0=self.oml)
        self.age_of_universe = self.cosmo.age(self.redshift).to("Myr").value

        # Unit conversions
        self.length_unit_conversion = self.scale_factor / self.h  # to kpc
        self.mass_unit_conversion = 1e10 / self.h  # to Msun
        # Code time unit is (kpc/h)/(km/s); h cancels in mass / time
        self.accretion_unit_conversion = 1e10 / float(
            unyt_quantity(1.0, "kpc*s/km").to("yr").value
        )  # to Msun/yr
        # Velocities are peculiar km/s when UsePeculiarVelocity is set.
        # Otherwise (BlueTides) they are the internal a^2 dx/dt, and the
        # peculiar velocity a dx/dt is the stored value divided by a
        peculiar = "UsePeculiarVelocity" in header and bool(
            header["UsePeculiarVelocity"][0]
        )
        self.velocity_unit_conversion = (
            1.0 if peculiar else 1.0 / self.scale_factor
        )  # to peculiar km/s

        # Gravitational softening
        if softening_length is None:
            # 1/30 of the mean dark matter particle separation, from the
            # dark matter particle mass and the mean dark matter density
            rho_crit = self.cosmo.critical_density0.to("Msun/kpc**3").value
            rho_dm = (
                (self.omm - float(header["OmegaBaryon"][0]))
                * rho_crit
                / (1e10 * self.h**2)
            )  # code units
            dm_mass = float(header["MassTable"][1])  # code units
            softening_length = (dm_mass / rho_dm) ** (1.0 / 3.0) / 30.0
        self.softening_length = (
            float(softening_length) * self.length_unit_conversion
        )  # kpc

        # Group catalogue
        self._length_block = (
            "SubGroups/SubhaloLenType"
            if groups == "subhalo"
            else "FOFGroups/LengthByType"
        )
        self.n_groups = self.pig.open(self._length_block).size
        self._fof_offsets = None  # filled on demand, see get_fof_offsets

    def has(self, block):
        """Whether the PIG file has a block, e.g. "4/TotalMassReturned"."""
        return block in self.blocks

    def read(self, block, start, end, sunset=False):
        """Read rows [start, end) of a block.

        Args:
            block (str):
                Name of the block, e.g. "4/Mass".
            start (int):
                First row to read.
            end (int):
                One past the last row to read.
            sunset (bool):
                Whether to read from the sunset file instead of the PIG file.

        Returns:
            data (np.ndarray):
                The block for these rows, in code units.
        """
        file = self.sunset if sunset else self.pig
        return np.asarray(file.open(block)[int(start) : int(end)])

    def get_group_ranges(self, start, end):
        """Get the first particles and particle counts of groups [start, end).

        The particles of a group are contiguous in the PIG file.

        Args:
            start (int):
                First group.
            end (int):
                One past the last group.

        Returns:
            offsets (np.ndarray of int):
                Shape (end - start, 6), first particle of each group for
                each particle type.
            lengths (np.ndarray of int):
                Shape (end - start, 6), number of particles of each group
                for each particle type.
        """
        start, end = int(start), int(end)
        if not 0 <= start <= end <= self.n_groups:
            raise InconsistentArguments(
                f"Groups [{start}, {end}) are not in this snapshot (it has "
                f"{self.n_groups} {self.groups} groups)."
            )
        lengths = self.read(self._length_block, start, end).astype(np.int64)
        if self.groups == "subhalo":
            offsets = self.read("SubGroups/SubhaloOffsetType", start, end)
        elif self.has("FOFGroups/OffsetByType"):
            offsets = self.read("FOFGroups/OffsetByType", start, end)
        else:
            offsets = self.get_fof_offsets(end)[start:end]
        return offsets.astype(np.int64), lengths

    def get_fof_offsets(self, n_groups):
        """Get the first particle of each of the first n FOF groups.

        For snapshots without a FOFGroups/OffsetByType block: the offsets
        are built from the cumulative FOFGroups/LengthByType and kept.

        Args:
            n_groups (int):
                Number of groups (from the first) whose offsets are needed.

        Returns:
            offsets (np.ndarray of int):
                Shape (>= n_groups, 6), first particle of each group for
                each particle type.
        """
        if self._fof_offsets is None or len(self._fof_offsets) < n_groups:
            lengths = self.read("FOFGroups/LengthByType", 0, n_groups)
            lengths = lengths.astype(np.int64)
            self._fof_offsets = np.cumsum(lengths, axis=0) - lengths
        return self._fof_offsets

    def get_group_position(self, group_id):
        """Get the position of a group in code units (ckpc/h).

        Args:
            group_id (int):
                Index of the group in the SubGroups / FOFGroups blocks.

        Returns:
            position (np.ndarray of float):
                SubhaloPos (the most bound particle) for subhaloes,
                MassCenterPosition for FOF groups.
        """
        block = (
            "SubGroups/SubhaloPos"
            if self.groups == "subhalo"
            else "FOFGroups/MassCenterPosition"
        )
        return self.read(block, group_id, group_id + 1)[0].astype(np.float64)

    def get_proper_positions(self, positions, reference, center):
        """Convert positions from code units to proper kpc.

        The simulation box is periodic, so positions are first unwrapped
        around the reference position.

        Args:
            positions (np.ndarray of float):
                Particle positions in code units (ckpc/h).
            reference (np.ndarray of float):
                Position of the galaxy in code units (ckpc/h).
            center (bool):
                Whether to return positions relative to the reference.

        Returns:
            positions (np.ndarray of float):
                Proper positions in kpc.
        """
        box = self.box_size
        relpos = (
            positions.astype(np.float64) - reference + box / 2
        ) % box - box / 2
        if not center:
            relpos += reference
        return relpos * self.length_unit_conversion

    def get_ages(self, star_formation_time):
        """Translate star formation times to ages at the snapshot.

        Args:
            star_formation_time (np.ndarray of float):
                Scale factor at which each star formed.

        Returns:
            ages (np.ndarray of float):
                Ages in Myr. Stars formed at the scale factor of the
                snapshot (age <= 0) are given an age of 1 kyr.
        """
        z_form = 1.0 / star_formation_time.astype(np.float64) - 1.0
        ages = self.age_of_universe - self.cosmo.age(z_form).to("Myr").value
        return np.where(ages <= 0.0, 1e-3, ages)


def load_mp_gadget(
    dataholder,
    group_ids,
    center=False,
    load_gas=True,
    load_black_holes=True,
    centres=None,
    star_initial_mass=None,
    star_smoothing="block",
    n_neighbours=8,
    dtype=np.float64,
):
    """Load MP-Gadget groups (subhaloes or FOF groups) into galaxy objects.

    Args:
        dataholder (MPGadgetDataHolder):
            Gives access to the snapshot.
        group_ids (array):
            The group indices (rows of the SubGroups / FOFGroups blocks) to
            load, one galaxy each.
        center (bool):
            Whether to center each galaxy on its reference position
            (default is False).
        load_gas (bool):
            Whether to load the gas particles (default is True).
        load_black_holes (bool):
            Whether to load the black holes (default is True).
        centres (np.ndarray of float):
            Reference position of each galaxy in code units (ckpc/h), shape
            (len(group_ids), 3). Default is `None`: the group position
            (SubhaloPos or MassCenterPosition).
        star_initial_mass (float):
            Initial mass of every star particle in Msun. Default is `None`:
            Mass + TotalMassReturned, the mass at birth (Mass alone if the
            snapshot has no TotalMassReturned block).
        star_smoothing (str):
            Where the smoothing length of each star comes from:
            "block" (default) reads the SmoothingLength block of the
            snapshot; "softening" gives every star the softening length;
            "nearest_neighbours" gives each star the 3D distance to its
            `n_neighbours`-th nearest star in the same galaxy, which
            Marshall et al. (2022) use as the FWHM of a Gaussian to smooth
            the light of BlueTides stars. The softening length is used if
            the snapshot has no star SmoothingLength block, or if the
            galaxy has too few stars for "nearest_neighbours".
        n_neighbours (int):
            Which nearest star sets the smoothing length when
            `star_smoothing` is "nearest_neighbours" (default is 8).
        dtype (type):
            The numpy dtype to cast all numerical particle arrays to.
            Defaults to np.float64 to match standard SPS grids. Set to
            np.float32 (with Grid(use_precision=np.float32)) to reduce
            memory.

    Returns:
        galaxies (list):
            `ParticleGalaxy` objects containing the stars, gas and black
            hole components of each group.
    """
    if len(group_ids) == 0:
        raise InconsistentArguments("`group_ids` is required.")
    if centres is not None and len(centres) != len(group_ids):
        raise InconsistentArguments("`centres` needs one position per group.")
    if star_smoothing not in ("block", "softening", "nearest_neighbours"):
        raise InconsistentArguments(
            "`star_smoothing` must be 'block', 'softening' or "
            f"'nearest_neighbours', not {star_smoothing!r}."
        )

    redshift = dataholder.redshift
    mass_conv = dataholder.mass_unit_conversion  # code mass -> Msun
    length_conv = dataholder.length_unit_conversion  # ckpc/h -> kpc
    velocity_conv = dataholder.velocity_unit_conversion  # -> peculiar km/s
    softening = dataholder.softening_length  # kpc

    def read(block, begin, end):
        """Read particles [begin, end) of a block as float64."""
        return dataholder.read(block, begin, end).astype(np.float64)

    def cast(properties):
        """Cast the float arrays of a component to `dtype`."""
        return {
            key: value.astype(dtype)
            if getattr(value, "dtype", np.dtype(int)).kind == "f"
            else value
            for key, value in properties.items()
        }

    galaxies = [None] * len(group_ids)
    for i, group_id in enumerate(group_ids):
        # Where the particles of this group are, for each particle type
        offsets, lengths = dataholder.get_group_ranges(group_id, group_id + 1)
        begin, end = offsets[0], offsets[0] + lengths[0]

        # The position of the galaxy, ckpc/h
        if centres is None:
            pos = dataholder.get_group_position(group_id)
        else:
            pos = np.asarray(centres[i], dtype=np.float64)
        centre = (np.zeros(3) if center else pos * length_conv) * kpc

        galaxies[i] = Galaxy(
            name=int(group_id), redshift=redshift, centre=centre
        )

        # Stars (particle type 4)
        b, e = begin[4], end[4]
        if e > b:
            masses = read("4/Mass", b, e) * mass_conv  # Msun
            if star_initial_mass is not None:
                imasses = np.full(masses.shape, float(star_initial_mass))
            elif dataholder.has("4/TotalMassReturned"):
                # MP-Gadget moves the mass returned by stellar evolution
                # from Mass into TotalMassReturned, the sum is the birth mass
                imasses = (
                    masses + read("4/TotalMassReturned", b, e) * mass_conv
                )
            else:
                imasses = masses
            ages = dataholder.get_ages(read("4/StarFormationTime", b, e))
            softening_lengths = np.full(masses.shape, softening) * kpc
            coords = dataholder.get_proper_positions(
                read("4/Position", b, e), pos, center
            )  # kpc
            if star_smoothing == "nearest_neighbours" and e - b > n_neighbours:
                # Distance to the n-th nearest star of the same galaxy (the
                # nearest point of the tree is the star itself, hence + 1)
                distances, _ = cKDTree(coords).query(
                    coords, k=[n_neighbours + 1], workers=-1
                )
                smoothing_lengths = distances[:, 0] * kpc
            elif star_smoothing == "block" and dataholder.has(
                "4/SmoothingLength"
            ):
                smoothing_lengths = (
                    read("4/SmoothingLength", b, e) * length_conv * kpc
                )
            else:
                smoothing_lengths = softening_lengths

            # Line of sight metal surface density, code units
            extra = {}
            if dataholder.sunset is not None:
                extra["met_surface_densities"] = dataholder.read(
                    "4/MetSurfaceDensity", b, e, sunset=True
                ).astype(np.float64)

            galaxies[i].load_stars(
                **cast(
                    dict(
                        initial_masses=imasses * Msun,
                        ages=ages * Myr,
                        metallicities=read("4/Metallicity", b, e),
                        redshift=redshift,
                        coordinates=coords * kpc,
                        velocities=read("4/Velocity", b, e)
                        * velocity_conv
                        * km
                        / s,
                        current_masses=masses * Msun,
                        smoothing_lengths=smoothing_lengths,
                        softening_lengths=softening_lengths,
                        centre=centre,
                        **extra,
                    )
                )
            )

        # Gas (particle type 0)
        b, e = begin[0], end[0]
        if load_gas and e > b:
            extra = {}
            if dataholder.has("0/StarFormationRate"):
                # Already in Msun/yr. The unit is given by name because
                # `sfr * Msun / yr` comes out in kg/yr
                sfr = read("0/StarFormationRate", b, e)
                extra["star_forming"] = sfr > 0
                extra["star_formation_rates"] = unyt_array(sfr, "Msun/yr")
            if dataholder.has("0/SmoothingLength"):
                extra["smoothing_lengths"] = (
                    read("0/SmoothingLength", b, e) * length_conv * kpc
                )

            galaxies[i].load_gas(
                **cast(
                    dict(
                        masses=read("0/Mass", b, e) * mass_conv * Msun,
                        metallicities=read("0/Metallicity", b, e),
                        redshift=redshift,
                        coordinates=dataholder.get_proper_positions(
                            read("0/Position", b, e), pos, center
                        )
                        * kpc,
                        velocities=read("0/Velocity", b, e)
                        * velocity_conv
                        * km
                        / s,
                        softening_lengths=np.full(e - b, softening) * kpc,
                        centre=centre,
                        **extra,
                    )
                )
            )

        # Black holes (particle type 5)
        b, e = begin[5], end[5]
        if load_black_holes and e > b:
            galaxies[i].black_holes = BlackHoles(
                **cast(
                    dict(
                        masses=read("5/BlackholeMass", b, e)
                        * mass_conv
                        * Msun,
                        accretion_rates=read("5/BlackholeAccretionRate", b, e)
                        * dataholder.accretion_unit_conversion
                        * Msun
                        / yr,
                        redshift=redshift,
                        coordinates=dataholder.get_proper_positions(
                            read("5/Position", b, e), pos, center
                        )
                        * kpc,
                        velocities=read("5/Velocity", b, e)
                        * velocity_conv
                        * km
                        / s,
                        centre=centre,
                    )
                )
            )

    return galaxies
