"""Per-seed run artifacts and the committed fleet of raw sweep results.

An artifact is one pickle per world per seed, ``<root>/<world>/seed_<s>.pkl``,
holding ``{policy_label: run_record}`` with the bare engine labels of
:data:`mmm_loop.explore.POLICY_ORDER` and plain numpy/builtin values (no
custom classes, so the files remain loadable without this package on the
path). This is byte-compatible with the committed fleet tarball
``data/fleet/mmm_fleet_raw_20260728.tar.gz`` (20 seeds x 8 policies x 3
worlds at the reduced sweep sampler settings), which is the study's source of
record: the white paper's numbers are deterministic reductions of it.

Security note: pickles execute code on load. Only load artifacts this
repository ships or that you produced yourself.
"""

import pickle
import tarfile
from collections.abc import Mapping
from pathlib import Path

from mmm_loop.explore import POLICY_ORDER
from mmm_loop.names import Dir, File, PolicyLabel, RegimeName

CANONICAL_LABELS = {
    PolicyLabel.THOMPSON: PolicyLabel.THOMPSON_AGGRESSIVE,
    PolicyLabel.UCB: PolicyLabel.UCB_MATCHED,
}
"""Engine label to display label; all other labels are already canonical."""

REPO_ROOT = Path(__file__).resolve().parent.parent
"""The repository root, anchored to the package location (works from any cwd)."""

FLEET_TARBALL = REPO_ROOT / Dir.DATA / Dir.FLEET / "mmm_fleet_raw_20260728.tar.gz"
"""The committed raw fleet."""

FLEET_WORLDS = (RegimeName.STATIONARY, RegimeName.GEM, RegimeName.SHOCK)
"""Worlds contained in the fleet tarball."""


def canonicalize(runs: dict[str, dict]) -> dict[str, dict]:
    """Map bare engine policy labels to the display labels of the paper.

    Parameters
    ----------
    runs : dict
        ``{engine_label: run_record}``.

    Returns
    -------
    dict
        The same records keyed by display label (``thompson`` becomes
        ``thompson aggressive``, ``ucb`` becomes ``ucb matched``).
    """
    return {CANONICAL_LABELS.get(label, label): rec for label, rec in runs.items()}


def save_seed(path: Path, runs: Mapping[str, Mapping[str, object]]) -> None:
    """Atomically write one seed's ``{policy_label: run_record}`` pickle.

    Parameters
    ----------
    path : pathlib.Path
        Destination file; a ``.tmp`` sibling is written first and renamed.
    runs : dict
        The per-policy run records.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(runs, f)
    tmp.replace(path)


def load_seed(path: Path) -> dict[str, dict]:
    """Load one seed's ``{policy_label: run_record}`` pickle.

    Parameters
    ----------
    path : pathlib.Path
        The pickle to load (trusted artifacts only; see the module note).

    Returns
    -------
    dict
        The per-policy run records with bare engine labels.
    """
    with open(path, "rb") as f:
        runs = pickle.load(f)
    if set(runs) != set(POLICY_ORDER):
        raise ValueError(f"unexpected policy roster in {path}: {sorted(runs)}")
    return runs


def load_world(root: Path, world: str) -> list[dict[str, dict]]:
    """Load every seed of one world, sorted by seed index.

    Parameters
    ----------
    root : pathlib.Path
        Directory containing ``<world>/seed_<s>.pkl`` files (for the committed
        fleet, the return value of :func:`ensure_fleet`).
    world : str
        World name (``stationary``, ``gem``, or ``shock``).

    Returns
    -------
    list of dict
        One ``{policy_label: run_record}`` per seed, in seed order.
    """
    paths = sorted(
        (root / world).glob(File.SEED_GLOB),
        key=lambda p: int(p.stem.removeprefix(File.SEED_PREFIX)),
    )
    if not paths:
        raise FileNotFoundError(f"no seed pickles under {root / world}")
    return [load_seed(p) for p in paths]


def ensure_fleet(root: Path | None = None, tarball: Path | None = None) -> Path:
    """Extract the committed fleet tarball once and return its root.

    The tarball's members are prefixed ``results/<world>/seed_<s>.pkl``; the
    prefix is stripped on extraction so the returned root directly contains
    the ``<world>`` directories.

    Parameters
    ----------
    root : pathlib.Path, optional
        Extraction target; defaults to ``results/fleet-cache/`` (gitignored).
    tarball : pathlib.Path, optional
        The archive; defaults to :data:`FLEET_TARBALL`.

    Returns
    -------
    pathlib.Path
        Directory containing ``stationary/``, ``gem/``, and ``shock/``.
    """
    tarball = FLEET_TARBALL if tarball is None else tarball
    root = REPO_ROOT / Dir.RESULTS / "fleet-cache" if root is None else root
    # The sentinel is written last, so an interrupted extraction (world
    # directories present but incomplete) is re-extracted instead of trusted.
    sentinel = root / ".extract-complete"
    if sentinel.is_file() and sentinel.read_text().strip() == tarball.name:
        return root
    if not tarball.is_file():
        raise FileNotFoundError(f"fleet tarball not found: {tarball}")
    root.mkdir(parents=True, exist_ok=True)
    resolved_root = root.resolve()
    with tarfile.open(tarball, "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            relative = Path(member.name)
            if relative.parts and relative.parts[0] == Dir.RESULTS:
                relative = Path(*relative.parts[1:])
            target = root / relative
            if not target.resolve().is_relative_to(resolved_root):
                raise ValueError(
                    f"tar member escapes the extraction root: {member.name}"
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            if source is None:
                raise ValueError(f"unreadable tar member: {member.name}")
            target.write_bytes(source.read())
    sentinel.write_text(tarball.name + "\n")
    return root
