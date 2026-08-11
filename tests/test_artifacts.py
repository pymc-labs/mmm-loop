"""Tests of the artifact format and the committed fleet."""

import tarfile

import numpy as np
import pytest

from mmm_loop import artifacts
from mmm_loop.explore import POLICY_ORDER


def test_canonicalize_mapping() -> None:
    runs = {label: {"spend": None} for label in POLICY_ORDER}
    canonical = artifacts.canonicalize(runs)
    assert "thompson aggressive" in canonical
    assert "ucb matched" in canonical
    assert "thompson" not in canonical
    assert "ucb" not in canonical
    assert len(canonical) == len(runs)
    assert canonical["greedy"] is runs["greedy"]


def test_load_seed_rejects_wrong_roster(tmp_path) -> None:
    bad = {"greedy": {}}
    artifacts.save_seed(tmp_path / "seed_0.pkl", bad)
    with pytest.raises(ValueError, match="roster"):
        artifacts.load_seed(tmp_path / "seed_0.pkl")


class TestEnsureFleet:
    def test_interrupted_extraction_is_not_trusted(self, tmp_path) -> None:
        # A partial cache (world directories but no sentinel) must re-extract.
        if not artifacts.FLEET_TARBALL.is_file():
            pytest.skip("fleet tarball not available")
        root = tmp_path / "cache"
        artifacts.ensure_fleet(root)
        probe = root / "gem" / "seed_0.pkl"
        (root / ".extract-complete").unlink()
        probe.unlink()
        artifacts.ensure_fleet(root)
        assert probe.is_file()
        assert (root / ".extract-complete").is_file()

    def test_rejects_path_traversal(self, tmp_path) -> None:
        evil = tmp_path / "evil.tar.gz"
        payload = tmp_path / "payload.bin"
        payload.write_bytes(b"boom")
        with tarfile.open(evil, "w:gz") as tar:
            tar.add(payload, arcname="../escaped.bin")
        with pytest.raises(ValueError, match="escapes"):
            artifacts.ensure_fleet(tmp_path / "extract-root", tarball=evil)
        assert not (tmp_path / "escaped.bin").exists()


class TestCommittedFleet:
    def test_twenty_seeds_per_world(self, fleet_root) -> None:
        for world in artifacts.FLEET_WORLDS:
            runs = artifacts.load_world(fleet_root, world)
            assert len(runs) == 20

    def test_record_shapes_and_roster(self, fleet_root) -> None:
        runs = artifacts.load_world(fleet_root, "gem")
        for seed_runs in runs:
            assert tuple(seed_runs) == POLICY_ORDER
            for record in seed_runs.values():
                assert record["spend"].shape == (52, 6)
                assert record["ci_lambda"].shape == (52, 6)
                assert record["cum_regret"].shape == (52,)

    def test_oracle_only_in_shock(self, fleet_root) -> None:
        for world in artifacts.FLEET_WORLDS:
            record = artifacts.load_world(fleet_root, world)[0]["greedy"]
            assert ("oracle" in record) == (world == "shock")

    def test_records_hold_only_builtin_and_numpy_types(self, fleet_root) -> None:
        # The artifact format must stay loadable without mmm_loop on the path.
        record = artifacts.load_world(fleet_root, "stationary")[0]["directed 0.10"]
        for value in record.values():
            assert isinstance(value, np.ndarray | int | float | bool | tuple | list)

    def test_extraction_stripped_results_prefix(self, fleet_root) -> None:
        assert (fleet_root / "gem" / "seed_0.pkl").is_file()
        assert not (fleet_root / "results").exists()
