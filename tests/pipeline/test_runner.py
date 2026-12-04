"""Tests for the pipeline runner module."""

import json
import random

import numpy as np
import pandas as pd
import pytest
import tomli_w

# import files containing metrics to register them in _REGISTRY
from topos.metrics.registry import _REGISTRY
from topos.pipeline import runner
from topos.pipeline.context import Config
from tests.test_utils import (
    _make_aaindex_data,
    _make_config_file,
    _make_residue_table,
    _write_mmcif_file,
)

# Seed RNGs for deterministic tests
np.random.seed(42)
random.seed(42)


def test_sort_residue_table():
    """Test that _sort_residue_table works correctly."""
    # Test 1: Sorting with mutation_chain specified
    df_with_mutation = pd.DataFrame({
        'chain': ['C', 'B', 'A', 'B', 'A', 'C'],
        'align_pos': [2, 0, 1, 3, 4, 5],
        'resi_mut': [1, 2, 3, 4, 5, 6],
        'resn_mut': ['ALA', 'GLY', 'SER', 'THR', 'VAL', 'LEU']
    })

    sorted_df = runner._sort_residue_table(df_with_mutation, mutation_chain='B')

    # Check that chain B comes first
    chains = sorted_df['chain'].tolist()
    assert chains[0] == 'B' and chains[1] == 'B', "Mutation chain B should come first"

    # Check that within each chain, residues are sorted by align_pos
    chain_b_align_pos = sorted_df[sorted_df['chain'] == 'B']['align_pos'].tolist()
    assert chain_b_align_pos == sorted(chain_b_align_pos), "Within chain B, should be sorted by align_pos"

    # Check that other chains are alphabetically ordered
    assert chains == ['B', 'B', 'A', 'A', 'C', 'C'], "Should be B first, then A, then C"

    # Test 2: Sorting without mutation_chain (alphabetical)
    sorted_df_alpha = runner._sort_residue_table(df_with_mutation, mutation_chain=None)
    chains_alpha = sorted_df_alpha['chain'].tolist()
    assert chains_alpha == ['A', 'A', 'B', 'B', 'C', 'C'], "Should be alphabetically sorted when no mutation_chain"

    # Check sorting within each chain
    for chain in ['A', 'B', 'C']:
        chain_align_pos = sorted_df_alpha[sorted_df_alpha['chain'] == chain]['align_pos'].tolist()
        assert chain_align_pos == sorted(chain_align_pos), f"Within chain {chain}, should be sorted by align_pos"


def test_runner_initialization_from_config(tmp_path):

    config_path = tmp_path / 'config.toml'
    _make_config_file(config_path, mutation_data_chain='A', mutation_data_path="")

    base_runner = runner.Runner(
        config_path=config_path
    )

    assert base_runner.context.array is not None
    assert base_runner.context is not None
    assert base_runner.context.config is not None
    assert base_runner.context.config.pdb_id == '8smv'
    assert base_runner.context.config.mutation_data_path is None
    assert base_runner.context.config.name == 'test_protein'
    assert base_runner.context.config.output_dir == config_path.parent.resolve()

    with pytest.raises(ValueError, match="Either pdb_id, pdb_path, or config_path must be provided."):
        _ = runner.Runner()


def test_runner_initialization_altloc_policy(tmp_path):
    """Test that altloc policy is set correctly."""
    config_path = tmp_path / 'config.toml'
    _make_config_file(config_path, altloc_policy='all', pdb_id='5C1M')

    altloc_runner = runner.Runner(config_path=config_path)
    assert altloc_runner.context.config.altloc_policy == 'all'
    assert set(np.unique(altloc_runner.context.array.altloc_id)) == {'.', 'A', 'B'}

    # Altlocs in body of residue don't show up in residue table, only those at the start of the residue (res starts). Need to decide how to handle this
    assert set(np.unique(altloc_runner.context.residue_table.altloc)) == {'.', 'A'}


def test_runner_initialization_overrides_membrane(tmp_path):

    config_path = tmp_path / 'config.toml'
    _make_config_file(config_path, mutation_data_chain='A')

    membrane_runner = runner.Runner(
        pdb_id='9DMS',
        pdb_path=None,
        membrane_protein=True,
        mutation_data_path=None,
        config_path=config_path
    )
    assert membrane_runner.context.config.pdb_id == '9DMS'
    assert membrane_runner.context.config.membrane_protein is True
    assert 'pdbtm_region' in membrane_runner.context.residue_table.columns.tolist()
    assert 'pdbtm_region_detailed' in membrane_runner.context.residue_table.columns.tolist()


def test_runner_membrane_protein_not_in_pdbtm_estimate_disabled(tmp_path, monkeypatch):
    """Missing PDBTM entry with estimate disabled falls back to soluble SS."""
    residues = ['ALA', 'VAL', 'GLY', 'SER', 'THR']
    mmcif_path = tmp_path / "test_structure.cif"
    _write_mmcif_file(file_path=mmcif_path, pdb_id="TEST", chains={"A": residues})

    monkeypatch.setattr(
        runner.pdbtm,
        "fetch_pdbtm_annotation",
        lambda _pdb_id: (_ for _ in ()).throw(runner.pdbtm.PdbtmEntryNotFound("missing")),
    )

    cfg_path = tmp_path / "config.toml"
    with cfg_path.open("wb") as f:
        tomli_w.dump(
            {
                "pdb_id": "FAKE",
                "pdb_path": str(mmcif_path),
                "name": "test_membrane_protein",
                "membrane_protein": True,
                "estimate_membrane_protein_parameters": False,
                "output_dir": str(tmp_path),
            },
            f,
        )

    with pytest.warns(UserWarning, match="estimate_membrane_protein_parameters=False"):
        r = runner.Runner(config_path=cfg_path)

    assert r.context.config.membrane_protein is False
    assert "ss_domains" in r.context.residue_table.columns


def test_runner_membrane_protein_pdbtm_error_still_raises(tmp_path, monkeypatch):
    """Unexpected PDBTM failures hard-fail (not estimate path)."""
    residues = ['ALA', 'VAL', 'GLY', 'SER', 'THR']
    mmcif_path = tmp_path / "test_structure.cif"
    _write_mmcif_file(file_path=mmcif_path, pdb_id="TEST", chains={"A": residues})

    monkeypatch.setattr(
        runner.pdbtm,
        "fetch_pdbtm_annotation",
        lambda _pdb_id: (_ for _ in ()).throw(RuntimeError("500 Server Error")),
    )

    with pytest.raises(RuntimeError, match="Failed to fetch PDBTM annotation"):
        runner.Runner(
            pdb_id="FAKE",
            name="test_membrane_protein",
            pdb_path=mmcif_path,
            membrane_protein=True,
            output_dir=tmp_path,
        )


def test_runner_membrane_estimate_on_missing_pdbtm(tmp_path, monkeypatch):
    """Missing PDBTM entry with estimate enabled applies mocked regions/transform."""
    residues = ["ALA"] * 24
    mmcif_path = tmp_path / "test_structure.cif"
    _write_mmcif_file(file_path=mmcif_path, pdb_id="TEST", chains={"A": residues})

    monkeypatch.setattr(
        runner.pdbtm,
        "fetch_pdbtm_annotation",
        lambda _pdb_id: (_ for _ in ()).throw(runner.pdbtm.PdbtmEntryNotFound("missing")),
    )

    regions = pd.DataFrame(
        {
            "chain": ["A", "A", "A"],
            "type": ["transmembrane_helix"] * 3,
            "seq_beg": [1, 9, 17],
            "seq_end": [8, 16, 24],
            "pdb_beg": [1, 9, 17],
            "pdb_end": [8, 16, 24],
        }
    )
    tmatrix = np.eye(4)

    monkeypatch.setattr(
        runner,
        "estimate_membrane_parameters",
        lambda _ctx: (regions, tmatrix),
    )

    with pytest.warns(UserWarning, match="estimating membrane parameters"):
        r = runner.Runner(
            pdb_id="FAKE",
            name="test_membrane_estimate",
            pdb_path=mmcif_path,
            membrane_protein=True,
            output_dir=tmp_path,
        )

    assert r.context.config.membrane_protein is True
    assert r.context.extras.get("membrane_source") == "tmbed_estimate"
    assert "pdbtm_region" in r.context.residue_table.columns
    assert (r.context.residue_table["pdbtm_region"] == "transmembrane_helix").sum() == 24


def test_runner_af_membrane_estimate_without_pdbtm(tmp_path, monkeypatch):
    """No pdb_id uses estimate path (AlphaFold-style) without calling PDBTM."""
    residues = ["ALA"] * 24
    mmcif_path = tmp_path / "af_structure.cif"
    _write_mmcif_file(file_path=mmcif_path, pdb_id="AFDB", chains={"A": residues})

    called = {"pdbtm": False}

    def boom(_pdb_id):
        called["pdbtm"] = True
        raise AssertionError("PDBTM should not be called without pdb_id")

    monkeypatch.setattr(runner.pdbtm, "fetch_pdbtm_annotation", boom)

    regions = pd.DataFrame(
        {
            "chain": ["A", "A", "A"],
            "type": ["transmembrane_helix"] * 3,
            "seq_beg": [1, 9, 17],
            "seq_end": [8, 16, 24],
            "pdb_beg": [1, 9, 17],
            "pdb_end": [8, 16, 24],
        }
    )
    monkeypatch.setattr(
        runner,
        "estimate_membrane_parameters",
        lambda _ctx: (regions, np.eye(4)),
    )

    cfg_path = tmp_path / "config.toml"
    with cfg_path.open("wb") as f:
        tomli_w.dump(
            {
                "pdb_path": str(mmcif_path),
                "uniprot_id": "P00000",
                "name": "af_membrane",
                "membrane_protein": True,
                "estimate_membrane_protein_parameters": True,
                "output_dir": str(tmp_path),
            },
            f,
        )

    with pytest.warns(UserWarning, match="estimating membrane parameters"):
        r = runner.Runner(config_path=cfg_path)

    assert called["pdbtm"] is False
    assert r.context.config.membrane_protein is True
    assert r.context.extras.get("membrane_source") == "tmbed_estimate"
    assert "pdbtm_region" in r.context.residue_table.columns


def test_runner_excludes_membrane_metrics_when_not_membrane(tmp_path, monkeypatch):
    """run() drops membrane-tagged metrics when membrane_protein ended False."""
    residues = ["ALA", "VAL", "GLY", "SER", "THR"]
    mmcif_path = tmp_path / "test_structure.cif"
    _write_mmcif_file(file_path=mmcif_path, pdb_id="TEST", chains={"A": residues})

    monkeypatch.setattr(
        runner.pdbtm,
        "fetch_pdbtm_annotation",
        lambda _pdb_id: (_ for _ in ()).throw(runner.pdbtm.PdbtmEntryNotFound("missing")),
    )

    cfg_path = tmp_path / "config.toml"
    with cfg_path.open("wb") as f:
        tomli_w.dump(
            {
                "pdb_id": "FAKE",
                "pdb_path": str(mmcif_path),
                "name": "sol",
                "membrane_protein": True,
                "estimate_membrane_protein_parameters": False,
                "output_dir": str(tmp_path),
            },
            f,
        )

    with pytest.warns(UserWarning, match="estimate_membrane_protein_parameters=False"):
        r = runner.Runner(config_path=cfg_path)

    assert r.context.config.membrane_protein is False
    assert "membrane_distance" in set(runner.metrics_with_tag("membrane"))

    captured = {}

    def fake_run_metrics(metrics, mutations=False):
        captured["metrics"] = list(metrics)
        raise RuntimeError("stop-after-metric-filter")

    monkeypatch.setattr(r, "run_metrics", fake_run_metrics)
    with pytest.raises(RuntimeError, match="stop-after-metric-filter"):
        r.run(metrics=["membrane_distance", "calculate_packing_metrics"])

    assert "membrane_distance" not in captured["metrics"]
    assert "calculate_packing_metrics" in captured["metrics"]
    assert "membrane_distance" not in r._metrics_run


def test_runner_estimate_soft_fail_too_few_helices(tmp_path, monkeypatch):
    """Estimate failure soft-falls back to soluble SS."""
    from topos.membrane.geometry import InsufficientTransmembraneHelices

    residues = ["ALA"] * 8
    mmcif_path = tmp_path / "test_structure.cif"
    _write_mmcif_file(file_path=mmcif_path, pdb_id="TEST", chains={"A": residues})

    monkeypatch.setattr(
        runner.pdbtm,
        "fetch_pdbtm_annotation",
        lambda _pdb_id: (_ for _ in ()).throw(runner.pdbtm.PdbtmEntryNotFound("missing")),
    )
    monkeypatch.setattr(
        runner,
        "estimate_membrane_parameters",
        lambda _ctx: (_ for _ in ()).throw(
            InsufficientTransmembraneHelices("Need ≥3 transmembrane helices")
        ),
    )

    with pytest.warns(UserWarning, match="Membrane parameter estimation failed"):
        r = runner.Runner(
            pdb_id="FAKE",
            name="too_few_tm",
            pdb_path=mmcif_path,
            membrane_protein=True,
            output_dir=tmp_path,
        )

    assert r.context.config.membrane_protein is False
    assert "pdbtm_region" not in r.context.residue_table.columns
    assert "ss_domains" in r.context.residue_table.columns
    assert r.context.extras.get("membrane_source") is None


def test_runner_estimate_errors_when_tmbed_missing(tmp_path, monkeypatch):
    """Missing TMbed with estimate=True hard-fails with install/flag guidance."""
    from topos.membrane.tmbed import TmbedNotAvailable

    residues = ["ALA"] * 8
    mmcif_path = tmp_path / "test_structure.cif"
    _write_mmcif_file(file_path=mmcif_path, pdb_id="TEST", chains={"A": residues})

    monkeypatch.setattr(
        runner.pdbtm,
        "fetch_pdbtm_annotation",
        lambda _pdb_id: (_ for _ in ()).throw(runner.pdbtm.PdbtmEntryNotFound("missing")),
    )
    monkeypatch.setattr(
        runner,
        "estimate_membrane_parameters",
        lambda _ctx: (_ for _ in ()).throw(TmbedNotAvailable("tmbed not found")),
    )

    with pytest.raises(RuntimeError, match="estimate_membrane_protein_parameters=False"):
        runner.Runner(
            pdb_id="FAKE",
            name="no_tmbed",
            pdb_path=mmcif_path,
            membrane_protein=True,
            output_dir=tmp_path,
        )


def test_runner_pdbtm_hit_skips_estimate(tmp_path, monkeypatch):
    """Successful PDBTM annotation does not call the estimate path."""
    residues = ["ALA"] * 10
    mmcif_path = tmp_path / "test_structure.cif"
    _write_mmcif_file(file_path=mmcif_path, pdb_id="TEST", chains={"A": residues})

    regions = pd.DataFrame(
        {
            "chain": ["A"],
            "type": ["transmembrane_helix"],
            "seq_beg": [1],
            "seq_end": [10],
            "pdb_beg": [1],
            "pdb_end": [10],
        }
    )
    monkeypatch.setattr(
        runner.pdbtm,
        "fetch_pdbtm_annotation",
        lambda _pdb_id: (regions, np.eye(4)),
    )

    called = {"estimate": False}

    def boom(_ctx):
        called["estimate"] = True
        raise AssertionError("estimate should not run on PDBTM hit")

    monkeypatch.setattr(runner, "estimate_membrane_parameters", boom)
    monkeypatch.setattr(
        runner,
        "resolve_uniprot_accession",
        lambda **_kwargs: ("P02699", "config"),
    )
    from topos.membrane.topdb import SideDefinition

    monkeypatch.setattr(
        runner,
        "fetch_side_definition",
        lambda _acc, _pdb: SideDefinition(side1="Inside", note="test"),
    )

    cfg_path = tmp_path / "pdbtm_hit.toml"
    with cfg_path.open("wb") as f:
        tomli_w.dump(
            {
                "pdb_id": "8SMV",
                "pdb_path": str(mmcif_path),
                "name": "pdbtm_hit",
                "membrane_protein": True,
                "uniprot_id": "P02699",
                "output_dir": str(tmp_path),
            },
            f,
        )
    r = runner.Runner(config_path=cfg_path)

    assert called["estimate"] is False
    assert r.context.config.membrane_protein is True
    assert r.context.extras.get("membrane_source") == "pdbtm"
    assert "pdbtm_region" in r.context.residue_table.columns
    assert (r.context.residue_table["pdbtm_region"] == "transmembrane_helix").sum() == 10
    assert "membrane_side" in r.context.residue_table.columns
    assert (r.context.residue_table["membrane_side"] == "transmembrane").sum() == 10
    assert r.context.extras.get("side_definition") == "Inside"
    assert r.context.extras.get("uniprot_id_source") == "config"


def test_runner_warns_when_uniprot_lookup_fails(tmp_path, monkeypatch):
    """PDBTM hit soft-fails absolute sides when UniProt cannot be resolved."""
    residues = ["ALA"] * 10
    mmcif_path = tmp_path / "test_structure.cif"
    _write_mmcif_file(file_path=mmcif_path, pdb_id="TEST", chains={"A": residues})

    regions = pd.DataFrame(
        {
            "chain": ["A", "A", "A"],
            "type": ["side2", "transmembrane_helix", "side1"],
            "seq_beg": [1, 4, 8],
            "seq_end": [3, 7, 10],
            "pdb_beg": [1, 4, 8],
            "pdb_end": [3, 7, 10],
        }
    )
    monkeypatch.setattr(
        runner.pdbtm,
        "fetch_pdbtm_annotation",
        lambda _pdb_id: (regions, np.eye(4)),
    )
    monkeypatch.setattr(
        runner,
        "resolve_uniprot_accession",
        lambda **_kwargs: (_ for _ in ()).throw(
            runner.UniprotLookupError("SIFTS returned no UniProt mapping for PDB 8SMV")
        ),
    )

    with pytest.warns(UserWarning, match="uniprot_id"):
        r = runner.Runner(
            pdb_id="8SMV",
            name="uniprot_fail",
            pdb_path=mmcif_path,
            membrane_protein=True,
            output_dir=tmp_path,
        )

    assert r.context.extras.get("membrane_source") == "pdbtm"
    assert r.context.extras.get("side_definition") is None
    assert (r.context.residue_table["membrane_side"] == "transmembrane").sum() == 4
    assert r.context.residue_table.loc[
        r.context.residue_table["pdbtm_region"] == "side2", "membrane_side"
    ].isna().all()


def _pdbtm_side_regions():
    return pd.DataFrame(
        {
            "chain": ["A", "A", "A"],
            "type": ["side2", "transmembrane_helix", "side1"],
            "seq_beg": [1, 4, 8],
            "seq_end": [3, 7, 10],
            "pdb_beg": [1, 4, 8],
            "pdb_end": [3, 7, 10],
        }
    )


def test_runner_topdb_miss_fills_membrane_side_from_tmbed(tmp_path, monkeypatch):
    """A TOPDB miss labels existing PDBTM sides from TMbed and keeps PDBTM regions."""
    residues = ["ALA"] * 10
    mmcif_path = tmp_path / "test_structure.cif"
    _write_mmcif_file(file_path=mmcif_path, pdb_id="TEST", chains={"A": residues})

    monkeypatch.setattr(
        runner.pdbtm,
        "fetch_pdbtm_annotation",
        lambda _pdb_id: (_pdbtm_side_regions(), np.eye(4)),
    )

    called = {"estimate": False}

    def boom(_ctx):
        called["estimate"] = True
        raise AssertionError("full membrane estimate should not run on a PDBTM hit")

    monkeypatch.setattr(runner, "estimate_membrane_parameters", boom)
    monkeypatch.setattr(
        runner,
        "fetch_side_definition",
        lambda _acc, _pdb: (_ for _ in ()).throw(
            runner.TopdbSideDefinitionNotFound("TOPDB request failed: 404")
        ),
    )
    seen = {}

    def fake_predict(residue_table, chains=None, use_gpu=False):
        seen["chains"] = chains
        # Helix span covers the side2 residues; outside span runs into the helix.
        return pd.DataFrame(
            {
                "chain": ["A", "A", "A"],
                "type": ["transmembrane_helix", "outside", "inside"],
                "seq_beg": [1, 2, 8],
                "seq_end": [3, 6, 10],
                "pdb_beg": [1, 2, 8],
                "pdb_end": [3, 6, 10],
            }
        )

    monkeypatch.setattr(runner, "predict_tm_regions", fake_predict)

    cfg_path = tmp_path / "topdb_miss.toml"
    with cfg_path.open("wb") as f:
        tomli_w.dump(
            {
                "pdb_id": "9BI6",
                "pdb_path": str(mmcif_path),
                "name": "topdb_miss",
                "membrane_protein": True,
                "uniprot_id": "Q15743",
                "structural_feature_chains": ["A"],
                "output_dir": str(tmp_path),
            },
            f,
        )

    with pytest.warns(UserWarning, match="filled from TMbed"):
        r = runner.Runner(config_path=cfg_path)

    table = r.context.residue_table
    assert called["estimate"] is False
    assert seen["chains"] == ["A"]
    assert r.context.extras.get("membrane_source") == "pdbtm"
    assert r.context.extras.get("membrane_side_source") == "tmbed"
    assert r.context.extras.get("side_definition") is None
    assert list(table.loc[table["resi_struct"] == 1, "pdbtm_region"]) == ["side2"]
    assert table.loc[table["resi_struct"] == 1, "membrane_side"].isna().all()
    assert list(table.loc[table["resi_struct"] == 2, "membrane_side"]) == ["Outside"]
    assert list(table.loc[table["resi_struct"] == 8, "pdbtm_region"]) == ["side1"]
    assert list(table.loc[table["resi_struct"] == 8, "membrane_side"]) == ["Inside"]
    assert list(table.loc[table["resi_struct"] == 4, "membrane_side"]) == ["transmembrane"]


def test_runner_topdb_miss_keeps_geometric_sides_when_tmbed_missing(tmp_path, monkeypatch):
    """TOPDB and TMbed both missing leaves loop membrane_side empty."""
    residues = ["ALA"] * 10
    mmcif_path = tmp_path / "test_structure.cif"
    _write_mmcif_file(file_path=mmcif_path, pdb_id="TEST", chains={"A": residues})

    monkeypatch.setattr(
        runner.pdbtm,
        "fetch_pdbtm_annotation",
        lambda _pdb_id: (_pdbtm_side_regions(), np.eye(4)),
    )
    monkeypatch.setattr(
        runner,
        "fetch_side_definition",
        lambda _acc, _pdb: (_ for _ in ()).throw(
            runner.TopdbSideDefinitionNotFound("TOPDB request failed: 404")
        ),
    )
    monkeypatch.setattr(
        runner,
        "predict_tm_regions",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            runner.TmbedNotAvailable("tmbed not found")
        ),
    )

    cfg_path = tmp_path / "topdb_miss_no_tmbed.toml"
    with cfg_path.open("wb") as f:
        tomli_w.dump(
            {
                "pdb_id": "7DW9",
                "pdb_path": str(mmcif_path),
                "name": "topdb_miss_no_tmbed",
                "membrane_protein": True,
                "uniprot_id": "P30518",
                "output_dir": str(tmp_path),
            },
            f,
        )

    with pytest.warns(UserWarning, match="Absolute membrane_side labels were skipped"):
        r = runner.Runner(config_path=cfg_path)

    table = r.context.residue_table
    assert r.context.extras.get("membrane_source") == "pdbtm"
    assert r.context.extras.get("membrane_side_source") is None
    assert (table["membrane_side"] == "transmembrane").sum() == 4
    assert table.loc[table["pdbtm_region"] == "side1", "membrane_side"].isna().all()
    assert table.loc[table["pdbtm_region"] == "side2", "membrane_side"].isna().all()


def test_runner_estimate_assigns_membrane_side_from_tmbed_regions(tmp_path, monkeypatch):
    """Estimate path fills loop regions and absolute membrane_side from TMbed labels."""
    residues = ["ALA"] * 24
    mmcif_path = tmp_path / "test_structure.cif"
    _write_mmcif_file(file_path=mmcif_path, pdb_id="TEST", chains={"A": residues})

    monkeypatch.setattr(
        runner.pdbtm,
        "fetch_pdbtm_annotation",
        lambda _pdb_id: (_ for _ in ()).throw(runner.pdbtm.PdbtmEntryNotFound("missing")),
    )

    regions = pd.DataFrame(
        {
            "chain": ["A"] * 5,
            "type": [
                "inside",
                "transmembrane_helix",
                "outside",
                "transmembrane_helix",
                "inside",
            ],
            "seq_beg": [1, 4, 10, 14, 20],
            "seq_end": [3, 9, 13, 19, 24],
            "pdb_beg": [1, 4, 10, 14, 20],
            "pdb_end": [3, 9, 13, 19, 24],
        }
    )
    monkeypatch.setattr(
        runner,
        "estimate_membrane_parameters",
        lambda _ctx: (regions, np.eye(4)),
    )

    with pytest.warns(UserWarning, match="estimating membrane parameters"):
        r = runner.Runner(
            pdb_id="FAKE",
            name="tmbed_sides",
            pdb_path=mmcif_path,
            membrane_protein=True,
            output_dir=tmp_path,
        )

    assert r.context.extras.get("membrane_source") == "tmbed_estimate"
    table = r.context.residue_table
    assert table["pdbtm_region"].notna().all()
    assert table["ss_domains"].notna().any()
    inside = table.loc[table["resi_struct"] == 1]
    outside = table.loc[table["resi_struct"] == 10]
    assert list(inside["pdbtm_region"]) == ["side1"]
    assert list(inside["membrane_side"]) == ["Inside"]
    assert str(inside["pdbtm_region_detailed"].iloc[0]).startswith("side1_")
    assert list(outside["pdbtm_region"]) == ["side2"]
    assert list(outside["membrane_side"]) == ["Outside"]
    assert str(outside["pdbtm_region_detailed"].iloc[0]).startswith("side2_")
    labels = table["ss_domains"].dropna().astype(str)
    assert not labels.str.startswith(("inside", "outside")).any()
    assert set(table["pdbtm_region"]) <= {"side1", "side2", "transmembrane_helix", "unknown"}


def test_runner_estimate_uses_orchestrator_with_canned_tmbed(tmp_path, monkeypatch):
    """Runner estimate path calls real orchestrator with canned TMbed regions."""
    residues = ["ALA"] * 24
    mmcif_path = tmp_path / "test_structure.cif"
    _write_mmcif_file(file_path=mmcif_path, pdb_id="TEST", chains={"A": residues})

    monkeypatch.setattr(
        runner.pdbtm,
        "fetch_pdbtm_annotation",
        lambda _pdb_id: (_ for _ in ()).throw(runner.pdbtm.PdbtmEntryNotFound("missing")),
    )

    canned = pd.DataFrame(
        {
            "chain": ["A", "A", "A"],
            "type": ["transmembrane_helix"] * 3,
            "seq_beg": [1, 9, 17],
            "seq_end": [8, 16, 24],
            "pdb_beg": [1, 9, 17],
            "pdb_end": [8, 16, 24],
        }
    )
    monkeypatch.setattr(
        "topos.membrane.estimate.predict_tm_regions",
        lambda residue_table, chains=None, use_gpu=False: canned,
    )
    # Avoid depending on toy linear coords for usable helix axes.
    monkeypatch.setattr(
        "topos.membrane.estimate.estimate_membrane_tmatrix",
        lambda _aa, _regions: np.eye(4),
    )

    with pytest.warns(UserWarning, match="estimating membrane parameters"):
        r = runner.Runner(
            pdb_id="FAKE",
            name="canned_tmbed",
            pdb_path=mmcif_path,
            membrane_protein=True,
            output_dir=tmp_path,
        )

    assert r.context.config.membrane_protein is True
    assert r.context.extras.get("membrane_source") == "tmbed_estimate"
    assert "pdbtm_region" in r.context.residue_table.columns
    assert (r.context.residue_table["pdbtm_region"] == "transmembrane_helix").sum() == 24


def test_runner_initialization_overrides_mutation_data(tmp_path):
    """Test that mutation data can be loaded with custom column names specified in config."""
    # Create a mock mutation dataset with CUSTOM column names
    residue_table = _make_residue_table(
        num_chains=1,
        num_residues=10,
        start_resis=1,
        make_muts=True
    )

    # Use custom column names different from defaults
    mut_dataset = residue_table[['resn_mut', 'resi_mut', 'resm', 'effect', 'type']]
    mut_dataset = mut_dataset.rename(columns={
        'resn_mut': 'wt_residue',  # custom name instead of 'wildtype'
        'resi_mut': 'res_position',  # custom name instead of 'position'
        'resm': 'mut_residue',  # custom name instead of 'mutation'
        'effect': 'fitness_score',  # custom name instead of 'effect'
        'type': 'mut_type'  # custom name instead of 'type'
    })

    mut_data_path = tmp_path / 'mut_data.csv'
    mut_dataset.to_csv(mut_data_path, index=False)

    # Create synthetic mmcif file to match mutation data
    residues = residue_table[['resn_mut', 'resi_mut']].drop_duplicates()['resn_mut']
    mmcif_path = tmp_path / "test_structure.cif"
    _write_mmcif_file(file_path=mmcif_path, pdb_id="TEST", chains={"A": residues.tolist()})

    # Create config file with custom column names
    config_path = tmp_path / 'config.toml'
    config_dict = {
        'pdb_id': '8SMV',
        'name': 'test_protein',
        'mutation_data_chain': 'A',
        'mutation_data_path': str(mut_data_path),
        'mutation_residue_col_name': 'wt_residue',
        'mutation_residue_idx_name': 'res_position',
        'mutation_col_name': 'mut_residue',
        'mutation_type_col_name': 'mut_type',
        'mutation_score_col_name': 'fitness_score'
    }
    with config_path.open("wb") as f:
        tomli_w.dump(config_dict, f)

    mut_runner = runner.Runner(
        pdb_path=mmcif_path,
        config_path=config_path
    )
    assert mut_runner.context.config.pdb_path == mmcif_path
    assert mut_runner.context.config.mutation_data_path == mut_data_path
    # Check that 'effect' column exists (standardized name after loading)
    assert 'effect' in mut_runner.context.residue_table.columns.tolist()
    # Verify the config has the custom column names
    assert mut_runner.context.config.mutation_residue_col_name == 'wt_residue'
    assert mut_runner.context.config.mutation_score_col_name == 'fitness_score'
    
    # Check that residue_table has align_pos column and is sorted appropriately
    assert 'align_pos' in mut_runner.context.residue_table.columns, "residue_table should have align_pos column"
    
    # Check that mutation chain A comes first
    chains = mut_runner.context.residue_table['chain'].tolist()
    unique_chains = []
    for c in chains:
        if not unique_chains or unique_chains[-1] != c:
            unique_chains.append(c)
    
    assert unique_chains[0] == 'A', "Mutation chain A should come first"
    
    # Check that within each chain, align_pos is sorted
    for chain in mut_runner.context.residue_table['chain'].unique():
        chain_df = mut_runner.context.residue_table[mut_runner.context.residue_table['chain'] == chain]
        align_pos_values = chain_df['align_pos'].tolist()
        assert align_pos_values == sorted(align_pos_values), f"Within chain {chain}, align_pos should be sorted"

    # Now test with invalid chain specified in config
    bad_config = config_dict.copy()
    bad_config['mutation_data_chain'] = 'B'  # chain not in mmcif
    bad_config_path = tmp_path / 'bad_config.toml'

    with bad_config_path.open("wb") as f:
        tomli_w.dump(bad_config, f)

    with pytest.raises(ValueError, match="Specified mutation_data_chain 'B' not found in structure chains"):
        _ = runner.Runner(
            pdb_path=mmcif_path,
            config_path=bad_config_path
        )


def test_runner_sets_pydssp_backend_when_mkdssp_missing(tmp_path, monkeypatch):
    residues = ['ALA', 'VAL', 'GLY', 'SER', 'THR']
    mmcif_path = tmp_path / "test_structure.cif"
    _write_mmcif_file(file_path=mmcif_path, pdb_id="TEST", chains={"A": residues})

    mock_ss_df = pd.DataFrame({
        "chain": ["A"] * len(residues),
        "resi": [1, 2, 3, 4, 5],
        "sse": ["c"] * len(residues),
        "ss_group": ["c_1"] * len(residues),
    })

    monkeypatch.setattr(runner.shutil, "which", lambda _x: None)
    monkeypatch.setattr(runner, "get_secondary_structure_annotations", lambda _ctx: mock_ss_df)

    with pytest.warns(UserWarning, match="mkdssp was not found"):
        myrunner = runner.Runner(
            pdb_id='test',
            pdb_path=mmcif_path,
            name='test_backend',
            membrane_protein=False,
            output_dir=tmp_path,
        )

    assert myrunner.context.extras["ss_backend"] == "pydssp"


def test_runner_initialization_mutation_data_incorrect_columns(tmp_path):
    """Test that an appropriate error is raised when column names are incorrect."""
    # Create a mock mutation dataset
    residue_table = _make_residue_table(
        num_chains=1,
        num_residues=10,
        start_resis=1,
        make_muts=True
    )

    # Create mutation data with standard column names
    mut_dataset = residue_table[['resn_mut', 'resi_mut', 'resm', 'effect', 'type']]
    mut_dataset = mut_dataset.rename(columns={
        'resn_mut': 'wildtype',
        'resi_mut': 'position',
        'resm': 'mutation',
        'effect': 'effect',
        'type': 'type'
    })

    mut_data_path = tmp_path / 'mut_data.csv'
    mut_dataset.to_csv(mut_data_path, index=False)

    # Create synthetic mmcif file to match mutation data
    residues = residue_table[['resn_mut', 'resi_mut']].drop_duplicates()['resn_mut']
    mmcif_path = tmp_path / "test_structure.cif"
    _write_mmcif_file(file_path=mmcif_path, pdb_id="TEST", chains={"A": residues.tolist()})

    # Create config file with INCORRECT column names
    config_path = tmp_path / 'config.toml'
    config_dict = {
        'pdb_id': '8SMV',
        'name': 'test_protein',
        'mutation_data_chain': 'A',
        'mutation_data_path': str(mut_data_path),
        'mutation_residue_col_name': 'wrong_wt_col',  # incorrect column name
        'mutation_residue_idx_name': 'position',
        'mutation_col_name': 'mutation',
        'mutation_type_col_name': 'type',
        'mutation_score_col_name': 'effect'
    }
    with config_path.open("wb") as f:
        tomli_w.dump(config_dict, f)

    # Verify that appropriate error is raised with detailed message
    with pytest.raises(ValueError, match=r"Columns \['wrong_wt_col'\] not found in mutation scores file"):
        runner.Runner(
            pdb_path=mmcif_path,
            config_path=config_path
        )


def test_runner_initialization_bad_config(tmp_path):
    """Test that FileNotFoundError is raised when config file doesn't exist."""
    # Path to a non-existent config file
    config_path = tmp_path / 'nonexistent_config.toml'

    with pytest.raises(FileNotFoundError, match="Configuration file not found at"):
        runner.Runner(config_path=config_path)


def test_runner_initialization_invalid_config(tmp_path):
    """Test that ValueError is raised when config file has invalid TOML syntax."""
    # Create a config file with invalid TOML syntax
    config_path = tmp_path / 'invalid_config.toml'
    with config_path.open("w") as f:
        f.write("pdb_id = 8smv\n")  # Invalid: missing quotes around string value
        f.write("name = invalid toml syntax\n")  # Invalid: missing quotes around string value
        f.write("[broken section\n")  # Invalid: missing closing bracket

    with pytest.raises(ValueError, match="Invalid TOML in configuration file"):
        runner.Runner(config_path=config_path)


def test_runner__merge_config(tmp_path):
    config_path = tmp_path / 'config.toml'
    _make_config_file(config_path, mutation_data_path=None)
    myrunner = runner.Runner(config_path=config_path)

    # make placeholder files
    pdb_file_path = tmp_path / '1abc.cif'
    pdb_file_path.touch()
    aaindex_file_path = tmp_path / 'aaindex.csv'
    aaindex_file_path.touch()

    base_config = Config(
        pdb_id='1abc',
        name='test_protein',
        pdb_path=pdb_file_path,
        membrane_protein=False,
        mutation_data_path=None,
        aaindex_path=aaindex_file_path
    )

    overrides = {
        'pdb_id': '2xyz',
        'membrane_protein': True
    }

    merged_config = myrunner._merge_config(base=base_config, overrides=overrides)

    assert merged_config.pdb_id == '2xyz'
    assert merged_config.pdb_path == pdb_file_path
    assert merged_config.membrane_protein is True
    assert merged_config.mutation_data_path is None
    assert merged_config.aaindex_path == aaindex_file_path

    # Test missing pdb_id, pdb_path, and uniprot_id
    empty_config = Config(name='test')
    with pytest.raises(ValueError, match="Either 'pdb_id', 'pdb_path', or 'uniprot_id' must be provided"):
        myrunner._merge_config(base=empty_config, overrides={})
    with pytest.raises(ValueError, match="Either 'pdb_id', 'pdb_path', or 'uniprot_id' must be provided"):
        myrunner._merge_config(base=empty_config,
                               overrides={'membrane_protein': True})

    # Test that name is auto-derived from pdb_id when not explicitly provided
    empty_config = Config(pdb_id='1abc')
    merged = myrunner._merge_config(base=empty_config, overrides={})
    assert merged.name == '1abc'
    merged2 = myrunner._merge_config(base=empty_config,
                                     overrides={'membrane_protein': True})
    assert merged2.name == '1abc'

    # Test that name is auto-derived from uniprot_id when not explicitly provided
    uniprot_config = Config(uniprot_id='P12345')
    merged3 = myrunner._merge_config(base=uniprot_config, overrides={})
    assert merged3.name == 'P12345'


def test_runner_initialization_from_uniprot_config(tmp_path):
    """Test that Runner can initialize from config using only uniprot_id."""
    config_path = tmp_path / 'config.toml'
    _make_config_file(config_path, pdb_id=None, name=None, uniprot_id='P00533', mutation_data_path="")

    uniprot_runner = runner.Runner(config_path=config_path)

    assert uniprot_runner.context.array is not None
    assert uniprot_runner.context.array.array_length() > 0
    assert uniprot_runner.context.residue_table is not None
    assert len(uniprot_runner.context.residue_table) > 0
    assert uniprot_runner.context.config.uniprot_id == 'P00533'
    assert uniprot_runner.context.config.pdb_id is None
    assert uniprot_runner.context.config.pdb_path is None
    assert uniprot_runner.context.config.name == 'P00533'




def test_runner__merge_features(tmp_path):
    pdb_id = '8smv'

    myrunner = runner.Runner(
        pdb_id=pdb_id,
        name='test_merge_features',
        pdb_path=None,
        membrane_protein=False,
        mutation_data_path=None,
        output_dir=tmp_path,
    )

    residue_table = _make_residue_table(num_residues=6, num_chains=2, start_resis=[1,8], make_muts=False)

    # df1 has residue level features from a subset of the residues
    df1_keep_resis = np.random.choice(residue_table['resi_struct'], size=7, replace=False)
    df1 = residue_table[residue_table['resi_struct'].isin(df1_keep_resis)].copy()
    df1 = df1[['chain', 'resi_struct', 'resn_struct']]
    df1['feature1'] = np.random.rand(len(df1))

    # df2 has residue-level features from a subset of positions in chain A
    df2_keep_resis = np.random.choice(residue_table[residue_table['chain']=='A']['resi_struct'], size=3, replace=False)
    df2 = residue_table[(residue_table['chain']=='A') & (residue_table['resi_struct'].isin(df2_keep_resis))].copy()
    df2 = df2[['chain', 'resi_struct', 'resn_struct']]
    df2['feature2'] = np.random.rand(len(df2))

    # df3 has residue level features from residues in Chain B
    df3_keep_resis = np.random.choice(residue_table.loc[residue_table['chain']=='B']['resi_struct'],
                                      size=5, replace=False)
    df3 = residue_table[residue_table['resi_struct'].isin(df3_keep_resis)].copy()
    df3 = df3[['chain', 'resi_struct', 'resn_struct']]
    df3['feature3'] = np.random.rand(len(df3))

    result_frames = [df1, df2, df3]

    class MockConfig:
        structural_feature_chains = None

    class MockContext:
        def __init__(self, residue_table):
            self.residue_table = residue_table
            self.config = MockConfig()
    myrunner.context = MockContext(residue_table=residue_table)

    merged_df = myrunner._merge_features(result_frames, mutations=False)

    assert 'resm' not in merged_df.columns.tolist()
    assert len(merged_df) == len(residue_table)

    # Check that df values are correctly merged
    df1_mask = merged_df['resi_struct'].isin(df1_keep_resis)
    assert not merged_df.loc[df1_mask, 'feature1'].isnull().all()
    assert merged_df.loc[~df1_mask, 'feature1'].isnull().all()

    df2_mask = (merged_df['chain']=='A') & (merged_df['resi_struct'].isin(df2_keep_resis))
    assert not merged_df.loc[df2_mask, 'feature2'].isnull().all()
    assert merged_df.loc[~df2_mask, 'feature2'].isnull().all()

    df3_mask = merged_df['resi_struct'].isin(df3_keep_resis)
    assert not merged_df.loc[df3_mask, 'feature3'].isnull().all()
    assert merged_df.loc[~df3_mask, 'feature3'].isnull().all()


def test_runner__merge_features_warns_and_drops_duplicate_metric_keys(tmp_path):
    """Metric frames with duplicate structure keys should warn then keep last."""
    myrunner = runner.Runner(
        pdb_id='8smv',
        name='test_merge_dup_keys',
        membrane_protein=False,
        mutation_data_path=None,
        output_dir=tmp_path,
    )

    residue_table = _make_residue_table(num_residues=3, num_chains=1, start_resis=[1], make_muts=False)
    metric = pd.DataFrame({
        'chain': ['A', 'A'],
        'resi_struct': [1, 1],
        'resn_struct': [residue_table.loc[0, 'resn_struct'], residue_table.loc[0, 'resn_struct']],
        'feature1': [0.1, 0.2],
    })

    class MockConfig:
        structural_feature_chains = None
        mutation_data_chain = None

    class MockContext:
        def __init__(self, residue_table):
            self.residue_table = residue_table
            self.config = MockConfig()

    myrunner.context = MockContext(residue_table=residue_table)

    with pytest.warns(UserWarning, match=r"_merge_features metric frame 0"):
        merged = myrunner._merge_features([metric], mutations=False)

    # Last colliding metric row is kept; merge does not inflate.
    assert 'feature1' in merged.columns
    assert (merged.loc[merged['resi_struct'] == 1, 'feature1'] == 0.2).all()
    assert len(merged) == len(residue_table.drop_duplicates())


def test_runner__merge_features_scaffold_allows_multi_resm(tmp_path):
    """One scaffold row per resm is expected; do not warn as insertion-code collision."""
    import warnings

    myrunner = runner.Runner(
        pdb_id='8smv',
        name='test_merge_multi_resm',
        membrane_protein=False,
        mutation_data_path=None,
        output_dir=tmp_path,
    )

    residue_table = _make_residue_table(num_residues=3, num_chains=1, start_resis=[1], make_muts=True)
    # Sanity: DMS-style expansion has repeated structure keys across resm.
    assert residue_table.duplicated(subset=['chain', 'resi_struct', 'resn_struct']).any()
    assert not residue_table.duplicated(
        subset=['chain', 'resi_struct', 'resn_struct', 'resm']
    ).any()

    metric = residue_table[['chain', 'resi_struct', 'resn_struct']].drop_duplicates().copy()
    metric['feature1'] = 1.0

    class MockConfig:
        structural_feature_chains = None
        mutation_data_chain = 'A'

    class MockContext:
        def __init__(self, residue_table):
            self.residue_table = residue_table
            self.config = MockConfig()

    myrunner.context = MockContext(residue_table=residue_table)

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter('always')
        merged = myrunner._merge_features([metric], mutations=True)

    scaffold_warnings = [
        w for w in recorded
        if issubclass(w.category, UserWarning)
        and '_merge_features residue_table scaffold' in str(w.message)
    ]
    assert scaffold_warnings == []
    assert len(merged) == len(residue_table.drop_duplicates())


def test_runner__merge_features_with_muts(tmp_path):
    pdb_id = '8smv'

    myrunner = runner.Runner(
        pdb_id=pdb_id,
        name='test_merge_features_with_muts',
        pdb_path=None,
        membrane_protein=False,
        mutation_data_path=None,
        output_dir=tmp_path,
    )

    residue_table = _make_residue_table(num_residues=6, num_chains=2, start_resis=[1,8], make_muts=[True, False])
    residue_table_no_muts = residue_table[['chain', 'resi_struct', 'resn_struct', 'resi_mut', 'resn_mut']].drop_duplicates().reset_index(drop=True)

    # df1 has residue level features from a subset of the residues
    df1_keep_resis = np.random.choice(residue_table_no_muts['resi_struct'], size=7, replace=False)
    df1 = residue_table_no_muts[residue_table_no_muts['resi_struct'].isin(df1_keep_resis)].copy()
    df1 = df1[['chain', 'resi_struct', 'resn_struct']]
    df1['feature1'] = np.random.rand(len(df1))

    # df2 has mutation-level features for all mutations from a subset of positions in chain A
    df2_keep_resis = np.random.choice(residue_table[residue_table['chain']=='A']['resi_mut'], size=3, replace=False)
    df2 = residue_table[(residue_table['chain']=='A') & (residue_table['resi_mut'].isin(df2_keep_resis))].copy()
    df2 = df2[['chain', 'resi_mut', 'resn_mut', 'resm']]
    df2['feature2'] = np.random.rand(len(df2))

    # df3 has residue level features from residues in Chain B
    df3_keep_resis = np.random.choice(residue_table_no_muts.loc[residue_table_no_muts['chain']=='B']['resi_struct'],
                                      size=5, replace=False)
    df3 = residue_table_no_muts[residue_table_no_muts['resi_struct'].isin(df3_keep_resis)].copy()
    df3 = df3[['chain', 'resi_struct', 'resn_struct']]
    df3['feature3'] = np.random.rand(len(df3))

    # df4 has a subset of mutations at each position
    df4_keep_resis = np.random.choice(len(residue_table), size=40, replace=False)
    df4 = residue_table.iloc[df4_keep_resis].copy()
    df4 = df4[['chain', 'resi_mut', 'resn_mut', 'resm']]
    df4['feature4'] = np.random.rand(len(df4))

    result_frames = [df1, df2, df3, df4]

    class MockConfig:
        def __init__(self):
            self.mutation_data_chain = 'A'
            self.structural_feature_chains = None

    class MockContext:
        def __init__(self, residue_table):
            self.residue_table = residue_table
            self.config = MockConfig()

    myrunner.context = MockContext(residue_table=residue_table)

    merged_df = myrunner._merge_features(result_frames, mutations=True)

    assert len(merged_df) == len(residue_table)
    assert 'resm' in merged_df.columns.tolist()

    # Check that df values are correctly merged for structure-based features
    df1_mask = merged_df['resi_struct'].isin(df1_keep_resis)
    assert not merged_df.loc[df1_mask, 'feature1'].isnull().all()
    assert merged_df.loc[~df1_mask, 'feature1'].isnull().all()

    # Check sequence-based features
    df2_mask = (merged_df['chain']=='A') & (merged_df['resi_mut'].isin(df2_keep_resis))
    assert not merged_df.loc[df2_mask, 'feature2'].isnull().all()
    assert merged_df.loc[~df2_mask, 'feature2'].isnull().all()

    df3_mask = merged_df['resi_struct'].isin(df3_keep_resis)
    assert not merged_df.loc[df3_mask, 'feature3'].isnull().all()
    assert merged_df.loc[~df3_mask, 'feature3'].isnull().all()

    df4 = df4.set_index(['chain', 'resi_mut', 'resn_mut', 'resm'])
    merged_df = merged_df.set_index(['chain', 'resi_mut', 'resn_mut', 'resm'])
    df4_mask = merged_df.index.isin(df4.index)
    assert not merged_df.loc[df4_mask, 'feature4'].isnull().all()
    assert merged_df.loc[~df4_mask,  'feature4'].isnull().all()

    # Reset index for sorting checks
    merged_df = merged_df.reset_index()

    # Check that output is sorted appropriately (chains in order)
    chains = merged_df['chain'].tolist()
    unique_chains = []
    for c in chains:
        if not unique_chains or unique_chains[-1] != c:
            unique_chains.append(c)
    # Should be alphabetically sorted since no mutation_chain
    assert unique_chains == sorted(unique_chains), "Chains should be alphabetically sorted"


def test_runner_run_metric(tmp_path):
    # Create a mock mutation dataset
    residue_table = _make_residue_table(
        num_chains=1,
        num_residues=10,
        start_resis=1,
        make_muts=True
    )
    # add membrane region columns so that we don't need to integrate with PDBTM to test
    residue_table['pdbtm_region'] = 'transmembrane_helix'
    residue_table['pdbtm_region_detailed'] = 'transmembrane_helix_1'

    mut_dataset = residue_table[['resn_mut', 'resi_mut', 'resm', 'effect', 'type']]
    mut_dataset = mut_dataset.rename(columns={
        'resn_mut': 'wildtype',
        'resi_mut': 'position',
        'resm': 'mutation',
        'effect': 'effect',
        'type': 'type'
    })

    mut_data_path = tmp_path / 'mut_data.csv'
    mut_dataset.to_csv(mut_data_path, index=False)

    # Create synthetic mmcif file to match mutation data
    residues = residue_table[['resn_mut', 'resi_mut']].drop_duplicates()['resn_mut']
    mmcif_path = tmp_path / "test_structure.cif"
    _write_mmcif_file(file_path=mmcif_path, pdb_id="TEST", chains={"A": residues.tolist()})

    # make aaindex data
    aaindex_path = tmp_path / 'aaindex.csv'
    aaindex_data = _make_aaindex_data(accessions=['AA1', 'AA2'])
    aaindex_data.to_csv(aaindex_path, index=False)

    # Make config file
    config_path = tmp_path / 'config.toml'
    _make_config_file(config_path, mutation_data_path=mut_data_path, mutation_data_chain='A',
                      aaindex_path=aaindex_path)

    myrunner = runner.Runner(
        pdb_id='test',
        pdb_path=mmcif_path,
        membrane_protein=False,
        mutation_data_path=mut_data_path,
        config_path=config_path
    )

    # modify arguments for downstream metrics
    myrunner.context.config.membrane_protein = True
    myrunner.context.residue_table = residue_table

    # get metrics that are registered
    metrics = _REGISTRY.keys()

    # run each metric individually to ensure 'provides' columns are present
    for metric in metrics:
        meta, func = _REGISTRY[metric]
        provides = meta.provides
        returned_features = myrunner.run_metrics(metrics=[metric], mutations=True)

        returned_cols = returned_features.columns.tolist()
        expected_cols = [
            'chain',
            'resi_mut',
            'resn_mut',
            'resi_struct',
            'resn_struct',
            'resm',
            'type',
            'name',
            'struct_info',
        ]
        if 'ss_group' in myrunner.context.residue_table.columns:
            expected_cols.append('ss_group')
        if 'ss_domains' in myrunner.context.residue_table.columns:
            expected_cols.append('ss_domains')
        if 'ss_category' in myrunner.context.residue_table.columns:
            expected_cols.append('ss_category')

        if metric == 'aaindex_scores':
            for _, r in aaindex_data.iterrows():
                base = f"{r['accession']}_{r['category']}"
                expected_cols.extend([f'{base}_wt', f'{base}_mut', f'{base}_diff'])
        elif metric == 'kidera_factors':
            for factornum in range(1, 11):
                expected_cols.extend([f'kidera_f{factornum}_wt', f'kidera_f{factornum}_mut', f'kidera_f{factornum}_diff'])
        else:
            expected_cols.extend(provides)

        assert set(expected_cols) == set(returned_cols)

    # run all metrics
    returned_features = myrunner.run_metrics(metrics=list(metrics), mutations=True)
    assert len(returned_features) == len(residue_table)


def test_runner_run_metric_no_mutations(tmp_path):
    pdb_id = '8smv'

    myrunner = runner.Runner(
        pdb_id=pdb_id,
        name='test_no_mutations',
        pdb_path=None,
        membrane_protein=False,
        mutation_data_path=None,
        output_dir=tmp_path,
    )

    # run multiple metrics
    returned_features = myrunner.run_metrics(metrics=['sasa', 'kyte_doolittle'])

    # Check that all residues are present and no 'resm' column
    assert len(returned_features) == len(myrunner.context.residue_table)
    assert 'resm' not in returned_features.columns.tolist()


def test_runner_run(tmp_path):
    pdb_id = '4LDE'

    myrunner = runner.Runner(
        pdb_id=pdb_id,
        name='test_run',
        pdb_path=None,
        membrane_protein=False,
        mutation_data_path=None,
        output_dir=tmp_path,
    )

    # run multiple metrics
    myrunner.run()
    returned_features = myrunner.features

    # Check that output has same length as residue table.
    assert len(returned_features) == len(myrunner.context.residue_table)

    # Verify integration outputs are present and populated.
    ss_cols = [c for c in returned_features.columns if c.startswith('ss_')]
    neighborhood_cols = [c for c in returned_features.columns if c.startswith('n_')]
    ligand_cols = [
        c for c in returned_features.columns
        if c.startswith('ligand_') and c.endswith('_interactions')
    ]
    graph_cols = [c for c in returned_features.columns if c.startswith('graph_')]
    expected_graph_cols = {
        f'graph_{bond_type}_{metric_col}'
        for bond_type in ['all', 'vdw_contact', 'hbond']
        for metric_col in [
            'graph_betweenness_centrality',
            'graph_closeness_centrality',
            'graph_eigenvector_centrality',
            'graph_core_number',
            'graph_community_id',
            'graph_in_lcc',
        ]
    }

    assert ss_cols, "Expected at least one secondary-structure column (prefix 'ss_')."
    assert neighborhood_cols, "Expected at least one neighborhood column (prefix 'n_')."
    assert ligand_cols, "Expected at least one ligand interaction column (pattern 'ligand_*_interactions')."
    assert graph_cols, "Expected at least one graph column (prefix 'graph_')."
    assert expected_graph_cols.issubset(set(returned_features.columns.tolist())), (
        "Expected graph columns from all/vdw_contact/hbond graph metric passes."
    )

    assert returned_features[ss_cols].notna().any().any(), "Secondary-structure columns are all null."
    assert returned_features[neighborhood_cols].notna().any().any(), "Neighborhood columns are all null."
    assert returned_features[ligand_cols].notna().any().any(), "Ligand interaction columns are all null."
    all_graph_cols = [c for c in returned_features.columns if c.startswith('graph_all_')]
    assert returned_features[all_graph_cols].notna().any().any(), "graph_all_* columns are all null."


def test_runner_run_adds_sequence_window_features(tmp_path):
    residue_table = _make_residue_table(
        num_chains=1,
        num_residues=6,
        start_resis=1,
        make_muts=True,
    )
    mut_dataset = residue_table[["resn_mut", "resi_mut", "resm", "effect", "type"]].rename(
        columns={
            "resn_mut": "wildtype",
            "resi_mut": "position",
            "resm": "mutation",
        }
    )
    mut_data_path = tmp_path / "mut_data.csv"
    mut_dataset.to_csv(mut_data_path, index=False)

    residues = residue_table[["resn_mut", "resi_mut"]].drop_duplicates()["resn_mut"]
    mmcif_path = tmp_path / "test_structure.cif"
    _write_mmcif_file(file_path=mmcif_path, pdb_id="TEST", chains={"A": residues.tolist()})

    config_path = tmp_path / "config.toml"
    _make_config_file(config_path, mutation_data_path=mut_data_path, mutation_data_chain="A")

    myrunner = runner.Runner(
        pdb_id="TEST",
        name="test_sequence_window_run",
        pdb_path=mmcif_path,
        membrane_protein=False,
        mutation_data_path=mut_data_path,
        config_path=config_path,
    )
    myrunner.context.extras["bonds_df"] = pd.DataFrame(
        columns=[
            "chain",
            "resi_struct",
            "resn_struct",
            "partner_chain",
            "partner_resi",
            "partner_resn",
            "partner_residue_key",
            "bond_type",
            "protein_protein",
            "extras",
        ]
    )

    myrunner.run(metrics=["effect_ranking", "blosum_score", "aa_groupings"])

    assert "sequence_window_effect" in myrunner.features.columns
    assert "sequence_window_effect_ranking" in myrunner.features.columns
    assert "sequence_window_blosum90" in myrunner.features.columns
    assert "sequence_window_mut_aa_group" not in myrunner.features.columns
    assert myrunner.features["sequence_window_effect"].notna().any()

    residue_level = myrunner.features[
        ["chain", "resi_mut", "resn_mut", "sequence_window_effect"]
    ].drop_duplicates()
    assert len(residue_level) == residue_table["resi_mut"].nunique()


def test_run_neighborhood_requires_run_first(tmp_path):
    """run_neighborhood must be called after run(); it raises if self.features is missing."""
    config_path = tmp_path / 'config.toml'
    _make_config_file(config_path)

    base_runner = runner.Runner(config_path=config_path)
    with pytest.raises(ValueError, match="No features to extend"):
        base_runner.run_neighborhood(cutoff=10.0)


def test_run_neighborhood_fills_extras_and_merges(tmp_path):
    """run_neighborhood fills context.extras['residue_neighbors'] and merges neighborhood columns into self.features."""
    config_path = tmp_path / 'config.toml'
    _make_config_file(config_path)

    myrunner = runner.Runner(config_path=config_path)
    myrunner.features = myrunner.run_metrics(metrics=['sasa', 'kyte_doolittle'])

    myrunner.run_neighborhood(cutoff=10.0)

    # Extras filled with residue_key -> [residue_key, ...]; no self-neighbors
    mapping = myrunner.context.extras['residue_neighbors']
    assert isinstance(mapping, dict)
    for residue_key, neighbors in mapping.items():
        assert isinstance(residue_key, str)
        assert ":" in residue_key
        assert isinstance(neighbors, list)
        assert residue_key not in neighbors, "neighbors must not include self"

    assert 'n_same_chain_neighbors' in myrunner.features.columns
    assert 'neighborhood_sasa' in myrunner.features.columns
    assert 'neighborhood_kyte_doolittle' in myrunner.features.columns
    assert myrunner.features['n_same_chain_neighbors'].shape[0] == myrunner.features.shape[0]


def test_runner_save_results(tmp_path):
    # Create data to save
    features_df = pd.DataFrame({
        'chain': ['A', 'A', 'B'],
        'resi_struct': [1, 2, 8],
        'resn_struct': ['ALA', 'VAL', 'GLY'],
        'resi_mut': [1, 2, np.nan],
        'resn_mut': ['ALA', 'VAL', np.nan],
        'resm': ['ARG', 'SER', np.nan],
        'struct_info': [True, True, True],
        'mut_info': [True, True, False],
        'feature1': [0.1, 0.2, 0.3],
        'feature2': [0.4, 0.5, 0.6]
    })

    residue_table = _make_residue_table()
    residue_table['ss_domains'] = 'TMD_1'
    residue_table['ss_group'] = 'TM1'
    residue_table['pdbtm_region'] = 'transmembrane_helix'
    residue_table['pdbtm_region_detailed'] = 'transmembrane_helix_1'
    residue_table['membrane_side'] = 'transmembrane'

    # Create runner
    pdb_id = '8smv'

    save_runner = runner.Runner(
        pdb_id=pdb_id,
        name='test_save_results',
        membrane_protein=True,
        output_dir=tmp_path / 'init_output_dir',
    )
    save_runner.features = features_df
    save_runner.context.residue_table = residue_table
    save_runner.context.extras["membrane_source"] = "pdbtm"
    save_runner.context.extras["side_definition"] = "Inside"
    save_runner.context.extras["side_definition_note"] = "test"
    save_runner.context.extras["uniprot_id_resolved"] = "P02699"
    save_runner.context.extras["uniprot_id_source"] = "config"
    save_runner.context.extras['bonds_df'] = pd.DataFrame({
        'chain': ['A'],
        'resi_struct': [1],
        'resn_struct': ['ALA'],
        'residue_key': ['A:1:ALA'],
        'partner_chain': ['A'],
        'partner_resi': [2],
        'partner_resn': ['VAL'],
        'partner_residue_key': ['A:2:VAL'],
        'bond_type': ['hbond'],
        'extras': ['backbone-sidechain'],
        'protein_protein': [True],
    })

    manual_output_dir = tmp_path / 'output'
    save_runner.save_results(output_dir=manual_output_dir)

    # Check that files are created
    features_path = manual_output_dir / f"{pdb_id}_features.csv"
    metadata_path = manual_output_dir / f"{pdb_id}_metadata.csv"
    bonds_path = manual_output_dir / f"{pdb_id}_bonds.csv"
    assert features_path.exists()
    assert metadata_path.exists()
    assert bonds_path.exists()

    run_log_json_path = manual_output_dir / f"{pdb_id}_run_log.json"
    assert run_log_json_path.exists()
    run_log = json.loads(run_log_json_path.read_text())
    assert run_log["membrane_source"] == "pdbtm"
    assert run_log["side_definition"] == "Inside"
    assert run_log["uniprot_id_resolved"] == "P02699"
    assert run_log["uniprot_id_source"] == "config"

    saved_features = pd.read_csv(features_path)
    pd.testing.assert_frame_equal(saved_features, features_df)

    saved_metadata = pd.read_csv(metadata_path)
    assert set(saved_metadata['resi_mut']) == set(residue_table['resi_mut'])
    assert set(saved_metadata['ss_domains']) == set(residue_table['ss_domains'])
    assert set(saved_metadata['ss_group']) == set(residue_table['ss_group'])
    assert set(saved_metadata['pdbtm_region']) == set(residue_table['pdbtm_region'])
    assert set(saved_metadata['pdbtm_region_detailed']) == set(residue_table['pdbtm_region_detailed'])
    assert set(saved_metadata['membrane_side']) == set(residue_table['membrane_side'])
    saved_bonds = pd.read_csv(bonds_path)
    assert len(saved_bonds) == 1
    assert saved_bonds.iloc[0]['bond_type'] == 'hbond'
    assert saved_bonds.iloc[0]['category'] == 'backbone-sidechain'

    # Check that files are created with custom prefix
    custom_prefix = 'testprefix'
    expected_prefix = custom_prefix + '_' + pdb_id
    save_runner.save_results(output_dir=manual_output_dir, output_prefix=custom_prefix)

    features_path = manual_output_dir / f"{expected_prefix}_features.csv"
    metadata_path = manual_output_dir / f"{expected_prefix}_metadata.csv"
    assert features_path.exists()
    assert metadata_path.exists()

    save_runner.context.config.output_dir = None
    with pytest.raises(ValueError, match="output_dir is not set on the Runner configuration"):
        save_runner.save_results(output_dir=None)

    # save_results(output_dir=None) uses context.config.output_dir
    output_dir_in_config = tmp_path / 'config_output'
    save_runner.context.config.output_dir = output_dir_in_config
    save_runner.save_results(output_dir=None)

    features_path = output_dir_in_config / f"{pdb_id}_features.csv"
    metadata_path = output_dir_in_config / f"{pdb_id}_metadata.csv"
    assert features_path.exists()
    assert metadata_path.exists()


def test_runner_raises_when_output_dir_unresolvable(tmp_path):
    residues = ['ALA', 'VAL', 'GLY', 'SER', 'THR']
    mmcif_path = tmp_path / "test_structure.cif"
    _write_mmcif_file(file_path=mmcif_path, pdb_id="TEST", chains={"A": residues})
    with pytest.raises(ValueError, match="Set output_dir"):
        runner.Runner(
            pdb_id='test',
            pdb_path=mmcif_path,
            name='test_no_output_dir',
            membrane_protein=False,
        )


def test_structural_feature_chains_validation(tmp_path):
    """Test that structural_feature_chains validation works correctly in Runner.__post_init__."""
    # Create a structure with multiple chains
    residues = ['ALA', 'VAL', 'GLY', 'SER', 'THR']
    mmcif_path = tmp_path / "test_structure.cif"
    _write_mmcif_file(file_path=mmcif_path, pdb_id="TEST", chains={"A": residues, "B": residues, "C": residues})
    
    # Test 1: Invalid chain ID should raise ValueError
    config_path = tmp_path / 'config_invalid.toml'
    _make_config_file(config_path, pdb_id='test', structural_feature_chains=['Z'])
    
    with pytest.raises(ValueError, match="Specified structural_feature_chains.*not found in structure chains"):
        runner.Runner(
            pdb_id='test',
            pdb_path=mmcif_path,
            name='test_validation',
            config_path=config_path
        )
    
    # Test 2: Empty list should be treated as None (no error)
    config_path_empty = tmp_path / 'config_empty.toml'
    _make_config_file(config_path_empty, pdb_id='test', structural_feature_chains=[])
    
    runner_empty = runner.Runner(
        pdb_id='test',
        pdb_path=mmcif_path,
        name='test_empty',
        config_path=config_path_empty
    )
    assert runner_empty.context.config.structural_feature_chains is None
    assert runner_empty.context.residue_table.chain.unique().tolist() == ['A', 'B', 'C']
    
    # Test 3: Valid chains should work
    config_path_valid = tmp_path / 'config_valid.toml'
    _make_config_file(config_path_valid, pdb_id='test', structural_feature_chains=['A', 'B'])
    
    runner_valid = runner.Runner(
        pdb_id='test',
        pdb_path=mmcif_path,
        name='test_valid',
        config_path=config_path_valid
    )
    assert runner_valid.context.config.structural_feature_chains == ['A', 'B']
    # residue_table should still contain all chains (filtering happens in metrics, not globally)
    assert set(runner_valid.context.residue_table.chain.unique().tolist()) == {'A', 'B', 'C'}


def test_structural_feature_chains_filtering(tmp_path):
    """Test that structural_feature_chains correctly filters structural metrics."""
    # Create a structure with multiple chains
    residues = ['ALA', 'VAL', 'GLY', 'SER', 'THR']
    mmcif_path = tmp_path / "test_structure.cif"
    _write_mmcif_file(file_path=mmcif_path, pdb_id="TEST", chains={"A": residues, "B": residues, "C": residues})
    
    # Test 1: None (default) - should include all chains
    config_path_all = tmp_path / 'config_all.toml'
    _make_config_file(config_path_all, pdb_id='test', structural_feature_chains=None)
    
    runner_all = runner.Runner(
        pdb_id='test',
        pdb_path=mmcif_path,
        name='test_all',
        config_path=config_path_all
    )
    runner_all.features = runner_all.run_metrics(metrics=['sasa'])
    
    # Should have residues from all 3 chains
    result_chains = set(runner_all.features['chain'].unique())
    assert result_chains == {'A', 'B', 'C'}, f"Expected all chains, got {result_chains}"
    assert len(runner_all.features) == len(residues) * 3
    
    # Test 2: Single chain - should only include chain A
    config_path_single = tmp_path / 'config_single.toml'
    _make_config_file(config_path_single, pdb_id='test', structural_feature_chains=['A'])
    
    runner_single = runner.Runner(
        pdb_id='test',
        pdb_path=mmcif_path,
        name='test_single',
        config_path=config_path_single
    )
    runner_single.features = runner_single.run_metrics(metrics=['sasa'])
    
    # Should only have residues from chain A
    result_chains = set(runner_single.features['chain'].unique())
    assert result_chains == {'A'}, f"Expected only chain A, got {result_chains}"
    assert len(runner_single.features) == len(residues)
    
    # Test 3: Multiple chains - should include chains A and B
    config_path_multi = tmp_path / 'config_multi.toml'
    _make_config_file(config_path_multi, pdb_id='test', structural_feature_chains=['A', 'B'])
    
    runner_multi = runner.Runner(
        pdb_id='test',
        pdb_path=mmcif_path,
        name='test_multi',
        config_path=config_path_multi
    )
    runner_multi.features = runner_multi.run_metrics(metrics=['sasa'])
    
    # Should only have residues from chains A and B
    result_chains = set(runner_multi.features['chain'].unique())
    assert result_chains == {'A', 'B'}, f"Expected chains A and B, got {result_chains}"
    assert len(runner_multi.features) == len(residues) * 2



