import json
import logging
import shutil
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import biotite.structure as struc
import numpy as np
import pandas as pd
import tomli

# Import metric modules for registration side effects.
import topos.metrics.bonds  # noqa: F401
import topos.metrics.sequence  # noqa: F401
import topos.metrics.structure  # noqa: F401
from topos.databases import pdbtm
from topos.databases.sifts import UNIPROT_CONFIG_HINT, UniprotLookupError, resolve_uniprot_accession
from topos.membrane.estimate import estimate_membrane_parameters
from topos.membrane.geometry import InsufficientTransmembraneHelices
from topos.membrane.sides import (
    geometric_side_regions,
    membrane_side_from_side_definition,
    membrane_side_from_tmbed_regions,
    membrane_side_from_tmbed_spans,
)
from topos.membrane.tmbed import TmbedNotAvailable, predict_tm_regions
from topos.membrane.topdb import TopdbSideDefinitionNotFound, fetch_side_definition
from topos.metrics.graph_metrics import calculate_graph_metrics
from topos.metrics.registry import _REGISTRY, metrics_with_tag
from topos.pipeline.context import Config, Context
from topos.pipeline.ligands import calculate_protein_ligand_interactions
from topos.pipeline.neighbors import calculate_neighborhood_features, compute_residue_neighbors
from topos.pipeline.secondary_structure_features import calculate_secondary_structure_features
from topos.pipeline.sequence_alignment import load_mutation_scores, merge_mutation_scores
from topos.pipeline.sequence_window_features import calculate_sequence_window_features
from topos.structure.secondary_structure import (
    define_membrane_secondary_structure,
    define_soluble_secondary_structure,
    get_secondary_structure_annotations,
)
from topos.structure.construct_coverage import build_construct_residue_table
from topos.structure.structure_context import (
    STRUCTURE_FEATURE_KEY_COLS,
    drop_duplicate_residue_keys,
    load_structure,
)

logger = logging.getLogger(__name__)

def _sort_residue_table(residue_table: pd.DataFrame, mutation_chain: Optional[str] = None) -> pd.DataFrame:
    """Sort residue table by chain and alignment position.
    
    If mutation_chain is provided, that chain comes first, followed by other chains alphabetically.
    Within each chain, residues are sorted by align_pos (alignment position).
    
    Parameters
    ----------
    residue_table : pd.DataFrame
        The residue table to sort.
    mutation_chain : Optional[str]
        Chain identifier for mutation data. If provided, this chain will be sorted first.
        
    Returns
    -------
    pd.DataFrame
        Sorted residue table with index reset.
    """
    residue_table = residue_table.copy()
    
    if mutation_chain is not None:
        # Create custom sort key: mutation_data_chain first, then alphabetical
        residue_table['_chain_sort'] = residue_table['chain'].apply(
            lambda c: (0, c) if c == mutation_chain else (1, c)
        )
        residue_table = residue_table.sort_values(
            ['_chain_sort', 'align_pos'], 
            kind='mergesort'
        ).drop(columns=['_chain_sort']).reset_index(drop=True)
    else:
        # No mutation data: sort alphabetically by chain, then by align_pos
        residue_table = residue_table.sort_values(
            ['chain', 'align_pos'], 
            kind='mergesort'
        ).reset_index(drop=True)
    
    return residue_table
@dataclass
class Runner:
    pdb_id: Optional[str] = None
    name: Optional[str] = None
    pdb_path: Optional[Path] = None
    membrane_protein: Optional[bool] = None
    mutation_data_path: Optional[Path] = None
    config_path: Optional[Path|str] = None
    output_dir: Optional[Path] = None

    def __post_init__(self):
        logger.info("Initializing pipeline")

        # Ensure that either pdb_id, pdb_path, or config_path is provided
        if self.pdb_id is None and self.pdb_path is None and self.config_path is None:
            raise ValueError("Either pdb_id, pdb_path, or config_path must be provided.")

        # Ensure that either name or config_path is provided
        if self.name is None and self.config_path is None and self.pdb_id is None and self.pdb_path is None:
            raise ValueError("Either name or config_path must be provided.")

        # Create override dictionary from input parameters
        overrides = {}
        if self.pdb_id is not None:
            overrides['pdb_id'] = self.pdb_id
        if self.pdb_path is not None:
            overrides['pdb_path'] = self.pdb_path
        if self.membrane_protein is not None:
            overrides['membrane_protein'] = self.membrane_protein
        if self.mutation_data_path is not None:
            overrides['mutation_data_path'] = self.mutation_data_path
        if self.name is not None:
            overrides['name'] = self.name
        if self.output_dir is not None:
            overrides['output_dir'] = Path(self.output_dir)

        # Set up config
        if self.config_path is None:
            config = Config()
        else:
            self.config_path = Path(self.config_path)

            # load config from file
            try:
                logger.info("Loading configuration")
                with self.config_path.open("rb") as f:
                    config_dict = tomli.load(f)
                    # convert empty strings to None
                    config_dict = {k: (None if v == "" else v) for k, v in config_dict.items()}
                    config = Config(**config_dict)
            except FileNotFoundError:
                raise FileNotFoundError(f"Configuration file not found at {self.config_path}")
            except tomli.TOMLDecodeError as e:
                raise ValueError(f"Invalid TOML in configuration file {self.config_path}: {e}")

        # merge overrides
        config = self._merge_config(base=config, overrides=overrides)

        # Load structure using load_structure function
        logger.info("Loading structure")
        arr, cif_file = load_structure(
            path=config.pdb_path,
            pdb_id=config.pdb_id,
            uniprot_id=config.uniprot_id,
            altloc_policy=config.altloc_policy
        )

        # Track hydrogen presence before any removal
        self._had_hydrogens: bool = bool(np.any(arr.element == "H"))

        # Remove hydrogens if configured
        if config.remove_hydrogens:
            if self._had_hydrogens:
                logger.info("Removing hydrogen atoms from structure")
            arr = arr[arr.element != "H"]

        # create context object
        logger.info("Creating context object")
        self.context = Context(arr, config=config)

        # Validate structural_feature_chains if specified
        if self.context.config.structural_feature_chains is not None:
            if len(self.context.config.structural_feature_chains) == 0:
                # Empty list treated as None
                self.context.config.structural_feature_chains = None
            else:
                available_chains = self.context.residue_table['chain'].unique()
                invalid_chains = set(self.context.config.structural_feature_chains) - set(available_chains)
                if invalid_chains:
                    raise ValueError(
                        f"Specified structural_feature_chains {sorted(invalid_chains)} not "
                        f"found in structure chains {sorted(available_chains)}"
                    )

        # Set up df with secondary structure info
        mkdssp_path = shutil.which("mkdssp")
        if mkdssp_path is None:
            warnings.warn(
                "mkdssp was not found in PATH; falling back to pydssp secondary structure assignment.",
                UserWarning,
            )
            self.context.extras["ss_backend"] = "pydssp"
        else:
            self.context.extras["ss_backend"] = "mkdssp"
            self.context.extras["mkdssp_path"] = mkdssp_path

        if self.context.extras.get("ss_backend") == "pydssp":
            logger.info(
                "Secondary structure uses pydssp (mkdssp not in PATH); DSSP-tagged metrics will be excluded in run()."
            )

        ss_df = get_secondary_structure_annotations(self.context)

        if self.context.config.membrane_protein:
            self._annotate_membrane_or_estimate(ss_df)
        else:
            self.context.residue_table = define_soluble_secondary_structure(self.context.residue_table, ss_df)

        # Load mutation data if provided
        if self.context.config.mutation_data_path is not None:
            logger.info("Loading mutation data")

            # Construct table is only needed for DMS alignment / coverage QC
            construct_table, construct_source = build_construct_residue_table(
                atom_array=self.context.aa,
                cif_file=cif_file,
            )
            self.context.extras["construct_residue_table"] = construct_table
            self.context.extras["construct_source"] = construct_source
            logger.info(
                "Construct residue source: %s (%s residues)",
                construct_source,
                len(construct_table),
            )

            self.context.extras['mutation_data'] = load_mutation_scores(
                path=self.context.config.mutation_data_path,
                residue_col_name=self.context.config.mutation_residue_col_name,
                residue_idx_name=self.context.config.mutation_residue_idx_name,
                mutation_col_name=self.context.config.mutation_col_name,
                mutation_type_col_name=self.context.config.mutation_type_col_name,
                score_col_name=self.context.config.mutation_score_col_name
            )
  
            if self.context.config.mutation_data_chain not in self.context.residue_table['chain'].unique():
                raise ValueError(f"Specified mutation_data_chain '{self.context.config.mutation_data_chain}' not "
                                 f"found in structure chains {self.context.residue_table['chain'].unique()}")

            self.context.residue_table, self.context.extras['sequence_alignment_merged'] = merge_mutation_scores(
                mutation_scores=self.context.extras['mutation_data'],
                residue_table=self.context.residue_table,
                construct_table=self.context.extras['construct_residue_table'],
                chain=self.context.config.mutation_data_chain,
                alignment_cutoff=self.context.config.alignment_cutoff,
                construct_source=self.context.extras['construct_source'],
            )

            md = self.context.extras["mutation_data"]
            chain = self.context.config.mutation_data_chain
            all_chains = sorted(self.context.residue_table["chain"].unique().tolist())
            n_mutation_residues = md[["resi", "resn"]].drop_duplicates().shape[0]
            structure_residue_cols = ["chain", "resi_struct", "resn_struct"]
            structure_residue_table = self.context.residue_table[structure_residue_cols].drop_duplicates()
            n_chain_residues = int((structure_residue_table["chain"] == chain).sum())
            n_total_residues = structure_residue_table.shape[0]
            align = self.context.extras["sequence_alignment_merged"]
            mut_align = align[align["resn_mut"].notna()]
            n_mut_align = len(mut_align)
            construct_cov = (
                mut_align["coverage_status"].isin(["modeled", "unmodeled"]).mean()
                if n_mut_align
                else 0.0
            )
            # Coordinate coverage: aligned construct residue has coordinates (AA match not required)
            coord_cov = (
                (mut_align["resn_struct"].notna() & mut_align["modeled"].fillna(False).astype(bool)).mean()
                if n_mut_align
                else 0.0
            )
            logger.info(
                "Using chain %s to map the mutation data onto the structures, out of possible chains %s. "
                "The mutation data contains %s total residues, and the selected chain represents %s out of %s "
                "total residues in the structure. Construct source=%s; construct coverage=%.2f%%; "
                "coordinate coverage=%.2f%%.",
                chain,
                all_chains,
                n_mutation_residues,
                n_chain_residues,
                n_total_residues,
                self.context.extras["construct_source"],
                construct_cov * 100,
                coord_cov * 100,
            )
            self.context.extras["construct_coverage"] = float(construct_cov)
            self.context.extras["coordinate_coverage"] = float(coord_cov)

            # Sort residue table with mutation_data_chain first
            self.context.residue_table = _sort_residue_table(
                self.context.residue_table,
                mutation_chain=self.context.config.mutation_data_chain
            )
        # Otherwise create mutation columns from structure data
        else:
            self.context.extras['sequence_alignment_merged'] = None
            self.context.residue_table.rename(columns={'resn': 'resn_struct', 'resi': 'resi_struct'}, inplace=True)
            self.context.residue_table['resn_mut'] = self.context.residue_table['resn_struct']
            self.context.residue_table['resi_mut'] = self.context.residue_table['resi_struct']
            self.context.residue_table['mut_info'] = True
            self.context.residue_table['struct_info'] = True
            self.context.residue_table['modeled'] = True
            self.context.residue_table['coverage_status'] = 'modeled'
            
            # Add align_pos for consistency (sequential across all chains since no alignment is performed)
            # This ensures all code paths have align_pos, even though it doesn't represent an alignment position
            self.context.residue_table['align_pos'] = range(len(self.context.residue_table))
            
            # Sort residue table alphabetically by chain
            self.context.residue_table = _sort_residue_table(
                self.context.residue_table,
                mutation_chain=None
            )

        self._resolve_effective_output_dir()
        self._log_configuration_snapshot()

    def _apply_membrane_annotation(self, regions_df, tmatrix, ss_df) -> None:
        """Attach TM regions, transform coords into the membrane frame, define membrane SS."""
        self.context.residue_table = pdbtm.add_pdbtm_regions(
            residue_table=self.context.residue_table,
            pdbtm_regions=regions_df,
        )
        self.context.array.coord = pdbtm.transform_coordinates(self.context.array.coord, tmatrix)
        self.context.aa = self.context.array[struc.filter_amino_acids(self.context.array)]
        self.context.residue_table = define_membrane_secondary_structure(
            self.context.residue_table, ss_df
        )

    def _resolve_uniprot_for_membrane_sides(self) -> str | None:
        """Config uniprot_id or SIFTS; warn with fix hint on failure."""
        chains = self.context.config.structural_feature_chains or None
        try:
            accession, source = resolve_uniprot_accession(
                pdb_id=self.context.config.pdb_id,
                config_uniprot_id=self.context.config.uniprot_id,
                chains=chains,
            )
            self.context.extras["uniprot_id_resolved"] = accession
            self.context.extras["uniprot_id_source"] = source
            return accession
        except UniprotLookupError as e:
            warnings.warn(
                f"Could not resolve UniProt accession for absolute membrane_side labeling: "
                f"{e.reason}. Absolute membrane_side labels via TOPDB were skipped; "
                f"geometric PDBTM side1/side2 annotation is still applied. "
                f"{UNIPROT_CONFIG_HINT}",
                UserWarning,
            )
            self.context.extras["uniprot_id_resolved"] = None
            self.context.extras["uniprot_id_source"] = None
            return None

    def _assign_membrane_side_from_topdb(self) -> None:
        """Stamp absolute Inside/Outside from TOPDB SideDefinition when possible."""
        residue_table = self.context.residue_table.copy()
        residue_table["membrane_side"] = pd.NA

        accession = self._resolve_uniprot_for_membrane_sides()
        pdb_id = self.context.config.pdb_id
        if accession is None or pdb_id is None:
            self._store_geometric_sides_only(residue_table)
            return

        try:
            side_def = fetch_side_definition(accession, pdb_id)
        except TopdbSideDefinitionNotFound as e:
            if self._fill_membrane_side_from_tmbed(residue_table):
                warnings.warn(
                    f"TOPDB SideDefinition unavailable for UniProt {accession} / PDB {pdb_id}: "
                    f"{e}. membrane_side on PDBTM side1/side2 residues was filled from TMbed "
                    "inside/outside labels. Transmembrane labels stay the PDBTM embedded "
                    "residues. pdbtm_region is unchanged.",
                    UserWarning,
                )
                return
            warnings.warn(
                f"TOPDB SideDefinition unavailable for UniProt {accession} / PDB {pdb_id}: "
                f"{e}. Absolute membrane_side labels were skipped; geometric PDBTM "
                f"side1/side2 annotation is still applied. {UNIPROT_CONFIG_HINT}",
                UserWarning,
            )
            self._store_geometric_sides_only(residue_table)
            return

        residue_table["membrane_side"] = membrane_side_from_side_definition(
            residue_table, side_def.side1
        )
        self.context.residue_table = residue_table
        self.context.extras["side_definition"] = side_def.side1
        self.context.extras["side_definition_note"] = side_def.note
        self.context.extras["membrane_side_source"] = "topdb"

    def _embedded_residue_mask(self, residue_table: pd.DataFrame) -> pd.Series:
        return residue_table["pdbtm_region"].isin(
            {"transmembrane_helix", "transmembrane_beta_strand", "transmembrane_coil"}
        )

    def _store_geometric_sides_only(self, residue_table: pd.DataFrame) -> None:
        """Keep PDBTM geometry and label only embedded residues as transmembrane."""
        residue_table.loc[
            self._embedded_residue_mask(residue_table), "membrane_side"
        ] = "transmembrane"
        self.context.residue_table = residue_table
        self.context.extras["side_definition"] = None
        self.context.extras["side_definition_note"] = None
        self.context.extras["membrane_side_source"] = None

    def _fill_membrane_side_from_tmbed(self, residue_table: pd.DataFrame) -> bool:
        """Label existing PDBTM sides from TMbed inside/outside spans.

        Embedded residues are marked transmembrane from PDBTM before the overlay.
        TMbed does not add transmembrane labels or change those residues.
        Returns False when estimation is off or TMbed does not return labels.
        A missing TMbed install does not stop a run that already has PDBTM geometry.
        """
        if not self.context.config.estimate_membrane_protein_parameters:
            return False

        chains = self.context.config.structural_feature_chains or None
        try:
            regions = predict_tm_regions(residue_table, chains=chains)
        except (TmbedNotAvailable, RuntimeError, ValueError) as e:
            warnings.warn(
                f"TMbed side labels were not applied after a missing TOPDB SideDefinition ({e}).",
                UserWarning,
            )
            return False

        # PDBTM already decided which residues are embedded. TMbed only names side1/side2.
        residue_table.loc[
            self._embedded_residue_mask(residue_table), "membrane_side"
        ] = "transmembrane"
        residue_table["membrane_side"] = membrane_side_from_tmbed_spans(
            residue_table,
            regions,
            base=residue_table["membrane_side"],
        )
        self.context.residue_table = residue_table
        self.context.extras["side_definition"] = None
        self.context.extras["side_definition_note"] = None
        self.context.extras["membrane_side_source"] = "tmbed"
        return True

    def _assign_membrane_side_from_tmbed(self) -> None:
        """Stamp absolute sides from estimate-path side1/side2 region labels."""
        residue_table = self.context.residue_table.copy()
        residue_table["membrane_side"] = membrane_side_from_tmbed_regions(residue_table)
        self.context.residue_table = residue_table
        self.context.extras["side_definition"] = None
        self.context.extras["side_definition_note"] = None
        self.context.extras["membrane_side_source"] = "tmbed"

    def _skip_membrane_features(self, ss_df, reason: str) -> None:
        """Fall back to soluble SS and disable membrane-tagged metrics in run()."""
        warnings.warn(reason, UserWarning)
        self.context.config.membrane_protein = False
        self.context.residue_table = define_soluble_secondary_structure(
            self.context.residue_table, ss_df
        )

    def _estimate_membrane_annotation(self, ss_df) -> None:
        """TMbed + helix-axis fallback when PDBTM is unavailable."""
        if not self.context.config.estimate_membrane_protein_parameters:
            self._skip_membrane_features(
                ss_df,
                "PDBTM annotation unavailable and estimate_membrane_protein_parameters=False; "
                "continuing with soluble secondary-structure assignment. Membrane-tagged "
                "metrics will be excluded in run().",
            )
            return

        warnings.warn(
            "PDBTM annotation unavailable; estimating membrane parameters via TMbed "
            "and helix-axis geometry.",
            UserWarning,
        )
        try:
            regions_df, tmatrix = estimate_membrane_parameters(self.context)
            # TMbed reports inside/outside. Store those spans as side1/side2 so
            # the region columns match the PDBTM path. membrane_side keeps the
            # absolute labels, with side1 as Inside.
            regions_df = geometric_side_regions(regions_df)
            self.context.extras["membrane_source"] = "tmbed_estimate"
            self._apply_membrane_annotation(regions_df, tmatrix, ss_df)
            self._assign_membrane_side_from_tmbed()
        except TmbedNotAvailable as e:
            raise RuntimeError(
                f"{e} Set estimate_membrane_protein_parameters=False to continue without "
                "membrane features, or install TMbed and ensure the `tmbed` CLI is on PATH "
                "(see README: Optional TMbed for membrane-parameter estimation)."
            ) from e
        except (InsufficientTransmembraneHelices, RuntimeError, ValueError) as e:
            self._skip_membrane_features(
                ss_df,
                f"Membrane parameter estimation failed ({e}); continuing with soluble "
                "secondary-structure assignment. Membrane-tagged metrics will be excluded "
                "in run().",
            )

    def _annotate_membrane_or_estimate(self, ss_df) -> None:
        """PDBTM when available; otherwise optional TMbed/geometry estimate."""
        pdb_id = self.context.config.pdb_id
        if pdb_id is not None:
            try:
                logger.info("Fetching PDBTM annotation")
                regions_df, tmatrix = pdbtm.fetch_pdbtm_annotation(pdb_id)
                self.context.extras["membrane_source"] = "pdbtm"
                self._apply_membrane_annotation(regions_df, tmatrix, ss_df)
                self._assign_membrane_side_from_topdb()
                return
            except pdbtm.PdbtmEntryNotFound:
                pass
            except RuntimeError as e:
                raise RuntimeError(
                    f"Failed to fetch PDBTM annotation for {pdb_id}: {e}. "
                    "Rerun with membrane_protein=False to calculate soluble secondary "
                    "structure, or fix the PDBTM connectivity issue."
                ) from e

        self._estimate_membrane_annotation(ss_df)

    def _merge_config(self, base: Config, overrides: Dict[str, Any]) -> Config:
        """Merge configuration overrides with base configuration.

        Parameters
        ----------
        base : Config
            Base configuration loaded from config file.
        overrides : Dict[str, Any]
            Dictionary of override values from Runner initialization.

        Returns
        -------
        Config
            New Config object with overrides applied to base configuration.

        Warnings
        --------
        Issues a warning if unknown configuration keys are provided in overrides. """

        # only keep known fields
        valid = list(Config.model_fields.keys())
        filtered = {k: v for k, v in overrides.items() if k in valid}
        unknown = set(overrides.keys()) - set(filtered.keys())
        if unknown:
            warnings.warn(f"Unknown arguments ignored: {unknown}")

        # construct new Config with overrides
        base_dict = base.model_dump()
        base_dict.update(filtered)

        if base_dict.get('name') is None:
            if base_dict.get('pdb_id') is not None:
                # Use pdb_id as a sensible default name when not provided
                base_dict['name'] = base_dict['pdb_id']
            elif base_dict.get('pdb_path') is not None:
                # Fall back to the structure filename stem
                base_dict['name'] = Path(base_dict['pdb_path']).stem
            elif base_dict.get('uniprot_id') is not None:
                # Fall back to the UniProt accession for AlphaFold-derived structures
                base_dict['name'] = base_dict['uniprot_id']
            else:
                raise ValueError(
                    "'name' must be provided either in config file or directly to Runner."
                )
        if (
            base_dict.get('pdb_id') is None
            and base_dict.get('pdb_path') is None
            and base_dict.get('uniprot_id') is None
        ):
            raise ValueError(
                "Either 'pdb_id', 'pdb_path', or 'uniprot_id' must be provided "
                "(in config file or directly to Runner)."
            )

        return Config(**base_dict)

    def _resolve_effective_output_dir(self) -> None:
        """Set context.config.output_dir from config, config_path.parent, or raise."""
        cfg = self.context.config
        if cfg.output_dir is not None:
            cfg.output_dir = Path(cfg.output_dir).resolve()
            return
        if self.config_path is not None:
            cfg.output_dir = Path(self.config_path).parent.resolve()
            return
        raise ValueError(
            "Set output_dir in the configuration, pass output_dir=... to Runner, "
            "or provide config_path so output_dir defaults to the config file's directory."
        )

    def _log_configuration_snapshot(self) -> None:
        """Single INFO summary of structure source, key options, and chain/mutation settings."""
        cfg = self.context.config
        if cfg.pdb_path is not None:
            structure_src = f"file:{cfg.pdb_path}"
        elif cfg.pdb_id is not None:
            structure_src = f"RCSB:{cfg.pdb_id}"
        elif cfg.uniprot_id is not None:
            structure_src = f"AlphaFold:{cfg.uniprot_id}"
        else:
            structure_src = "unknown"
        chains = sorted(self.context.residue_table["chain"].unique().tolist())
        sfc = cfg.structural_feature_chains
        sfc_repr = "all" if sfc is None else str(sfc)
        logger.info(
            "Pipeline configuration: output_dir=%s; structure_source=%s; altloc_policy=%s; remove_hydrogens=%s; "
            "membrane_protein=%s; ss_backend=%s; chains_in_structure=%s; structural_feature_chains=%s; "
            "mutation_data_loaded=%s; mutation_data_chain=%s",
            cfg.output_dir,
            structure_src,
            cfg.altloc_policy,
            cfg.remove_hydrogens,
            cfg.membrane_protein,
            self.context.extras.get("ss_backend"),
            chains,
            sfc_repr,
            cfg.mutation_data_path is not None,
            cfg.mutation_data_chain,
        )

    def _merge_features(self, dfs: List[pd.DataFrame], mutations) -> pd.DataFrame:
        """Merge feature DataFrames on chain and appropriate resi/resn/resm columns.

        Parameters
        ----------
        dfs : List[pd.DataFrame]
            List of DataFrames to merge.

        mutations : bool
            Whether mutation-level data is included (i.e., resm column present).

        Returns
        -------
        pd.DataFrame
            Merged DataFrame.
        """
        # Get all unique rows to merge on

        potential_cols = [
            'chain',
            'resi_struct',
            'resn_struct',
            'resi_mut',
            'resn_mut',
            'type',
            'ss_group',
            'ss_domains',
            'ss_category',
            'align_pos',
            'struct_info',
        ]
        keep_cols = [col for col in potential_cols if col in self.context.residue_table.columns]

        # Add mutation columns if mutations are present
        keep_cols += ['resm'] if mutations else []

        # Scaffold rows are one-per-resm when mutations are present; include resm so
        # ordinary DMS expansions are not reported as insertion-code collisions.
        scaffold_key_cols = [c for c in STRUCTURE_FEATURE_KEY_COLS if c in keep_cols]
        if "resm" in keep_cols:
            scaffold_key_cols.append("resm")
        merged_df = drop_duplicate_residue_keys(
            self.context.residue_table[keep_cols],
            scaffold_key_cols,
            context="_merge_features residue_table scaffold",
        )

        # Filter merged_df to only include structural_feature_chains if specified
        # This ensures the final output only contains the specified chains, even though
        # residue_table itself is not filtered (filtering happens in individual metrics)
        if self.context.config.structural_feature_chains is not None:
            merged_df = merged_df[
                merged_df['chain'].isin(self.context.config.structural_feature_chains)
            ].reset_index(drop=True)

        for i, df in enumerate(dfs):
            # Determine merge columns based on what's available in the df
            merge_cols = ['chain']

            # Check if this is a sequence-based or structure-based metric
            if 'resi_mut' in df.columns:
                merge_cols.extend(['resi_mut', 'resn_mut'])
                if 'resm' in df.columns:
                    merge_cols.append('resm')
            elif 'resi_struct' in df.columns:
                merge_cols.extend(['resi_struct', 'resn_struct'])

            df = drop_duplicate_residue_keys(
                df,
                merge_cols,
                context=f"_merge_features metric frame {i}",
            )
            merged_df = pd.merge(merged_df, df, on=merge_cols, how='left')

        # Sort using the same logic as residue_table
        mutation_chain = self.context.config.mutation_data_chain if mutations else None
        merged_df = _sort_residue_table(merged_df, mutation_chain=mutation_chain)

        # Drop align_pos before returning (it's just for internal sorting)
        merged_df = merged_df.drop(columns=['align_pos'])

        return merged_df


    def run_metrics(self, metrics: List[str], mutations: bool = False) -> pd.DataFrame:
        """Compute specified metrics and return as a merged DataFrame.

        Parameters
        ----------
        metrics : Optional[List[str]] = None
            List of metric names to compute.
        mutations : bool
            Whether to include mutation-level data.
            
        Returns
        -------
        pd.DataFrame
            Merged DataFrame of all metrics.
        """
        
        result_frames = []
        sequence_metric_columns: list[str] = []
        
        for m in metrics:
            meta, func = _REGISTRY[m]

            logger.info(f"Calculating metric: {m}")
            df = func(self.context)
            if "sequence" in meta.tags:
                sequence_metric_columns.extend(
                    column
                    for column in df.columns
                    if column not in {"chain", "resi_struct", "resn_struct", "resi_mut", "resn_mut", "resm"}
                )

            result_frames.append(df)
        
        # merge features
        logger.info("Merging features")
        features = self._merge_features(result_frames, mutations=mutations)
        features['name'] = self.context.config.name
        self._sequence_metric_columns = list(dict.fromkeys(sequence_metric_columns))
        return features
    
    
    def run(self, metrics: Optional[List[str]] = None) -> None:
        """Compute features for the pipeline.

        Parameters
        ----------
        metrics : Optional[List[str]] = None
            List of metric names to compute.
        """

        # Run metrics
        if metrics is None:
            metrics = list(_REGISTRY.keys())

        # Configure metrics based on presence of mutation data
        mutations = self.context.config.mutation_data_path is not None
        if not mutations:
            seq_tagged = set(metrics_with_tag("sequence"))
            removed_seq = sorted(m for m in metrics if m in seq_tagged)
            metrics = [m for m in metrics if m not in seq_tagged]
            if removed_seq:
                logger.info(
                    "Skipping sequence-tagged metrics (no mutation data): %s",
                    ", ".join(removed_seq),
                )
        if self.context.extras.get("ss_backend") != "mkdssp":
            dssp_tagged = set(metrics_with_tag("dssp"))
            before = set(metrics)
            metrics = [m for m in metrics if m not in dssp_tagged]
            removed_dssp = sorted(before - set(metrics))
            if removed_dssp:
                logger.info(
                    "Skipping DSSP-tagged metrics (ss_backend=%s): %s",
                    self.context.extras.get("ss_backend"),
                    ", ".join(removed_dssp),
                )
        if not self.context.config.membrane_protein:
            membrane_tagged = set(metrics_with_tag("membrane"))
            before = set(metrics)
            metrics = [m for m in metrics if m not in membrane_tagged]
            removed_membrane = sorted(before - set(metrics))
            if removed_membrane:
                logger.info(
                    "Skipping membrane-tagged metrics (membrane_protein=%s): %s",
                    self.context.config.membrane_protein,
                    ", ".join(removed_membrane),
                )

        # Track which metrics were run for log output
        self._metrics_run: List[str] = list(metrics)

        # Run metrics
        self.features = self.run_metrics(metrics=metrics, mutations=mutations)
        sequence_window_features = calculate_sequence_window_features(
            self.context,
            self.features,
            seq_metric_columns=getattr(self, "_sequence_metric_columns", []),
            window_size=5,
        )
        if not sequence_window_features.empty:
            self.features = pd.merge(
                self.features,
                sequence_window_features,
                on=["chain", "resi_mut", "resn_mut"],
                how="left",
                validate="many_to_one",
            )

        merge_cols = ['chain', 'resi_struct', 'resn_struct']

        # Run secondary structure metrics
        secondary_structure_features = calculate_secondary_structure_features(
            self.context,
            self.features,
        )
        self.features = pd.merge(
            self.features,
            secondary_structure_features,
            on=merge_cols,
            how='left',
            validate='many_to_one',
        )

        # Run neighborhood metrics using the configured shared averaging list.
        self.run_neighborhood(cutoff=5)

        # Run ligand interactions
        protein_ligand_interactions = calculate_protein_ligand_interactions(self.context, self.context.extras['bonds_df'])
        self.features = pd.merge(
            self.features,
            protein_ligand_interactions,
            on=merge_cols,
            how='left',
            validate='many_to_one',
        )

        # Run graph metrics
        bond_types = ['all', 'vdw_contact', 'hbond']
        for bond_type in bond_types:
            if bond_type == 'all':
                bonds_df = self.context.extras['bonds_df']
            else:
                bonds_df = self.context.extras['bonds_df'][self.context.extras['bonds_df']['bond_type'] == bond_type]
            if len(bonds_df) == 0:
                logger.info(
                    "Skipping graph metrics for bond_type=%s: no bonds in filtered set.",
                    bond_type,
                )
                continue
            bonds_df = bonds_df.loc[bonds_df.protein_protein, :]
            graph_metrics = calculate_graph_metrics(bonds_df, self.context.residue_table)

            graph_metric_columns = [c for c in graph_metrics.columns if c.startswith('graph_')]
            graph_metrics.rename(columns={c: f'graph_{bond_type}_{c}' for c in graph_metric_columns}, inplace=True)
            self.features = pd.merge(
                self.features,
                graph_metrics,
                on=merge_cols,
                how='left',
                validate='many_to_one',
            )

        cfg = self.context.config
        rt = self.context.residue_table
        all_chains = sorted(rt["chain"].unique().tolist())
        if cfg.structural_feature_chains is not None:
            unique_residues = rt[merge_cols].drop_duplicates()
            n_total = unique_residues.shape[0]
            n_kept = unique_residues[
                unique_residues["chain"].isin(cfg.structural_feature_chains)
            ].shape[0]
            n_filtered = n_total - n_kept
            logger.info(
                "Structural analysis will be limited to the following structural_data_chains: %s. "
                "Available structural chains: %s. This will result in %s out of %s total residues being filtered "
                "out of the analysis.",
                cfg.structural_feature_chains,
                all_chains,
                n_filtered,
                n_total,
            )

    def run_neighborhood(
        self,
        cutoff: float,
    ) -> None:
        """Compute neighborhood metrics and merge into self.features.

        Requires run() to have been called (self.features exists). Computes
        residue neighbors within cutoff (Angstroms), runs neighborhood metric
        functions, aggregates their outputs, and merges into self.features.

        Parameters
        ----------
        cutoff : float
            Distance cutoff in Angstroms for neighbor definition (heavy atoms).
        """
        if not hasattr(self, "features"):
            raise ValueError("No features to extend. Please call run() first.")
        # TODO: once we have a single source of truth for residue neighbors, this can be calculated earlier, 
        # and this function can instead be a simple calculate_neighborhood_features call that is imported from neighbors.py
        compute_residue_neighbors(self.context, cutoff=cutoff)
        neighborhood_df = calculate_neighborhood_features(self.context, self.features)
        merge_cols = ["chain", "resi_struct", "resn_struct"]
        
        self.features = pd.merge(
            self.features, neighborhood_df, on=merge_cols, how="left", validate="many_to_one"
        )


    def save_results(self, output_dir: Optional[Path] = None, output_prefix: Optional[str] = None) -> None:
        """Save results to CSV files.

        Parameters
        ----------
        output_dir : Optional[Path] = None
            Directory to save output files. If not provided, uses ``context.config.output_dir``
            (set during Runner initialization).
        output_prefix : Optional[str] = None
            Prefix for output file names.
        """
        if not hasattr(self, 'features'):
            raise ValueError("No features to save. Please call run() first.")

        if output_dir is None:
            output_dir = self.context.config.output_dir
        if output_dir is None:
            raise ValueError("output_dir is not set on the Runner configuration.")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        identifier = self.context.config.pdb_id or self.context.config.name
        if output_prefix is not None:
            prefix = output_prefix + "_" + identifier
        else:
            prefix = identifier

        # Save features
        logger.info("Saving results")
        merged_path = output_dir / f"{prefix}_features.csv"
        self.features.to_csv(merged_path, index=False)

        # Save metadata from residue table
        metadata_cols = (['chain', 'resi_struct', 'resn_struct', 'resi_mut', 'resn_mut', 'struct_info', 'mut_info',
                          'modeled', 'coverage_status', 'ss_domains', 'ss_category', 'ss_group',
                          'pdbtm_region', 'pdbtm_region_detailed', 'membrane_side'] +
                         (['resm'] if self.context.config.mutation_data_path is not None else []))
        metadata_cols = [c for c in metadata_cols if c in self.context.residue_table.columns]

        output_df = self.context.residue_table[metadata_cols].drop_duplicates().reset_index(drop=True)
        metadata_path = output_dir / f"{prefix}_metadata.csv"
        output_df.to_csv(metadata_path, index=False)

        # Save bonds (one row per unique pair)
        if 'bonds_df' in self.context.extras and len(self.context.extras['bonds_df']) > 0:
            bonds = self.context.extras['bonds_df'].copy()
            bonds['category'] = np.where(bonds['bond_type'] == 'hbond', bonds['extras'], '')
            bonds['geometry'] = np.where(bonds['bond_type'] == 'pi_stacking', bonds['extras'], '')
            bonds['role'] = np.where(bonds['bond_type'] == 'cation_pi', bonds['extras'], '')
            bonds = bonds.drop(columns=['extras'])
            bonds = bonds[bonds['residue_key'] <= bonds['partner_residue_key']].reset_index(drop=True)
            bonds_path = output_dir / f"{prefix}_bonds.csv"
            bonds.to_csv(bonds_path, index=False)
            logger.info(f"Saved {len(bonds)} bond rows to {bonds_path}")
        log_path = output_dir / f"{prefix}_run_log.json"
        self._save_run_log(log_path, merged_path, metadata_path)


    def _save_run_log(self, log_path: Path, features_path: Path, metadata_path: Path) -> None:
        log = {
            "run_date": datetime.now().isoformat(),
            "config": self.context.config.model_dump(mode="json"),
            "chains": sorted(self.context.residue_table['chain'].unique().tolist()),
            "n_residues": int(self.context.residue_table['resi_struct'].nunique()),
            "had_hydrogens": self._had_hydrogens,
            "construct_source": self.context.extras.get("construct_source"),
            "construct_coverage": self.context.extras.get("construct_coverage"),
            "coordinate_coverage": self.context.extras.get("coordinate_coverage"),
            "membrane_source": self.context.extras.get("membrane_source"),
            "membrane_side_source": self.context.extras.get("membrane_side_source"),
            "side_definition": self.context.extras.get("side_definition"),
            "side_definition_note": self.context.extras.get("side_definition_note"),
            "uniprot_id_resolved": self.context.extras.get("uniprot_id_resolved"),
            "uniprot_id_source": self.context.extras.get("uniprot_id_source"),
            "metrics_run": getattr(self, '_metrics_run', []),
            "feature_rows": len(self.features) if hasattr(self, 'features') else 0,
            "feature_columns": len(self.features.columns) if hasattr(self, 'features') else 0,
            "output_files": {
                "features": str(features_path),
                "metadata": str(metadata_path),
            },
        }
        log_path.write_text(json.dumps(log, indent=2, default=str))
