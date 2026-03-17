"""RDKit chemistry utilities."""
from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, DataStructs, Descriptors, inchi
    RDLogger.DisableLog("rdApp.*")
    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False
    logger.warning("RDKit not available. Chemistry utilities will be limited.")


def validate_smiles(smiles: str) -> bool:
    """Check if a SMILES string is valid."""
    if not HAS_RDKIT:
        return True  # Can't validate without RDKit
    if not smiles or not isinstance(smiles, str):
        return False
    mol = Chem.MolFromSmiles(smiles)
    return mol is not None


def canonicalize_smiles(smiles: str) -> Optional[str]:
    """Canonicalize a SMILES string. Returns None if invalid."""
    if not HAS_RDKIT:
        return smiles
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def smiles_to_inchi(smiles: str) -> Optional[str]:
    """Convert SMILES to InChI."""
    if not HAS_RDKIT:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return inchi.MolToInchi(mol)


def smiles_to_inchi_key(smiles: str) -> Optional[str]:
    """Convert SMILES to InChI Key."""
    if not HAS_RDKIT:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    inchi_str = inchi.MolToInchi(mol)
    if inchi_str is None:
        return None
    return inchi.InchiToInchiKey(inchi_str)


def tanimoto_similarity(smiles1: str, smiles2: str, radius: int = 2, n_bits: int = 2048) -> Optional[float]:
    """Compute Tanimoto similarity between two molecules using Morgan fingerprints."""
    if not HAS_RDKIT:
        return None
    mol1 = Chem.MolFromSmiles(smiles1)
    mol2 = Chem.MolFromSmiles(smiles2)
    if mol1 is None or mol2 is None:
        return None
    fp1 = AllChem.GetMorganFingerprintAsBitVect(mol1, radius, nBits=n_bits)
    fp2 = AllChem.GetMorganFingerprintAsBitVect(mol2, radius, nBits=n_bits)
    return DataStructs.TanimotoSimilarity(fp1, fp2)


def exact_match_inchi(smiles1: str, smiles2: str, remove_stereo: bool = True) -> bool:
    """Check exact match via InChI (optionally ignoring stereochemistry)."""
    if not HAS_RDKIT:
        return smiles1.strip() == smiles2.strip()
    mol1 = Chem.MolFromSmiles(smiles1)
    mol2 = Chem.MolFromSmiles(smiles2)
    if mol1 is None or mol2 is None:
        return False
    if remove_stereo:
        Chem.RemoveStereochemistry(mol1)
        Chem.RemoveStereochemistry(mol2)
    inchi1 = inchi.MolToInchi(mol1)
    inchi2 = inchi.MolToInchi(mol2)
    return inchi1 is not None and inchi1 == inchi2


def molecular_weight(smiles: str) -> Optional[float]:
    """Compute molecular weight from SMILES."""
    if not HAS_RDKIT:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Descriptors.ExactMolWt(mol)


def batch_validate_smiles(smiles_list: list[str]) -> list[bool]:
    """Validate a list of SMILES strings."""
    return [validate_smiles(s) for s in smiles_list]
