"""
data_processing — Phase 1 Data Pipeline

Modules:
    data_pipeline   Download, clean, and MP-denoise Nifty 50 log returns.
                    Produces clean_*.csv files in data/processed/.
    rmt_filter      Marchenko-Pastur random matrix theory denoising.
    pmfg_graph      Planar Maximally Filtered Graph construction via
                    greedy planarity (produces exactly 3(N-2) edges).
"""

from src.data_processing.rmt_filter import empirical_correlation, mp_denoise
from src.data_processing.pmfg_graph import build_pmfg
