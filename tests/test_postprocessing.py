# main_catalog_recluster.py
import asyncio
from src.agents.catalog_postprocessor import CatalogRecluster, CatalogReclusterConfig

if __name__ == "__main__":
    cfg = CatalogReclusterConfig(
        topics_dir="data/topics",
        out_dir="data/topics/_super",
        threshold=0.82,      # adjust 0.80–0.86 to control merging
        min_cluster_size=1,
    )
    asyncio.run(CatalogRecluster(cfg).run())
