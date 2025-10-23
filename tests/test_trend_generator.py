# main_trends.py
import os
from src.agents.trend_summary_generator import SuperTrendReporter, TrendReportConfig

if __name__ == "__main__":
    start = "2024-06-01"   
    end   = "2024-06-30"  

    cfg = TrendReportConfig(
        super_dir="data/topics/_super",
        out_dir="output",
        start_date=start,
        end_date=end,
        use_assignments_if_missing=True,
        include_zero_rows=False,
    )
    SuperTrendReporter(cfg).run()
