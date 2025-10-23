"""
PulseGen Assignment - Main Pipeline Orchestrator

This script orchestrates the end-to-end pipeline:
1. DataCollectorAgent: Fetch raw reviews from AppFollow API
2. ContextSimplifierAgent: Normalize reviews into clustering-friendly contexts using LLM
3. TopicPipeline: Discover, merge, and assign topics using embeddings + agent framework
4. CatalogPostprocessor: Recluster topics into super topics for better analysis
5. TrendSummaryGenerator: Generate trend reports and visualizations from super topics

Usage:
    # Run full pipeline for a date range (all stages)
    python -m src.main --start-date 2024-06-01 --end-date 2024-06-30
    
    # Run specific stages only
    python -m src.main --stage collect --start-date 2024-06-01 --end-date 2024-06-07
    python -m src.main --stage simplify --start-date 2024-06-01 --end-date 2024-06-07
    python -m src.main --stage topics --day 2024-06-01
    python -m src.main --stage postprocess --threshold 0.82
    python -m src.main --stage trends --start-date 2024-06-01 --end-date 2024-06-30
    
    # Run for yesterday (default)
    python -m src.main
"""

import os
import sys
import argparse
import asyncio
import datetime as dt
import random
from typing import Optional
from dotenv import load_dotenv

from src.agents.data_collector import DataCollectorAgent
from src.agents.context_simplifier import ContextSimplifierAgent, SimplifierConfig
from src.agents.topic_agent import TopicPipeline, TopicConfig
from src.agents.catalog_postprocessor import CatalogRecluster, CatalogReclusterConfig
from src.agents.trend_summary_generator import SuperTrendReporter, TrendReportConfig

load_dotenv()


class PipelineOrchestrator:
    """Orchestrates the full pipeline: collect -> simplify -> topics"""
    
    def __init__(
        self,
        api_token: Optional[str] = None,
        ext_id: Optional[str] = None,
        store: str = "gp",
        raw_dir: str = "data/raw",
        processed_dir: str = "data/processed",
        topics_dir: str = "data/topics",
    ):
        self.api_token = api_token or os.getenv("APPFOLLOW_API_TOKEN")
        self.ext_id = ext_id or os.getenv("APP_EXT_ID")
        
        if not self.api_token:
            raise ValueError(
                "APPFOLLOW_API_TOKEN not found. "
                "Please set it in .env or pass as argument."
            )
        if not self.ext_id:
            raise ValueError(
                "APP_EXT_ID not found. "
                "Please set it in .env or pass as argument."
            )
        
        self.store = store
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        self.topics_dir = topics_dir
        
        os.makedirs(raw_dir, exist_ok=True)
        os.makedirs(processed_dir, exist_ok=True)
        os.makedirs(topics_dir, exist_ok=True)
    
    def collect_data(self, start_date: str, end_date: Optional[str] = None):
        """Stage 1: Collect raw reviews from AppFollow API"""
        print("\n" + "="*60)
        print("STAGE 1: DATA COLLECTION")
        print("="*60)
        
        collector = DataCollectorAgent(
            api_token=self.api_token,
            ext_id=self.ext_id,
            store=self.store,
            out_dir=self.raw_dir,
            per_page=100,
            max_retries=3,
            sleep_between_pages=0.2,
        )
        
        print(f"Collecting reviews from {start_date} to {end_date or 'today'}")
        print(f"App: {self.ext_id}, Store: {self.store}")
        
        collector.collect_range(start_date, end_date)
        
        print(f"[✓] Data collection completed. Files saved to: {self.raw_dir}")
    
    async def simplify_contexts(self, start_date: str, end_date: Optional[str] = None):
        """Stage 2: Normalize reviews using LLM"""
        print("\n" + "="*60)
        print("STAGE 2: CONTEXT SIMPLIFICATION")
        print("="*60)
        
        config = SimplifierConfig(
            raw_dir=self.raw_dir,
            out_dir=self.processed_dir,
            batch_size=50,
            max_retries=3,
            sleep_between_calls=random.uniform(0.0, 1.0),
            jsonl_only=True,
        )
        
        simplifier = ContextSimplifierAgent(config)
        
        print(f"Processing reviews from {start_date} to {end_date or 'today'}")
        print(f"Model: {config.model}, Batch size: {config.batch_size}")
        
        await simplifier.process_range(start_date, end_date)
        
        print(f"[✓] Context simplification completed. Files saved to: {self.processed_dir}")
    
    async def analyze_topics(self, day: str):
        """Stage 3: Topic discovery and assignment"""
        print("\n" + "="*60)
        print("STAGE 3: TOPIC ANALYSIS")
        print("="*60)
        
        config = TopicConfig(
            context_dir=self.processed_dir,
            out_dir=self.topics_dir,
            batch_size=120,
            assign_threshold=0.62,
            merge_threshold=0.78,
            use_llm_merge=True,
            min_topic_size=3,
        )
        
        pipeline = TopicPipeline(config)
        
        print(f"Analyzing topics for {day}")
        print(f"Assignment threshold: {config.assign_threshold}, Merge threshold: {config.merge_threshold}")
        
        topics_path, assign_path, summary_path = await pipeline.run_for_day(day)
        
        print(f"[✓] Topic analysis completed:")
        print(f"    Topics: {topics_path}")
        print(f"    Assignments: {assign_path}")
        print(f"    Summary: {summary_path}")
        
        return topics_path, assign_path, summary_path
    
    async def postprocess_catalog(
        self,
        threshold: float = 0.82,
        min_cluster_size: int = 1,
    ):
        """Stage 4: Recluster topics into super topics"""
        print("\n" + "="*60)
        print("STAGE 4: CATALOG POST-PROCESSING")
        print("="*60)
        
        config = CatalogReclusterConfig(
            topics_dir=self.topics_dir,
            out_dir=os.path.join(self.topics_dir, "_super"),
            threshold=threshold,
            min_cluster_size=min_cluster_size,
        )
        
        reclustered = CatalogRecluster(config)
        
        print(f"Reclustering global catalog with threshold: {threshold}")
        print(f"Minimum cluster size: {min_cluster_size}")
        
        path_super, path_map, out_dir = await reclustered.run()
        
        print(f"[✓] Catalog post-processing completed:")
        print(f"    Super topics: {path_super}")
        print(f"    Mapping: {path_map}")
        print(f"    Rewritten daily files: {out_dir}")
        
        return path_super, path_map, out_dir
    
    def generate_trends(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        include_zero_rows: bool = False,
    ):
        """Stage 5: Generate trend reports from super topics"""
        print("\n" + "="*60)
        print("STAGE 5: TREND REPORT GENERATION")
        print("="*60)
        
        config = TrendReportConfig(
            super_dir=os.path.join(self.topics_dir, "_super"),
            out_dir="output",
            start_date=start_date,
            end_date=end_date,
            use_assignments_if_missing=True,
            include_zero_rows=include_zero_rows,
        )
        
        reporter = SuperTrendReporter(config)
        
        print(f"Generating trends from {start_date or 'earliest'} to {end_date or 'latest'}")
        
        csv_path, json_path, topline_path = reporter.run()
        
        print(f"[✓] Trend generation completed:")
        print(f"    Matrix CSV: {csv_path}")
        print(f"    Matrix JSON: {json_path}")
        print(f"    Topline: {topline_path}")
        
        return csv_path, json_path, topline_path
    
    async def run_full_pipeline(
        self,
        start_date: str,
        end_date: Optional[str] = None,
        skip_collection: bool = False,
        run_postprocess: bool = True,
        run_trends: bool = True,
        threshold: float = 0.82,
        include_zero_rows: bool = False,
    ):
        """Run the complete pipeline for a date range"""
        print("\n" + "="*60)
        print("PULSEGEN PIPELINE - FULL RUN")
        print("="*60)
        print(f"Date range: {start_date} to {end_date or 'today'}")
        print(f"App: {self.ext_id}")
        
        # Stage 1: Collect (optional skip if data already exists)
        if not skip_collection:
            self.collect_data(start_date, end_date)
        else:
            print("\n[!] Skipping data collection (using existing raw data)")
        
        # Stage 2: Simplify
        await self.simplify_contexts(start_date, end_date)
        
        # Stage 3: Topics (process each day)
        print("\n" + "="*60)
        print("STAGE 3: TOPIC ANALYSIS (PER DAY)")
        print("="*60)
        
        start = dt.datetime.strptime(start_date, "%Y-%m-%d").date()
        end = dt.datetime.strptime(end_date, "%Y-%m-%d").date() if end_date else dt.date.today()
        
        for d in (start + dt.timedelta(n) for n in range((end - start).days + 1)):
            day_str = d.strftime("%Y-%m-%d")
            context_file = os.path.join(self.processed_dir, f"{day_str}.context.jsonl")
            
            if os.path.exists(context_file):
                print(f"\n--- Processing day: {day_str} ---")
                try:
                    await self.analyze_topics(day_str)
                except Exception as e:
                    print(f"[!] Error processing {day_str}: {e}")
            else:
                print(f"[!] No context file found for {day_str}, skipping topic analysis")
        
        # Stage 4: Post-process catalog (optional)
        if run_postprocess:
            try:
                await self.postprocess_catalog(threshold=threshold)
            except Exception as e:
                print(f"[!] Error in catalog post-processing: {e}")
                print("[!] Skipping trend generation due to post-processing failure")
                run_trends = False
        else:
            print("\n[!] Skipping catalog post-processing")
        
        # Stage 5: Generate trends (optional)
        if run_trends:
            try:
                self.generate_trends(start_date=start_date, end_date=end_date, include_zero_rows=include_zero_rows)
            except Exception as e:
                print(f"[!] Error in trend generation: {e}")
        else:
            print("\n[!] Skipping trend generation")
        
        print("\n" + "="*60)
        print("PIPELINE COMPLETED SUCCESSFULLY")
        print("="*60)


async def async_main(args):
    """Async entry point"""
    try:
        orchestrator = PipelineOrchestrator(
            api_token=args.api_token,
            ext_id=args.ext_id,
            store=args.store,
            raw_dir=args.raw_dir,
            processed_dir=args.processed_dir,
            topics_dir=args.topics_dir,
        )
        
        if args.stage == "collect":
            orchestrator.collect_data(args.start_date, args.end_date)
        
        elif args.stage == "simplify":
            await orchestrator.simplify_contexts(args.start_date, args.end_date)
        
        elif args.stage == "topics":
            if not args.day:
                print("Error: --day is required for 'topics' stage")
                sys.exit(1)
            await orchestrator.analyze_topics(args.day)
        
        elif args.stage == "postprocess":
            await orchestrator.postprocess_catalog(
                threshold=args.threshold,
                min_cluster_size=args.min_cluster_size,
            )
        
        elif args.stage == "trends":
            orchestrator.generate_trends(
                start_date=args.start_date,
                end_date=args.end_date,
                include_zero_rows=args.include_zero_rows,
            )
        
        elif args.stage == "full":
            await orchestrator.run_full_pipeline(
                args.start_date,
                args.end_date,
                skip_collection=args.skip_collection,
                run_postprocess=not args.skip_postprocess,
                run_trends=not args.skip_trends,
                threshold=args.threshold,
                include_zero_rows=args.include_zero_rows,
            )
        
        else:
            print(f"Error: Unknown stage '{args.stage}'")
            sys.exit(1)
    
    except Exception as e:
        print(f"\n[ERROR] Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def main():
    """Main entry point with argument parsing"""
    parser = argparse.ArgumentParser(
        description="PulseGen Assignment - Review Analysis Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full pipeline for a week (includes all stages)
  python -m src.main --start-date 2024-06-01 --end-date 2024-06-07
  
  # Run only data collection
  python -m src.main --stage collect --start-date 2024-06-01 --end-date 2024-06-07
  
  # Run only context simplification
  python -m src.main --stage simplify --start-date 2024-06-01 --end-date 2024-06-07
  
  # Run only topic analysis for a specific day
  python -m src.main --stage topics --day 2024-06-01
  
  # Run only catalog post-processing (reclustering into super topics)
  python -m src.main --stage postprocess --threshold 0.82
  
  # Run only trend report generation
  python -m src.main --stage trends --start-date 2024-06-01 --end-date 2024-06-30
  
  # Run full pipeline but skip data collection (use existing raw data)
  python -m src.main --start-date 2024-06-01 --end-date 2024-06-07 --skip-collection
  
  # Run full pipeline without post-processing and trend generation
  python -m src.main --start-date 2024-06-01 --end-date 2024-06-07 --skip-postprocess --skip-trends
        """,
    )
    
    # Stage selection
    parser.add_argument(
        "--stage",
        choices=["collect", "simplify", "topics", "postprocess", "trends", "full"],
        default="full",
        help="Pipeline stage to run (default: full)",
    )
    
    # Date arguments
    parser.add_argument(
        "--start-date",
        type=str,
        default=(dt.date.today() - dt.timedelta(days=1)).strftime("%Y-%m-%d"),
        help="Start date in YYYY-MM-DD format (default: yesterday)",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="End date in YYYY-MM-DD format (default: same as start-date)",
    )
    parser.add_argument(
        "--day",
        type=str,
        help="Single day for topic analysis (YYYY-MM-DD)",
    )
    
    # API credentials
    parser.add_argument(
        "--api-token",
        type=str,
        help="AppFollow API token (default: from APPFOLLOW_API_TOKEN env)",
    )
    parser.add_argument(
        "--ext-id",
        type=str,
        help="App external ID (default: from APP_EXT_ID env)",
    )
    parser.add_argument(
        "--store",
        type=str,
        default="gp",
        help="Store type: gp (Google Play) or ios (default: gp)",
    )
    
    # Directory configuration
    parser.add_argument(
        "--raw-dir",
        type=str,
        default="data/raw",
        help="Directory for raw review data (default: data/raw)",
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default="data/processed",
        help="Directory for processed contexts (default: data/processed)",
    )
    parser.add_argument(
        "--topics-dir",
        type=str,
        default="data/topics",
        help="Directory for topic outputs (default: data/topics)",
    )
    
    # Options
    parser.add_argument(
        "--skip-collection",
        action="store_true",
        help="Skip data collection stage (use existing raw data)",
    )
    parser.add_argument(
        "--skip-postprocess",
        action="store_true",
        help="Skip catalog post-processing stage in full pipeline",
    )
    parser.add_argument(
        "--skip-trends",
        action="store_true",
        help="Skip trend generation stage in full pipeline",
    )
    
    # Post-processing options
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.82,
        help="Cosine similarity threshold for merging topics in post-processing (default: 0.82)",
    )
    parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=1,
        help="Minimum cluster size for super topics (default: 1)",
    )
    
    # Trend report options
    parser.add_argument(
        "--include-zero-rows",
        action="store_true",
        help="Include topics with zero counts in trend reports",
    )
    
    args = parser.parse_args()
    
    # Validate date format
    try:
        dt.datetime.strptime(args.start_date, "%Y-%m-%d")
        if args.end_date:
            dt.datetime.strptime(args.end_date, "%Y-%m-%d")
        if args.day:
            dt.datetime.strptime(args.day, "%Y-%m-%d")
    except ValueError as e:
        print(f"Error: Invalid date format. Use YYYY-MM-DD. {e}")
        sys.exit(1)
    
    # Run async main
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()

