import argparse
import yaml
import logging
from src.live.poller import LivePoller

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

def main():
    parser = argparse.ArgumentParser(description="Live Social Media Ingestion")
    parser.add_argument('--once', action='store_true', help="Run one polling cycle and exit")
    parser.add_argument('--continuous', action='store_true', help="Run polling loop continuously")
    parser.add_argument('--config', type=str, default='configs/live_ingestion.yaml', help="Config file path")
    args = parser.parse_args()

    if not args.once and not args.continuous:
        print("Must specify --once or --continuous")
        return

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    poller = LivePoller(config)

    if args.once:
        metrics = poller.run_cycle()
        print(f"Cycle completed. Metrics: {metrics}")
    elif args.continuous:
        poller.run_continuous()

if __name__ == "__main__":
    main()
