"""
Configuration module for Reddit Watch Exchange Analyzer
"""
import os
from dotenv import load_dotenv
from datetime import datetime, timedelta

# Load environment variables
load_dotenv()

class Config:
    # Reddit API credentials
    CLIENT_ID = os.getenv('REDDIT_CLIENT_ID')
    CLIENT_SECRET = os.getenv('REDDIT_CLIENT_SECRET')
    USER_AGENT = os.getenv('REDDIT_USER_AGENT', 'RedditWatchExchangeAnalyzer/1.0')
    USERNAME = os.getenv('REDDIT_USERNAME')
    PASSWORD = os.getenv('REDDIT_PASSWORD')
    
    # Subreddit settings
    SUBREDDIT = os.getenv('SUBREDDIT', 'watchexchange')
    MONTHS_BACK = int(os.getenv('MONTHS_BACK', 6))
    
    # API settings
    REQUEST_DELAY = float(os.getenv('REQUEST_DELAY', 2.0))
    MAX_RETRIES = int(os.getenv('MAX_RETRIES', 3))
    
    # Output settings
    OUTPUT_DIR = os.getenv('OUTPUT_DIR', './output')
    RAW_DATA_FILE = os.getenv('RAW_DATA_FILE', 'raw_posts.csv')
    CLEAN_DATA_FILE = os.getenv('CLEAN_DATA_FILE', 'clean_posts.csv')
    REPORT_FILE = os.getenv('REPORT_FILE', 'analysis_report.md')
    
    # Time calculations
    @property
    def start_timestamp(self):
        """Calculate start timestamp (6 months ago from now)"""
        return int((datetime.utcnow() - timedelta(days=30 * self.MONTHS_BACK)).timestamp())
    
    @property
    def end_timestamp(self):
        """Current timestamp"""
        return int(datetime.utcnow().timestamp())
    
    # Ensure output directory exists
    def ensure_output_dir(self):
        os.makedirs(self.OUTPUT_DIR, exist_ok=True)

# Create config instance
config = Config()

# Validate required credentials
def validate_config():
    """Validate that required configuration is present"""
    if not config.CLIENT_ID or not config.CLIENT_SECRET:
        raise ValueError("REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET must be set in .env file")
    
    # Create output directory
    config.ensure_output_dir()

if __name__ == "__main__":
    validate_config()
    print("Configuration loaded successfully")
    print(f"Analyzing subreddit: {config.SUBREDDIT}")
    print(f"Time range: {config.MONTHS_BACK} months")
    print(f"Start timestamp: {config.start_timestamp}")
    print(f"End timestamp: {config.end_timestamp}")
