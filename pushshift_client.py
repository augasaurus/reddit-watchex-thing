"""
Pushshift.io client for fetching Reddit data as a fallback
when Reddit API access is restricted.
"""
import requests
import time
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import pandas as pd

from config import config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PushshiftClient:
    """Client for fetching Reddit data from Pushshift.io"""
    
    BASE_URL = "https://api.pushshift.io/reddit/search/submission/"
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': config.USER_AGENT
        })
    
    def _make_request(self, params: Dict[str, Any], max_retries: int = 3) -> Optional[Dict[str, Any]]:
        """Make a request to Pushshift API with retry logic"""
        for attempt in range(max_retries):
            try:
                response = self.session.get(self.BASE_URL, params=params, timeout=30)
                
                if response.status_code == 200:
                    return response.json()
                elif response.status_code == 429:  # Rate limited
                    wait_time = (2 ** attempt) * config.REQUEST_DELAY
                    logger.warning(f"Rate limited. Waiting {wait_time:.1f} seconds... (Attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                else:
                    logger.error(f"Pushshift API error: {response.status_code} - {response.text}")
                    break
                    
            except requests.exceptions.RequestException as e:
                logger.error(f"Request error: {e}")
                if attempt < max_retries - 1:
                    time.sleep(config.REQUEST_DELAY)
        
        return None
    
    def fetch_posts(self, subreddit: str = None, 
                   start_time: int = None, 
                   end_time: int = None,
                   flair: str = None,
                   limit: int = 1000,
                   fields: List[str] = None) -> List[Dict[str, Any]]:
        """
        Fetch posts from Pushshift.io
        
        Args:
            subreddit: Subreddit name
            start_time: Start timestamp (Unix epoch)
            end_time: End timestamp (Unix epoch)
            flair: Flair text to filter by
            limit: Maximum number of posts to fetch
            fields: Specific fields to return
            
        Returns:
            List of post dictionaries
        """
        subreddit = subreddit or config.SUBREDDIT
        start_time = start_time or config.start_timestamp
        end_time = end_time or config.end_timestamp
        
        all_posts = []
        after = None
        total_fetched = 0
        
        # Default fields to fetch
        default_fields = [
            'id', 'title', 'selftext', 'created_utc', 'link_flair_text',
            'score', 'num_comments', 'url', 'author', 'permalink',
            'is_self', 'is_video', 'over_18', 'stickied', 'distinguished'
        ]
        
        fields = fields or default_fields
        
        logger.info(f"Fetching posts from r/{subreddit} via Pushshift")
        logger.info(f"Time range: {datetime.fromtimestamp(start_time)} to {datetime.fromtimestamp(end_time)}")
        
        while total_fetched < limit:
            params = {
                'subreddit': subreddit,
                'after': start_time,
                'before': end_time,
                'size': min(100, limit - total_fetched),  # Pushshift max per request
                'fields': ','.join(fields)
            }
            
            if flair:
                params['flair'] = flair
            
            if after:
                params['after'] = after
            
            result = self._make_request(params)
            
            if not result or 'data' not in result:
                break
            
            posts = result['data']
            if not posts:
                break
            
            # Filter by time range (Pushshift might return posts outside range)
            filtered_posts = []
            for post in posts:
                if start_time <= post.get('created_utc', 0) <= end_time:
                    filtered_posts.append(post)
            
            all_posts.extend(filtered_posts)
            total_fetched += len(filtered_posts)
            
            # Update after parameter for next request
            if filtered_posts:
                after = filtered_posts[-1]['created_utc']
            else:
                break
            
            # Respect rate limits
            time.sleep(config.REQUEST_DELAY)
            
            # Check if we've reached the end
            if len(filtered_posts) < params['size']:
                break
        
        logger.info(f"Fetched {len(all_posts)} posts from Pushshift")
        return all_posts
    
    def fetch_sold_posts(self, subreddit: str = None, 
                        start_time: int = None, 
                        end_time: int = None,
                        limit: int = 1000) -> List[Dict[str, Any]]:
        """Fetch posts with SOLD flair"""
        return self.fetch_posts(
            subreddit=subreddit,
            start_time=start_time,
            end_time=end_time,
            flair='SOLD',
            limit=limit
        )
    
    def fetch_all_posts(self, subreddit: str = None,
                       start_time: int = None,
                       end_time: int = None,
                       limit: int = 5000) -> List[Dict[str, Any]]:
        """Fetch all posts from a subreddit"""
        return self.fetch_posts(
            subreddit=subreddit,
            start_time=start_time,
            end_time=end_time,
            limit=limit
        )
    
    def search_posts(self, query: str, subreddit: str = None,
                    start_time: int = None, end_time: int = None,
                    limit: int = 100) -> List[Dict[str, Any]]:
        """Search for posts using Pushshift"""
        # Pushshift search endpoint
        search_url = "https://api.pushshift.io/reddit/search/submission/"
        
        params = {
            'q': query,
            'subreddit': subreddit or config.SUBREDDIT,
            'after': start_time or config.start_timestamp,
            'before': end_time or config.end_timestamp,
            'size': limit,
            'fields': 'id,title,selftext,created_utc,link_flair_text,score,num_comments,url,author'
        }
        
        result = self._make_request(params)
        return result.get('data', []) if result else []

# Singleton instance
pushshift_client = None

def get_pushshift_client():
    """Get or create Pushshift client instance"""
    global pushshift_client
    if pushshift_client is None:
        pushshift_client = PushshiftClient()
    return pushshift_client

def test_pushshift():
    """Test Pushshift client"""
    client = get_pushshift_client()
    
    # Test with small limit
    posts = client.fetch_posts(
        subreddit='watchexchange',
        limit=10
    )
    
    print(f"Fetched {len(posts)} posts from Pushshift")
    if posts:
        print("Sample post:")
        print(f"Title: {posts[0].get('title', 'N/A')}")
        print(f"Author: {posts[0].get('author', 'N/A')}")
        print(f"Created: {datetime.fromtimestamp(posts[0].get('created_utc', 0))}")

if __name__ == "__main__":
    test_pushshift()
