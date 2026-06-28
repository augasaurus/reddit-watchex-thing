"""
Reddit API client for fetching posts from r/watchexchange
"""
import praw
import time
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
import pandas as pd

from config import config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RedditClient:
    """Client for interacting with Reddit API"""
    
    def __init__(self):
        self.reddit = None
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize PRAW Reddit client"""
        try:
            self.reddit = praw.Reddit(
                client_id=config.CLIENT_ID,
                client_secret=config.CLIENT_SECRET,
                user_agent=config.USER_AGENT
            )
            
            # Test connection
            self.reddit.read_only = True
            logger.info("Reddit client initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Reddit client: {e}")
            raise
    
    def _handle_rate_limits(self, attempt: int, max_retries: int = 3):
        """Handle rate limiting with exponential backoff"""
        if attempt < max_retries:
            wait_time = (2 ** attempt) * config.REQUEST_DELAY
            logger.warning(f"Rate limited. Waiting {wait_time:.1f} seconds... (Attempt {attempt + 1}/{max_retries})")
            time.sleep(wait_time)
        else:
            raise Exception("Max retries exceeded for rate limiting")
    
    def fetch_subreddit_posts(self, subreddit_name: str = None, 
                            start_time: int = None, 
                            end_time: int = None,
                            limit: int = None) -> List[Dict[str, Any]]:
        """
        Fetch posts from a subreddit within a time range
        
        Args:
            subreddit_name: Name of subreddit (default: config.SUBREDDIT)
            start_time: Start timestamp (default: config.start_timestamp)
            end_time: End timestamp (default: config.end_timestamp)
            limit: Maximum number of posts to fetch (None for all)
            
        Returns:
            List of post dictionaries
        """
        subreddit_name = subreddit_name or config.SUBREDDIT
        start_time = start_time or config.start_timestamp
        end_time = end_time or config.end_timestamp
        
        posts = []
        attempt = 0
        
        try:
            subreddit = self.reddit.subreddit(subreddit_name)
            logger.info(f"Fetching posts from r/{subreddit_name}")
            logger.info(f"Time range: {datetime.fromtimestamp(start_time)} to {datetime.fromtimestamp(end_time)}")
            
            # Use new method to fetch posts by time range
            for submission in subreddit.new(limit=limit):
                try:
                    # Check if post is within time range
                    if start_time <= submission.created_utc <= end_time:
                        post_data = self._extract_post_data(submission)
                        posts.append(post_data)
                    elif submission.created_utc < start_time:
                        # Posts are returned in descending order, so we can stop
                        break
                        
                    # Respect rate limits
                    time.sleep(config.REQUEST_DELAY)
                    
                except Exception as e:
                    logger.error(f"Error processing submission {submission.id}: {e}")
                    continue
                    
        except praw.exceptions.PRAWException as e:
            logger.error(f"PRAW exception: {e}")
            if "429" in str(e) or "rate" in str(e).lower():
                self._handle_rate_limits(attempt)
                attempt += 1
                return self.fetch_subreddit_posts(subreddit_name, start_time, end_time, limit)
            raise
        except Exception as e:
            logger.error(f"Unexpected error fetching posts: {e}")
            raise
        
        logger.info(f"Fetched {len(posts)} posts from r/{subreddit_name}")
        return posts
    
    def fetch_posts_by_flair(self, flair_text: str = "SOLD", 
                           subreddit_name: str = None,
                           start_time: int = None,
                           end_time: int = None) -> List[Dict[str, Any]]:
        """
        Fetch posts with specific flair text
        
        Args:
            flair_text: Flair text to filter by (case-insensitive)
            subreddit_name: Name of subreddit
            start_time: Start timestamp
            end_time: End timestamp
            
        Returns:
            List of posts with matching flair
        """
        all_posts = self.fetch_subreddit_posts(subreddit_name, start_time, end_time)
        
        # Filter by flair (case-insensitive)
        filtered_posts = []
        for post in all_posts:
            if post.get('flair_text', '').lower() == flair_text.lower():
                filtered_posts.append(post)
        
        logger.info(f"Found {len(filtered_posts)} posts with flair '{flair_text}'")
        return filtered_posts
    
    def _extract_post_data(self, submission) -> Dict[str, Any]:
        """Extract relevant data from a Reddit submission"""
        return {
            'id': submission.id,
            'title': submission.title,
            'selftext': submission.selftext,
            'created_utc': submission.created_utc,
            'flair_text': getattr(submission, 'link_flair_text', '') or '',
            'upvotes': submission.score,
            'num_comments': submission.num_comments,
            'url': submission.url,
            'author': str(submission.author),
            'permalink': submission.permalink,
            'is_self': submission.is_self,
            'is_video': submission.is_video,
            'over_18': submission.over_18,
            'stickied': submission.stickied,
            'distinguished': submission.distinguished,
            'awards': len(submission.all_awardings) if hasattr(submission, 'all_awardings') else 0,
            'crosspost_parent': getattr(submission, 'crosspost_parent_id', None),
            'num_crossposts': submission.num_crossposts,
            'media': getattr(submission, 'media', None),
            'media_embed': getattr(submission, 'media_embed', {}),
        }
    
    def get_post_by_id(self, post_id: str) -> Optional[Dict[str, Any]]:
        """Get a specific post by its ID"""
        try:
            submission = self.reddit.submission(id=post_id)
            return self._extract_post_data(submission)
        except Exception as e:
            logger.error(f"Error fetching post {post_id}: {e}")
            return None
    
    def search_posts(self, query: str, subreddit_name: str = None, 
                    limit: int = 100) -> List[Dict[str, Any]]:
        """
        Search for posts using Reddit search
        Note: Reddit search has limitations and may not return all results
        """
        subreddit_name = subreddit_name or config.SUBREDDIT
        posts = []
        
        try:
            subreddit = self.reddit.subreddit(subreddit_name)
            for submission in subreddit.search(query, limit=limit):
                posts.append(self._extract_post_data(submission))
                time.sleep(config.REQUEST_DELAY)
                
        except Exception as e:
            logger.error(f"Error searching posts: {e}")
        
        return posts
    
    def fetch_user_posts(self, username: str, limit: int = 100) -> List[Dict[str, Any]]:
        """Fetch posts by a specific user"""
        posts = []
        
        try:
            redditor = self.reddit.redditor(username)
            for submission in redditor.submissions.new(limit=limit):
                posts.append(self._extract_post_data(submission))
                time.sleep(config.REQUEST_DELAY)
                
        except Exception as e:
            logger.error(f"Error fetching user posts: {e}")
        
        return posts

# Singleton instance
reddit_client = None

def get_reddit_client():
    """Get or create Reddit client instance"""
    global reddit_client
    if reddit_client is None:
        reddit_client = RedditClient()
    return reddit_client

if __name__ == "__main__":
    from config import validate_config
    validate_config()
    
    client = get_reddit_client()
    
    # Test fetch
    posts = client.fetch_posts_by_flair("SOLD", limit=10)
    print(f"Fetched {len(posts)} SOLD posts")
    if posts:
        print("Sample post:")
        print(f"Title: {posts[0]['title']}")
        print(f"Author: {posts[0]['author']}")
        print(f"Created: {datetime.fromtimestamp(posts[0]['created_utc'])}")
