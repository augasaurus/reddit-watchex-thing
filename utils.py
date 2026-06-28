"""
Utility functions for Reddit Watch Exchange Analyzer
"""
import os
import re
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import pandas as pd

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataFetcher:
    """Unified data fetcher that tries Reddit API first, then falls back to Pushshift"""
    
    def __init__(self):
        self.reddit_client = None
        self.pushshift_client = None
    
    def _try_reddit_api(self):
        """Try to use Reddit API"""
        try:
            from reddit_client import get_reddit_client
            from config import config
            
            # Validate Reddit credentials
            if not config.CLIENT_ID or not config.CLIENT_SECRET:
                logger.warning("Reddit API credentials not configured")
                return None
            
            self.reddit_client = get_reddit_client()
            return self.reddit_client
            
        except Exception as e:
            logger.warning(f"Reddit API failed: {e}")
            return None
    
    def _try_pushshift(self):
        """Try to use Pushshift"""
        try:
            from pushshift_client import get_pushshift_client
            self.pushshift_client = get_pushshift_client()
            return self.pushshift_client
            
        except Exception as e:
            logger.warning(f"Pushshift failed: {e}")
            return None
    
    def fetch_posts(self, subreddit: str = None, 
                   start_time: int = None, 
                   end_time: int = None,
                   flair: str = None,
                   limit: int = None) -> List[Dict[str, Any]]:
        """
        Fetch posts using the best available method
        
        Args:
            subreddit: Subreddit name
            start_time: Start timestamp
            end_time: End timestamp
            flair: Flair to filter by
            limit: Maximum posts to fetch
            
        Returns:
            List of post dictionaries
        """
        from config import config
        
        subreddit = subreddit or config.SUBREDDIT
        start_time = start_time or config.start_timestamp
        end_time = end_time or config.end_timestamp
        
        # Try Reddit API first
        reddit_client = self._try_reddit_api()
        if reddit_client:
            try:
                if flair:
                    posts = reddit_client.fetch_posts_by_flair(
                        flair_text=flair,
                        subreddit_name=subreddit,
                        start_time=start_time,
                        end_time=end_time
                    )
                else:
                    posts = reddit_client.fetch_subreddit_posts(
                        subreddit_name=subreddit,
                        start_time=start_time,
                        end_time=end_time,
                        limit=limit
                    )
                
                if posts:
                    logger.info(f"Successfully fetched {len(posts)} posts from Reddit API")
                    return posts
                else:
                    logger.warning("Reddit API returned no posts")
                    
            except Exception as e:
                logger.warning(f"Reddit API failed, trying Pushshift: {e}")
        
        # Fall back to Pushshift
        pushshift_client = self._try_pushshift()
        if pushshift_client:
            try:
                if flair:
                    posts = pushshift_client.fetch_posts(
                        subreddit=subreddit,
                        start_time=start_time,
                        end_time=end_time,
                        flair=flair,
                        limit=limit
                    )
                else:
                    posts = pushshift_client.fetch_posts(
                        subreddit=subreddit,
                        start_time=start_time,
                        end_time=end_time,
                        limit=limit
                    )
                
                if posts:
                    logger.info(f"Successfully fetched {len(posts)} posts from Pushshift")
                    return posts
                else:
                    logger.warning("Pushshift returned no posts")
                    
            except Exception as e:
                logger.error(f"Pushshift failed: {e}")
        
        logger.error("All data fetching methods failed")
        return []

def normalize_flair(flair_text: str) -> str:
    """Normalize flair text for consistent comparison"""
    if not flair_text:
        return ""
    return flair_text.strip().lower()

def extract_price_from_text(text: str) -> Optional[float]:
    """Extract price from text using regex patterns"""
    if not text:
        return None
    
    # Common price patterns
    patterns = [
        r'\$([\d,]+\.?\d*)',  # $100, $1,000.00
        r'\$([\d,]+)',         # $100, $1,000
        r'([\d,]+)\s*(?:usd|us\s*d|dollars?|\$)',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            price_str = match.group(1).replace(',', '')
            try:
                return float(price_str)
            except ValueError:
                continue
    
    return None

def categorize_condition(text: str) -> str:
    """Categorize watch condition from text"""
    text_lower = text.lower()
    
    if any(term in text_lower for term in ['new', 'brand new', 'unused', 'never worn']):
        return 'new'
    elif any(term in text_lower for term in ['mint', 'like new', 'near mint']):
        return 'mint'
    elif any(term in text_lower for term in ['excellent', 'very good', 'great']):
        return 'excellent'
    elif any(term in text_lower for term in ['good', 'fair', 'used']):
        return 'good'
    elif any(term in text_lower for term in ['poor', 'project', 'needs work']):
        return 'poor'
    else:
        return 'unknown'

def extract_model_references(text: str) -> List[str]:
    """Extract common watch model references from text"""
    # Common model patterns
    patterns = [
        r'\b(Submariner|Datejust|Daytona|GMT[- ]?Master|Milgauss|Yacht[- ]?Master|Cellini|Explorer|Sea[- ]?Dweller)\b',
        r'\b(Speedmaster|Seamaster|Constellation|Railmaster|De Ville)\b',
        r'\b(SKX\d{3,4}|SRP\d{3,4}|SARX\d{3,4}|SARB\d{3,4}|Presage|Prospex|Alpinist|Turtle|Samurai|Monster)\b',
        r'\b(Black Bay|Pelagos|Heritage|North Flag|Fifty Fathoms|Luminor|Radiomir)\b',
        r'\b(Nautilus|Aquanaut|Calatrava|Complicated|Gondolo)\b',
        r'\b(Royal Oak|Nautilus|Code 11.59|Millenary)\b',
        r'\b(Navitimer|Chronomat|Avenger|Superocean)\b',
        r'\b(El Primero|Defy|Captain|Pilot)\b',
    ]
    
    models = []
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        models.extend(matches)
    
    return [model.lower() for model in models]

def extract_payment_methods(text: str) -> List[str]:
    """Extract payment methods from text"""
    payment_terms = [
        'paypal', 'venmo', 'zelle', 'wire', 'bank transfer',
        'cash app', 'apple pay', 'google pay', 'crypto', 'bitcoin',
        'ethereum', 'usdt', 'g&s', 'goods and services', 'ff',
        'friends and family'
    ]
    
    text_lower = text.lower()
    methods = []
    
    for term in payment_terms:
        if term in text_lower:
            methods.append(term)
    
    return methods

def extract_shipping_info(text: str) -> Dict[str, Any]:
    """Extract shipping information from text"""
    text_lower = text.lower()
    
    shipping_info = {
        'conus': 'conus' in text_lower or 'us only' in text_lower,
        'international': 'international' in text_lower or 'worldwide' in text_lower,
        'free_shipping': 'free shipping' in text_lower,
        'shipping_included': 'shipping included' in text_lower,
        'buyer_pays': 'buyer pays' in text_lower or 'shipping not included' in text_lower,
        'locations': []
    }
    
    # Extract specific locations
    locations = [
        'us', 'usa', 'united states', 'conus', 'continental us',
        'canada', 'uk', 'united kingdom', 'eu', 'europe',
        'asia', 'australia', 'worldwide', 'international'
    ]
    
    for loc in locations:
        if loc in text_lower:
            shipping_info['locations'].append(loc)
    
    return shipping_info

def calculate_readability_score(text: str) -> float:
    """Calculate a simple readability score for text"""
    if not text or len(text.split()) < 10:
        return 0.0
    
    words = text.split()
    sentences = re.split(r'[.!?]', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if len(sentences) == 0:
        return 0.0
    
    # Simple Flesch Reading Ease approximation
    word_count = len(words)
    sentence_count = len(sentences)
    syllable_count = sum(self.count_syllables(word) for word in words)
    
    if sentence_count == 0:
        return 0.0
    
    # Flesch Reading Ease: 206.835 - 1.015*(words/sentences) - 84.6*(syllables/words)
    try:
        score = 206.835 - 1.015 * (word_count / sentence_count) - 84.6 * (syllable_count / word_count)
        return max(0, min(100, score))
    except ZeroDivisionError:
        return 0.0
    
    @staticmethod
    def count_syllables(word: str) -> int:
        """Count syllables in a word (approximate)"""
        word = word.lower().strip()
        if not word:
            return 0
        
        # Remove non-alphabetic characters
        word = re.sub(r'[^a-z]', '', word)
        if not word:
            return 0
        
        # Simple syllable counting
        count = 0
        prev_char_was_vowel = False
        
        vowels = 'aeiouy'
        
        for char in word:
            if char in vowels:
                if not prev_char_was_vowel:
                    count += 1
                prev_char_was_vowel = True
            else:
                prev_char_was_vowel = False
        
        # Adjust for silent e
        if word.endswith('e') and count > 1:
            count -= 1
        
        # Every word has at least one syllable
        return max(1, count)

def get_data_source_info() -> Dict[str, Any]:
    """Get information about the data source being used"""
    from config import config
    
    info = {
        'subreddit': config.SUBREDDIT,
        'time_range_months': config.MONTHS_BACK,
        'start_timestamp': config.start_timestamp,
        'end_timestamp': config.end_timestamp,
        'start_date': datetime.fromtimestamp(config.start_timestamp).isoformat(),
        'end_date': datetime.fromtimestamp(config.end_timestamp).isoformat(),
        'data_source': 'unknown'
    }
    
    # Try to determine which API is being used
    try:
        from reddit_client import get_reddit_client
        from config import config
        
        if config.CLIENT_ID and config.CLIENT_SECRET:
            info['data_source'] = 'reddit_api'
        else:
            info['data_source'] = 'pushshift'
    except:
        info['data_source'] = 'pushshift'
    
    return info

if __name__ == "__main__":
    # Test utility functions
    test_text = "[WTS] Rolex Submariner 116610LN - Mint Condition - $8500 OBO - CONUS only"
    
    print("Testing utility functions:")
    print(f"Text: {test_text}")
    print(f"Price extracted: {extract_price_from_text(test_text)}")
    print(f"Condition: {categorize_condition(test_text)}")
    print(f"Model references: {extract_model_references(test_text)}")
    print(f"Payment methods: {extract_payment_methods(test_text)}")
    print(f"Shipping info: {extract_shipping_info(test_text)}")
    print(f"Readability score: {calculate_readability_score(test_text)}")
