"""
Data processing module for Reddit Watch Exchange Analyzer
"""
import pandas as pd
import numpy as np
import re
import logging
from typing import List, Dict, Any, Tuple, Optional
from datetime import datetime
import difflib
from urllib.parse import urlparse

from config import config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataProcessor:
    """Process and clean Reddit post data"""
    
    def __init__(self):
        # Common watch brands for analysis
        self.watch_brands = [
            'rolex', 'omega', 'seiko', 'tudor', 'tag heuer', 'heuer', 'panerai',
            'jaeger lecoultre', 'jlc', 'patek philippe', 'patek', 'audemars piguet',
            'ap', 'vacheron constantin', 'vacheron', 'a lange sohne', 'lange',
            'breguet', 'blancpain', 'cartier', 'richard mille', 'rm', 'hublot',
            'iwc', 'international watch company', 'breitling', 'zenith', 'grand seiko',
            'gs', 'citizen', 'orient', 'tissot', 'longines', 'radar', 'bulova',
            'accutron', 'movado', 'fossil', 'skagen', 'timex', 'casio', 'g shock',
            'gshock', 'suunto', 'garmin', 'apple watch', 'apple', 'samsung', 'fitbit'
        ]
        
        # Stopwords to remove (customized for watch sales)
        self.stopwords = set([
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'be',
            'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
            'would', 'should', 'could', 'may', 'might', 'must', 'can', 'this',
            'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they',
            'my', 'your', 'his', 'her', 'its', 'our', 'their', 'me', 'him', 'us',
            'them', 'what', 'which', 'who', 'whom', 'whose', 'where', 'when', 'why',
            'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other',
            'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than',
            'too', 'very', 's', 't', 'd', 'll', 'm', 'o', 're', 've', 'y'
        ])
        
        # Watch-specific stopwords to keep
        self.keep_words = set([
            'for', 'sale', 'wts', 'wtb', 'wtt', 'fs', 'sold', 'trade', 'trading',
            'price', 'priced', 'pricing', 'obro', 'obo', 'firm', 'negotiable',
            'shipping', 'shipped', 'conus', 'us', 'usa', 'canada', 'international',
            'paypal', 'venmo', 'zelle', 'wire', 'bank', 'cash', 'payment',
            'condition', 'mint', 'excellent', 'good', 'fair', 'poor', 'new',
            'like', 'near', 'used', 'vintage', 'antique', 'modern', 'recent',
            'serviced', 'service', 'box', 'papers', 'docs', 'documentation',
            'warranty', 'original', 'oem', 'aftermarket', 'genuine', 'authentic',
            'real', 'fake', 'replica', 'homage', 'mod', 'modified', 'custom',
            'limited', 'edition', 'special', 'rare', 'collector', 'investment'
        ])
    
    def process_raw_posts(self, raw_posts: List[Dict[str, Any]]) -> pd.DataFrame:
        """Convert raw posts to DataFrame and perform initial cleaning"""
        if not raw_posts:
            return pd.DataFrame()
            
        df = pd.DataFrame(raw_posts)
        
        # Convert timestamps to datetime
        df['created_dt'] = pd.to_datetime(df['created_utc'], unit='s')
        df['date'] = df['created_dt'].dt.date
        df['hour'] = df['created_dt'].dt.hour
        df['day_of_week'] = df['created_dt'].dt.day_name()
        df['day_of_month'] = df['created_dt'].dt.day
        df['month'] = df['created_dt'].dt.month_name()
        
        # Clean text fields
        df['title_clean'] = df['title'].apply(self.clean_text)
        df['selftext_clean'] = df['selftext'].apply(self.clean_text)
        
        # Extract image count
        df['image_count'] = df['url'].apply(self.count_images)
        df['has_images'] = df['image_count'] > 0
        
        # Extract price mentions
        df['has_price'] = df['title'].apply(self.contains_price)
        df['price_mentions'] = df['title'].apply(self.count_price_mentions)
        
        # Extract emoji count
        df['emoji_count'] = df['title'].apply(self.count_emojis)
        df['has_emojis'] = df['emoji_count'] > 0
        
        # Extract formatting features
        df['title_length'] = df['title'].str.len()
        df['title_word_count'] = df['title'].str.split().str.len()
        df['has_all_caps'] = df['title'].apply(self.has_all_caps_words)
        df['has_tags'] = df['title'].apply(self.has_tags)
        
        # Extract brand mentions
        df['brands_mentioned'] = df['title_clean'].apply(self.extract_brands)
        df['brand_count'] = df['brands_mentioned'].apply(len)
        
        return df
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text for analysis"""
        if pd.isna(text) or not text:
            return ""
            
        # Convert to lowercase
        text = text.lower()
        
        # Remove markdown formatting
        text = re.sub(r'\*', '', text)  # Remove asterisks (bold/italic)
        text = re.sub(r'_', '', text)   # Remove underscores (italic)
        text = re.sub(r'\[.*?\]', '', text)  # Remove [text]
        text = re.sub(r'\(.*?\)', '', text)  # Remove (text)
        text = re.sub(r'`.*?`', '', text)  # Remove inline code
        text = re.sub(r'~~.*?~~', '', text) # Remove strikethrough
        
        # Remove URLs
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        
        # Remove special characters except spaces and basic punctuation
        text = re.sub(r'[^\w\s.,;:!?-]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove stopwords but keep watch-related terms
        words = text.split()
        cleaned_words = []
        for word in words:
            if word not in self.stopwords or word in self.keep_words:
                cleaned_words.append(word)
        
        return ' '.join(cleaned_words)
    
    def count_images(self, url: str) -> int:
        """Count number of images in a URL"""
        if pd.isna(url) or not url:
            return 0
            
        # Check for imgur albums
        if 'imgur.com/a/' in url or 'imgur.com/gallery/' in url:
            # This is an album, we'll count it as multiple images
            # For simplicity, assume 3 images per album
            return 3
        elif 'imgur.com/' in url:
            return 1
        elif any(host in url for host in ['i.imgur.com', 'images.imgur.com']):
            return 1
        elif any(host in url for host in ['flickr.com', 'photos.google.com', 'drive.google.com']):
            return 2  # Assume multiple images for these services
        else:
            return 0
    
    def contains_price(self, text: str) -> bool:
        """Check if text contains price information"""
        if pd.isna(text) or not text:
            return False
            
        # Look for common price patterns
        patterns = [
            r'\$\d{1,3}(?:,\d{3})*(?:\.\d{2})?',  # $100, $1,000.00
            r'\d{1,3}(?:,\d{3})*\s*(?:usd|us\s*d|dollars?|\$)',
            r'price\s*[:=]\s*\$\d+',
            r'\d+\s*(?:eur|€|gbp|£|jpy|¥|chf|cad|aud)',
            r'asking\s+\$\d+',
            r'\$\d+\s*(?:obro|obo|firm|negotiable)',
        ]
        
        for pattern in patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        
        return False
    
    def count_price_mentions(self, text: str) -> int:
        """Count number of price mentions in text"""
        if pd.isna(text) or not text:
            return 0
            
        pattern = r'\$\d{1,3}(?:,\d{3})*(?:\.\d{2})?'
        return len(re.findall(pattern, text))
    
    def count_emojis(self, text: str) -> int:
        """Count emojis in text"""
        if pd.isna(text) or not text:
            return 0
            
        # Simple emoji pattern (this is a basic approach)
        # For more comprehensive emoji detection, consider using emoji library
        emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"  # emoticons
            "\U0001F300-\U0001F5FF"  # symbols & pictographs
            "\U0001F680-\U0001F6FF"  # transport & map symbols
            "\U0001F1E0-\U0001F1FF"  # flags (iOS)
            "\U00002702-\U000027B0"  # dingbats
            "\U000024C2-\U0001F251"
            "]+", flags=re.UNICODE
        )
        
        return len(emoji_pattern.findall(text))
    
    def has_all_caps_words(self, text: str) -> bool:
        """Check if text contains all-caps words"""
        if pd.isna(text) or not text:
            return False
            
        # Find words that are all uppercase and at least 3 characters
        pattern = r'\b[A-Z]{3,}\b'
        return bool(re.search(pattern, text))
    
    def has_tags(self, text: str) -> bool:
        """Check if text contains common watch exchange tags"""
        if pd.isna(text) or not text:
            return False
            
        tags = ['[WTS]', '[WTB]', '[WTT]', '[FS]', '[SOLD]', '[PRICE DROP]', 
                '[REDUCED]', '[TRADE]', '[WATCH]', '[REPOST]']
        
        return any(tag.lower() in text.lower() for tag in tags)
    
    def extract_brands(self, text: str) -> List[str]:
        """Extract watch brand mentions from text"""
        if pd.isna(text) or not text:
            return []
            
        found_brands = []
        text_lower = text.lower()
        
        for brand in self.watch_brands:
            # Use word boundaries to avoid partial matches
            pattern = r'\b' + re.escape(brand) + r'\b'
            if re.search(pattern, text_lower):
                found_brands.append(brand)
        
        return found_brands
    
    def deduplicate_posts(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate posts"""
        # Remove exact duplicates
        df = df.drop_duplicates(subset=['id'])
        
        # Remove reposts by same author with identical titles
        df = df.drop_duplicates(subset=['author', 'title_clean'])
        
        # Remove crossposts
        df = df[df['crosspost_parent'].isna()]
        
        return df
    
    def find_matching_fs_post(self, sold_post: Dict[str, Any], 
                             all_posts: pd.DataFrame) -> Optional[Dict[str, Any]]:
        """
        Find the original FS (For Sale) post that matches a SOLD post
        
        Args:
            sold_post: The SOLD post to match
            all_posts: DataFrame of all posts to search through
            
        Returns:
            Matching FS post or None if not found
        """
        if sold_post is None or all_posts.empty:
            return None
            
        # Filter for posts by same author
        author_posts = all_posts[all_posts['author'] == sold_post['author']]
        
        if author_posts.empty:
            return None
            
        # Filter for posts before the SOLD post
        author_posts = author_posts[author_posts['created_utc'] < sold_post['created_utc']]
        
        if author_posts.empty:
            return None
            
        # Look for posts with similar titles
        sold_title = sold_post['title']
        
        best_match = None
        best_score = 0
        
        for _, row in author_posts.iterrows():
            fs_post = row.to_dict()
            
            # Check if flair indicates it's a for sale post
            flair = fs_post.get('flair_text', '').lower()
            if 'sold' in flair:
                continue  # Skip other SOLD posts
                
            # Calculate title similarity
            similarity = difflib.SequenceMatcher(
                None, 
                sold_title.lower(), 
                fs_post['title'].lower()
            ).ratio()
            
            # Check if title contains common FS indicators
            title_lower = fs_post['title'].lower()
            has_fs_indicator = any(indicator in title_lower for indicator in 
                                 ['for sale', 'wts', '[wts]', 'fs', '[fs]', 'selling'])
            
            if similarity > 0.8 and has_fs_indicator:
                if similarity > best_score:
                    best_score = similarity
                    best_match = fs_post
        
        return best_match
    
    def calculate_time_to_sell(self, sold_posts: pd.DataFrame, 
                              all_posts: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate time-to-sell for each SOLD post by finding matching FS posts
        
        Args:
            sold_posts: DataFrame of SOLD posts
            all_posts: DataFrame of all posts (including FS posts)
            
        Returns:
            DataFrame with time-to-sell information added
        """
        if sold_posts.empty or all_posts.empty:
            return sold_posts
            
        results = []
        
        for _, sold_row in sold_posts.iterrows():
            sold_post = sold_row.to_dict()
            
            # Find matching FS post
            fs_post = self.find_matching_fs_post(sold_post, all_posts)
            
            if fs_post:
                time_to_sell_hours = (sold_post['created_utc'] - fs_post['created_utc']) / 3600
                
                result = sold_post.copy()
                result['fs_post_id'] = fs_post['id']
                result['fs_post_title'] = fs_post['title']
                result['fs_post_created_utc'] = fs_post['created_utc']
                result['time_to_sell_hours'] = time_to_sell_hours
                result['time_to_sell_days'] = time_to_sell_hours / 24
                
                # Categorize speed
                if time_to_sell_hours < 24:
                    result['sale_speed'] = 'fast'
                elif time_to_sell_hours <= 7 * 24:  # 7 days
                    result['sale_speed'] = 'medium'
                else:
                    result['sale_speed'] = 'slow'
                    
                results.append(result)
            else:
                # Couldn't find matching FS post
                result = sold_post.copy()
                result['fs_post_id'] = None
                result['fs_post_title'] = None
                result['fs_post_created_utc'] = None
                result['time_to_sell_hours'] = None
                result['time_to_sell_days'] = None
                result['sale_speed'] = 'unknown'
                results.append(result)
        
        return pd.DataFrame(results)
    
    def process_all_data(self, raw_posts: List[Dict[str, Any]]) -> pd.DataFrame:
        """
        Complete data processing pipeline
        
        Args:
            raw_posts: List of raw post dictionaries
            
        Returns:
            Processed DataFrame with all features
        """
        logger.info("Starting data processing...")
        
        # Convert to DataFrame
        df = self.process_raw_posts(raw_posts)
        logger.info(f"Initial processing: {len(df)} posts")
        
        # Deduplicate
        df = self.deduplicate_posts(df)
        logger.info(f"After deduplication: {len(df)} posts")
        
        # Separate SOLD posts and other posts
        sold_posts = df[df['flair_text'].str.lower() == 'sold'].copy()
        other_posts = df[df['flair_text'].str.lower() != 'sold'].copy()
        
        logger.info(f"Found {len(sold_posts)} SOLD posts and {len(other_posts)} other posts")
        
        # Calculate time-to-sell for SOLD posts
        sold_with_tts = self.calculate_time_to_sell(sold_posts, other_posts)
        
        # Merge back with original data
        final_df = pd.merge(
            sold_with_tts, 
            df, 
            on='id', 
            how='left',
            suffixes=('', '_original')
        )
        
        # Clean up columns
        if 'title_original' in final_df.columns:
            final_df['title'] = final_df['title_original']
            final_df.drop('title_original', axis=1, inplace=True)
        
        logger.info(f"Final dataset: {len(final_df)} posts with time-to-sell data")
        
        return final_df

# Singleton instance
processor = None

def get_data_processor():
    """Get or create data processor instance"""
    global processor
    if processor is None:
        processor = DataProcessor()
    return processor

if __name__ == "__main__":
    # Test the processor
    test_posts = [
        {
            'id': 'test1',
            'title': '[WTS] Rolex Submariner - Mint Condition - $8000',
            'selftext': 'For sale is my Rolex Submariner in excellent condition.',
            'created_utc': 1700000000,
            'flair_text': 'SOLD',
            'upvotes': 25,
            'num_comments': 10,
            'url': 'https://imgur.com/a/abc123',
            'author': 'testuser',
            'crosspost_parent': None
        },
        {
            'id': 'test2', 
            'title': '[FS] Rolex Submariner - Excellent - $8500 OBO',
            'selftext': 'Selling my Rolex Submariner. Price is negotiable.',
            'created_utc': 1699900000,
            'flair_text': 'For Sale',
            'upvotes': 15,
            'num_comments': 5,
            'url': 'https://imgur.com/def456',
            'author': 'testuser',
            'crosspost_parent': None
        }
    ]
    
    processor = get_data_processor()
    df = processor.process_raw_posts(test_posts)
    print("Processed DataFrame:")
    print(df[['id', 'title', 'title_clean', 'has_price', 'image_count']])
    
    # Test time-to-sell calculation
    sold_posts = df[df['flair_text'].str.lower() == 'sold']
    all_posts = df
    
    if not sold_posts.empty:
        result = processor.calculate_time_to_sell(sold_posts, all_posts)
        print("\nTime-to-sell results:")
        print(result[['id', 'title', 'time_to_sell_hours', 'sale_speed']])
