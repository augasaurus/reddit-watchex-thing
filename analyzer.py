"""
Analysis module for Reddit Watch Exchange Analyzer
"""
import pandas as pd
import numpy as np
import re
import logging
from typing import List, Dict, Any, Tuple
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import chi2_contingency, spearmanr
import json

from config import config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load spaCy model (use medium if available, otherwise small)
try:
    nlp = spacy.load("en_core_web_md")
except OSError:
    logger.warning("en_core_web_md not found, loading en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

class WatchExchangeAnalyzer:
    """Analyze watch exchange data for patterns"""
    
    def __init__(self):
        self.nlp = nlp
        
        # Custom stopwords for watch analysis
        self.custom_stopwords = [
            'watch', 'watches', 'time', 'piece', 'one', 'two', 'also', 'would',
            'like', 'get', 'got', 'make', 'made', 'go', 'going', 'know', 'think',
            'see', 'seen', 'want', 'need', 'look', 'looking', 'back', 'well', 'much'
        ]
    
    def extract_ngrams(self, text: str, n: int = 2) -> List[str]:
        """Extract n-grams from text"""
        if pd.isna(text) or not text:
            return []
            
        words = text.split()
        if len(words) < n:
            return []
            
        ngrams = []
        for i in range(len(words) - n + 1):
            ngram = ' '.join(words[i:i+n])
            ngrams.append(ngram)
            
        return ngrams
    
    def analyze_keywords(self, df: pd.DataFrame, 
                         fast_threshold: float = 24.0,
                         slow_threshold: float = 168.0) -> Dict[str, Any]:
        """
        Analyze keywords and phrases that correlate with sale speed
        
        Args:
            df: DataFrame with processed posts
            fast_threshold: Maximum hours for fast sales
            slow_threshold: Minimum hours for slow sales
            
        Returns:
            Dictionary with keyword analysis results
        """
        logger.info("Starting keyword analysis...")
        
        # Filter for posts with time-to-sell data
        df = df[df['time_to_sell_hours'].notna()].copy()
        
        # Separate into fast, medium, slow sales
        fast_sales = df[df['time_to_sell_hours'] <= fast_threshold]
        slow_sales = df[df['time_to_sell_hours'] >= slow_threshold]
        
        logger.info(f"Fast sales (<{fast_threshold}h): {len(fast_sales)}")
        logger.info(f"Slow sales (>={slow_threshold}h): {len(slow_sales)}")
        
        if len(fast_sales) == 0 or len(slow_sales) == 0:
            logger.warning("Not enough data for keyword analysis")
            return {}
        
        # Combine title and body text
        fast_sales['combined_text'] = fast_sales['title_clean'] + ' ' + fast_sales['selftext_clean']
        slow_sales['combined_text'] = slow_sales['title_clean'] + ' ' + slow_sales['selftext_clean']
        
        # Extract n-grams for both groups
        fast_unigrams = []
        fast_bigrams = []
        fast_trigrams = []
        
        for text in fast_sales['combined_text']:
            fast_unigrams.extend(self.extract_ngrams(text, 1))
            fast_bigrams.extend(self.extract_ngrams(text, 2))
            fast_trigrams.extend(self.extract_ngrams(text, 3))
        
        slow_unigrams = []
        slow_bigrams = []
        slow_trigrams = []
        
        for text in slow_sales['combined_text']:
            slow_unigrams.extend(self.extract_ngrams(text, 1))
            slow_bigrams.extend(self.extract_ngrams(text, 2))
            slow_trigrams.extend(self.extract_ngrams(text, 3))
        
        # Count frequencies
        fast_uni_counts = Counter(fast_unigrams)
        slow_uni_counts = Counter(slow_unigrams)
        fast_bi_counts = Counter(fast_bigrams)
        slow_bi_counts = Counter(slow_bigrams)
        fast_tri_counts = Counter(fast_trigrams)
        slow_tri_counts = Counter(slow_trigrams)
        
        # Calculate TF-IDF for unigrams
        all_texts = list(fast_sales['combined_text']) + list(slow_sales['combined_text'])
        labels = ['fast'] * len(fast_sales) + ['slow'] * len(slow_sales)
        
        # Use TF-IDF to find distinguishing terms
        vectorizer = TfidfVectorizer(ngram_range=(1, 1), max_features=1000, 
                                    stop_words='english', min_df=2)
        
        try:
            tfidf_matrix = vectorizer.fit_transform(all_texts)
            feature_names = vectorizer.get_feature_names_out()
            
            # Calculate average TF-IDF scores for each class
            fast_indices = [i for i, label in enumerate(labels) if label == 'fast']
            slow_indices = [i for i, label in enumerate(labels) if label == 'slow']
            
            fast_tfidf_avg = np.mean(tfidf_matrix[fast_indices].toarray(), axis=0)
            slow_tfidf_avg = np.mean(tfidf_matrix[slow_indices].toarray(), axis=0)
            
            # Calculate difference and ratio
            tfidf_diff = fast_tfidf_avg - slow_tfidf_avg
            tfidf_ratio = np.zeros_like(fast_tfidf_avg)
            
            # Avoid division by zero
            mask = slow_tfidf_avg > 0
            tfidf_ratio[mask] = fast_tfidf_avg[mask] / slow_tfidf_avg[mask]
            tfidf_ratio[~mask] = float('inf') if fast_tfidf_avg[~mask] > 0 else 0
            
            # Create results for unigrams
            uni_results = []
            for i, feature in enumerate(feature_names):
                if tfidf_diff[i] > 0:  # More common in fast sales
                    uni_results.append({
                        'term': feature,
                        'n': 1,
                        'fast_count': fast_uni_counts.get(feature, 0),
                        'slow_count': slow_uni_counts.get(feature, 0),
                        'fast_freq': fast_uni_counts.get(feature, 0) / len(fast_unigrams) if fast_unigrams else 0,
                        'slow_freq': slow_uni_counts.get(feature, 0) / len(slow_unigrams) if slow_unigrams else 0,
                        'tfidf_diff': float(tfidf_diff[i]),
                        'tfidf_ratio': float(tfidf_ratio[i]),
                        'group': 'fast'
                    })
                elif tfidf_diff[i] < 0:  # More common in slow sales
                    uni_results.append({
                        'term': feature,
                        'n': 1,
                        'fast_count': fast_uni_counts.get(feature, 0),
                        'slow_count': slow_uni_counts.get(feature, 0),
                        'fast_freq': fast_uni_counts.get(feature, 0) / len(fast_unigrams) if fast_unigrams else 0,
                        'slow_freq': slow_uni_counts.get(feature, 0) / len(slow_unigrams) if slow_unigrams else 0,
                        'tfidf_diff': float(tfidf_diff[i]),
                        'tfidf_ratio': float(tfidf_ratio[i]),
                        'group': 'slow'
                    })
            
            # Sort by absolute TF-IDF difference
            uni_results.sort(key=lambda x: abs(x['tfidf_diff']), reverse=True)
            
        except Exception as e:
            logger.error(f"Error in TF-IDF analysis: {e}")
            uni_results = []
        
        # For bigrams and trigrams, use frequency ratio
        def get_ngram_results(fast_counts, slow_counts, n):
            results = []
            all_ngrams = set(fast_counts.keys()) | set(slow_counts.keys())
            
            for ngram in all_ngrams:
                fast_count = fast_counts.get(ngram, 0)
                slow_count = slow_counts.get(ngram, 0)
                
                if fast_count == 0 and slow_count == 0:
                    continue
                    
                total_fast = len(fast_unigrams) if n == 1 else len(fast_bigrams) if n == 2 else len(fast_trigrams)
                total_slow = len(slow_unigrams) if n == 1 else len(slow_bigrams) if n == 2 else len(slow_trigrams)
                
                fast_freq = fast_count / total_fast if total_fast > 0 else 0
                slow_freq = slow_count / total_slow if total_slow > 0 else 0
                
                # Calculate ratio (avoid division by zero)
                if slow_freq > 0:
                    ratio = fast_freq / slow_freq
                elif fast_freq > 0:
                    ratio = float('inf')
                else:
                    ratio = 0
                
                diff = fast_freq - slow_freq
                
                if fast_count > slow_count:
                    group = 'fast'
                elif slow_count > fast_count:
                    group = 'slow'
                else:
                    group = 'equal'
                
                results.append({
                    'term': ngram,
                    'n': n,
                    'fast_count': fast_count,
                    'slow_count': slow_count,
                    'fast_freq': fast_freq,
                    'slow_freq': slow_freq,
                    'freq_diff': diff,
                    'freq_ratio': ratio,
                    'group': group
                })
            
            # Sort by absolute frequency difference
            results.sort(key=lambda x: abs(x['freq_diff']), reverse=True)
            return results
        
        bi_results = get_ngram_results(fast_bi_counts, slow_bi_counts, 2)
        tri_results = get_ngram_results(fast_tri_counts, slow_tri_counts, 3)
        
        # Combine all results
        all_results = uni_results + bi_results + tri_results
        
        # Filter for watch-related terms and significant differences
        watch_related_terms = [
            'rolex', 'omega', 'seiko', 'tudor', 'tag', 'heuer', 'panerai', 'patek',
            'audemars', 'vacheron', 'lange', 'breguet', 'blancpain', 'cartier',
            'richard', 'mille', 'hublot', 'iwc', 'breitling', 'zenith', 'grand',
            'submariner', 'speedmaster', 'seamaster', 'datejust', 'daytona',
            'explorer', 'gmt', 'master', 'milgauss', 'yacht', 'cellini',
            'constellation', 'railmaster', 'seiko', 'skx', 'srp', 'sarx', 'presage',
            'prospex', 'alpinist', 'turtle', 'samurai', 'monster', 'cocktail',
            'mint', 'excellent', 'good', 'fair', 'poor', 'new', 'like', 'near',
            'used', 'vintage', 'antique', 'modern', 'recent', 'serviced', 'box',
            'papers', 'docs', 'warranty', 'original', 'oem', 'aftermarket',
            'price', 'priced', 'obro', 'obo', 'firm', 'negotiable', 'shipping',
            'shipped', 'conus', 'international', 'paypal', 'venmo', 'zelle', 'wire',
            'payment', 'condition', 'rare', 'limited', 'edition', 'special',
            'collector', 'investment', 'trade', 'trading', 'sold', 'sale', 'selling'
        ]
        
        # Filter results to include watch-related terms or significant differences
        significant_results = []
        for result in all_results:
            term = result['term']
            
            # Always include if significant difference
            if abs(result.get('tfidf_diff', result.get('freq_diff', 0))) > 0.01:
                significant_results.append(result)
            # Include watch-related terms
            elif any(brand in term for brand in watch_related_terms):
                significant_results.append(result)
        
        # Sort by significance
        significant_results.sort(key=lambda x: abs(x.get('tfidf_diff', x.get('freq_diff', 0))), reverse=True)
        
        # Get top 20 for each group
        fast_keywords = [r for r in significant_results if r['group'] == 'fast'][:20]
        slow_keywords = [r for r in significant_results if r['group'] == 'slow'][:20]
        
        results = {
            'fast_keywords': fast_keywords,
            'slow_keywords': slow_keywords,
            'all_keywords': significant_results[:50],  # Top 50 overall
            'fast_count': len(fast_sales),
            'slow_count': len(slow_sales),
            'fast_unigrams_total': len(fast_unigrams),
            'slow_unigrams_total': len(slow_unigrams)
        }
        
        logger.info("Keyword analysis completed")
        return results
    
    def analyze_structural_features(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze structural features of posts"""
        logger.info("Starting structural analysis...")
        
        df = df[df['time_to_sell_hours'].notna()].copy()
        
        # Title length analysis
        title_length_stats = {
            'mean': df['title_length'].mean(),
            'median': df['title_length'].median(),
            'std': df['title_length'].std(),
            'min': df['title_length'].min(),
            'max': df['title_length'].max()
        }
        
        # Correlation between title length and sale speed
        length_corr = df[['title_length', 'time_to_sell_hours']].corr().iloc[0, 1]
        
        # Emoji analysis
        emoji_stats = {
            'posts_with_emojis': len(df[df['has_emojis']]),
            'total_emojis': df['emoji_count'].sum(),
            'mean_emojis': df['emoji_count'].mean()
        }
        
        # Check if emojis correlate with faster sales
        emoji_vs_speed = df.groupby('has_emojis')['time_to_sell_hours'].mean()
        
        # Tag analysis
        tag_stats = {
            'posts_with_tags': len(df[df['has_tags']]),
            'posts_with_all_caps': len(df[df['has_all_caps']])
        }
        
        # Image count analysis
        image_stats = {
            'mean_images': df['image_count'].mean(),
            'median_images': df['image_count'].median(),
            'posts_with_images': len(df[df['has_images']])
        }
        
        # Price mention analysis
        price_stats = {
            'posts_with_price': len(df[df['has_price']]),
            'mean_price_mentions': df['price_mentions'].mean()
        }
        
        # Brand mention analysis
        brand_stats = {
            'mean_brands': df['brand_count'].mean(),
            'posts_with_brands': len(df[df['brand_count'] > 0])
        }
        
        # Correlation analysis
        correlations = {
            'title_length': length_corr,
            'emoji_count': df[['emoji_count', 'time_to_sell_hours']].corr().iloc[0, 1],
            'image_count': df[['image_count', 'time_to_sell_hours']].corr().iloc[0, 1],
            'price_mentions': df[['price_mentions', 'time_to_sell_hours']].corr().iloc[0, 1],
            'brand_count': df[['brand_count', 'time_to_sell_hours']].corr().iloc[0, 1],
            'upvotes': df[['upvotes', 'time_to_sell_hours']].corr().iloc[0, 1],
            'num_comments': df[['num_comments', 'time_to_sell_hours']].corr().iloc[0, 1]
        }
        
        # Image count impact
        image_impact = {}
        for img_count in sorted(df['image_count'].unique()):
            subset = df[df['image_count'] == img_count]
            if len(subset) > 0:
                image_impact[img_count] = {
                    'count': len(subset),
                    'mean_time_to_sell': subset['time_to_sell_hours'].mean(),
                    'median_time_to_sell': subset['time_to_sell_hours'].median()
                }
        
        # Price mention impact
        price_impact = {}
        for has_price in [True, False]:
            subset = df[df['has_price'] == has_price]
            if len(subset) > 0:
                price_impact[str(has_price)] = {
                    'count': len(subset),
                    'mean_time_to_sell': subset['time_to_sell_hours'].mean(),
                    'median_time_to_sell': subset['time_to_sell_hours'].median()
                }
        
        results = {
            'title_length': title_length_stats,
            'emoji_analysis': emoji_stats,
            'emoji_vs_speed': emoji_vs_speed.to_dict(),
            'tag_analysis': tag_stats,
            'image_analysis': image_stats,
            'image_impact': image_impact,
            'price_analysis': price_stats,
            'price_impact': price_impact,
            'brand_analysis': brand_stats,
            'correlations': correlations
        }
        
        logger.info("Structural analysis completed")
        return results
    
    def analyze_timing(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze timing patterns of posts"""
        logger.info("Starting timing analysis...")
        
        df = df[df['time_to_sell_hours'].notna()].copy()
        
        # Hour of day analysis
        hour_stats = df.groupby('hour')['time_to_sell_hours'].agg([
            'count', 'mean', 'median', 'std'
        ]).reset_index()
        
        # Day of week analysis
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        day_stats = df.groupby('day_of_week')['time_to_sell_hours'].agg([
            'count', 'mean', 'median', 'std'
        ]).reindex(day_order).reset_index()
        
        # Month analysis
        month_stats = df.groupby('month')['time_to_sell_hours'].agg([
            'count', 'mean', 'median', 'std'
        ]).reset_index()
        
        # Find best and worst times
        best_hour = hour_stats.loc[hour_stats['mean'].idxmin()]
        worst_hour = hour_stats.loc[hour_stats['mean'].idxmax()]
        
        best_day = day_stats.loc[day_stats['mean'].idxmin()]
        worst_day = day_stats.loc[day_stats['mean'].idxmax()]
        
        # Create heatmap data
        heatmap_data = df.pivot_table(
            values='time_to_sell_hours', 
            index='day_of_week', 
            columns='hour', 
            aggfunc='mean'
        ).reindex(day_order)
        
        results = {
            'hour_stats': hour_stats.to_dict('records'),
            'day_stats': day_stats.to_dict('records'),
            'month_stats': month_stats.to_dict('records'),
            'best_hour': best_hour.to_dict(),
            'worst_hour': worst_hour.to_dict(),
            'best_day': best_day.to_dict(),
            'worst_day': worst_day.to_dict(),
            'heatmap_data': heatmap_data.to_dict()
        }
        
        logger.info("Timing analysis completed")
        return results
    
    def analyze_engagement(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze engagement metrics"""
        logger.info("Starting engagement analysis...")
        
        df = df[df['time_to_sell_hours'].notna()].copy()
        
        # Upvote analysis
        upvote_stats = df.groupby('sale_speed')['upvotes'].agg([
            'count', 'mean', 'median', 'std', 'min', 'max'
        ]).reset_index()
        
        # Comment analysis
        comment_stats = df.groupby('sale_speed')['num_comments'].agg([
            'count', 'mean', 'median', 'std', 'min', 'max'
        ]).reset_index()
        
        # Correlation between engagement and sale speed
        engagement_corr = {
            'upvotes': df[['upvotes', 'time_to_sell_hours']].corr().iloc[0, 1],
            'num_comments': df[['num_comments', 'time_to_sell_hours']].corr().iloc[0, 1],
            'total_engagement': df[['total_engagement', 'time_to_sell_hours']].corr().iloc[0, 1]
        }
        
        # Add total engagement
        df['total_engagement'] = df['upvotes'] + df['num_comments']
        
        # Engagement impact on sale speed
        engagement_impact = df.groupby('sale_speed')['total_engagement'].agg([
            'count', 'mean', 'median'
        ]).reset_index()
        
        results = {
            'upvote_stats': upvote_stats.to_dict('records'),
            'comment_stats': comment_stats.to_dict('records'),
            'engagement_correlation': engagement_corr,
            'engagement_impact': engagement_impact.to_dict('records')
        }
        
        logger.info("Engagement analysis completed")
        return results
    
    def get_fastest_selling_posts(self, df: pd.DataFrame, n: int = 5) -> List[Dict[str, Any]]:
        """Get the fastest selling posts"""
        df = df[df['time_to_sell_hours'].notna()].copy()
        
        # Sort by time_to_sell_hours ascending
        fastest = df.sort_values('time_to_sell_hours').head(n)
        
        results = []
        for _, row in fastest.iterrows():
            results.append({
                'id': row['id'],
                'title': row['title'],
                'selftext': row['selftext'],
                'time_to_sell_hours': float(row['time_to_sell_hours']),
                'time_to_sell_days': float(row['time_to_sell_days']),
                'author': row['author'],
                'created_dt': str(row['created_dt']),
                'upvotes': int(row['upvotes']),
                'num_comments': int(row['num_comments']),
                'url': row['url']
            })
        
        return results
    
    def generate_visualizations(self, df: pd.DataFrame, output_dir: str = None) -> None:
        """Generate visualizations for the analysis"""
        output_dir = output_dir or config.OUTPUT_DIR
        
        logger.info("Generating visualizations...")
        
        df = df[df['time_to_sell_hours'].notna()].copy()
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
        # 1. Sale speed distribution
        plt.figure(figsize=(10, 6))
        sns.histplot(df['time_to_sell_hours'], bins=50, kde=True)
        plt.title('Distribution of Time to Sell (Hours)')
        plt.xlabel('Time to Sell (Hours)')
        plt.ylabel('Number of Posts')
        plt.xlim(0, df['time_to_sell_hours'].quantile(0.95))
        plt.savefig(f'{output_dir}/time_to_sell_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Sale speed by category
        plt.figure(figsize=(8, 6))
        speed_counts = df['sale_speed'].value_counts()
        sns.barplot(x=speed_counts.index, y=speed_counts.values)
        plt.title('Number of Posts by Sale Speed Category')
        plt.xlabel('Sale Speed')
        plt.ylabel('Count')
        plt.savefig(f'{output_dir}/sale_speed_categories.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Title length vs time to sell
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=df, x='title_length', y='time_to_sell_hours', alpha=0.6)
        plt.title('Title Length vs Time to Sell')
        plt.xlabel('Title Length (Characters)')
        plt.ylabel('Time to Sell (Hours)')
        plt.ylim(0, df['time_to_sell_hours'].quantile(0.95))
        plt.savefig(f'{output_dir}/title_length_vs_time.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Image count impact
        plt.figure(figsize=(10, 6))
        image_impact = df.groupby('image_count')['time_to_sell_hours'].mean().reset_index()
        sns.barplot(data=image_impact, x='image_count', y='time_to_sell_hours')
        plt.title('Average Time to Sell by Image Count')
        plt.xlabel('Number of Images')
        plt.ylabel('Average Time to Sell (Hours)')
        plt.savefig(f'{output_dir}/image_count_impact.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 5. Price mention impact
        plt.figure(figsize=(8, 6))
        price_impact = df.groupby('has_price')['time_to_sell_hours'].mean().reset_index()
        price_impact['has_price'] = price_impact['has_price'].map({True: 'With Price', False: 'Without Price'})
        sns.barplot(data=price_impact, x='has_price', y='time_to_sell_hours')
        plt.title('Average Time to Sell: Price in Title')
        plt.xlabel('Price Mention in Title')
        plt.ylabel('Average Time to Sell (Hours)')
        plt.savefig(f'{output_dir}/price_mention_impact.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 6. Hour of day heatmap
        plt.figure(figsize=(12, 6))
        hour_day = df.groupby(['day_of_week', 'hour'])['time_to_sell_hours'].mean().unstack()
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        hour_day = hour_day.reindex(day_order)
        sns.heatmap(hour_day, cmap='YlOrRd', annot=True, fmt='.1f')
        plt.title('Average Time to Sell by Day and Hour (UTC)')
        plt.xlabel('Hour of Day (UTC)')
        plt.ylabel('Day of Week')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/day_hour_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 7. Brand distribution in fast sales
        fast_sales = df[df['time_to_sell_hours'] <= 24]
        if not fast_sales.empty:
            all_brands = []
            for brands in fast_sales['brands_mentioned']:
                all_brands.extend(brands)
            
            if all_brands:
                brand_counts = Counter(all_brands)
                top_brands = dict(brand_counts.most_common(10))
                
                plt.figure(figsize=(10, 6))
                sns.barplot(x=list(top_brands.values()), y=list(top_brands.keys()))
                plt.title('Top 10 Brands in Fast Sales (<24 hours)')
                plt.xlabel('Count')
                plt.ylabel('Brand')
                plt.tight_layout()
                plt.savefig(f'{output_dir}/fast_sales_brands.png', dpi=300, bbox_inches='tight')
                plt.close()
        
        # 8. Engagement vs time to sell
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=df, x='upvotes', y='time_to_sell_hours', alpha=0.6)
        plt.title('Upvotes vs Time to Sell')
        plt.xlabel('Upvotes')
        plt.ylabel('Time to Sell (Hours)')
        plt.ylim(0, df['time_to_sell_hours'].quantile(0.95))
        plt.savefig(f'{output_dir}/upvotes_vs_time.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("Visualizations generated")
    
    def generate_word_clouds(self, df: pd.DataFrame, output_dir: str = None) -> None:
        """Generate word clouds for fast vs slow sales"""
        output_dir = output_dir or config.OUTPUT_DIR
        
        logger.info("Generating word clouds...")
        
        df = df[df['time_to_sell_hours'].notna()].copy()
        
        # Separate fast and slow sales
        fast_sales = df[df['time_to_sell_hours'] <= 24]
        slow_sales = df[df['time_to_sell_hours'] >= 168]  # 7 days
        
        if fast_sales.empty or slow_sales.empty:
            logger.warning("Not enough data for word clouds")
            return
        
        # Combine text
        fast_text = ' '.join(fast_sales['title_clean']) + ' ' + ' '.join(fast_sales['selftext_clean'])
        slow_text = ' '.join(slow_sales['title_clean']) + ' ' + ' '.join(slow_sales['selftext_clean'])
        
        # Generate word clouds
        def generate_cloud(text, filename, title):
            wordcloud = WordCloud(width=800, height=400, 
                                 background_color='white',
                                 colormap='viridis',
                                 max_words=100).generate(text)
            
            plt.figure(figsize=(12, 6))
            plt.imshow(wordcloud, interpolation='bilinear')
            plt.title(title, fontsize=16)
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(f'{output_dir}/{filename}', dpi=300, bbox_inches='tight')
            plt.close()
        
        generate_cloud(fast_text, 'fast_sales_wordcloud.png', 'Fast Sales (<24 hours) - Word Cloud')
        generate_cloud(slow_text, 'slow_sales_wordcloud.png', 'Slow Sales (>7 days) - Word Cloud')
        
        logger.info("Word clouds generated")
    
    def analyze_all(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Run all analysis methods"""
        logger.info("Starting comprehensive analysis...")
        
        results = {
            'timestamp': datetime.utcnow().isoformat(),
            'total_posts': len(df),
            'posts_with_tts': len(df[df['time_to_sell_hours'].notna()]),
            'analysis_period_start': df['created_dt'].min().isoformat() if not df.empty else None,
            'analysis_period_end': df['created_dt'].max().isoformat() if not df.empty else None
        }
        
        # Run all analyses
        results['keywords'] = self.analyze_keywords(df)
        results['structure'] = self.analyze_structural_features(df)
        results['timing'] = self.analyze_timing(df)
        results['engagement'] = self.analyze_engagement(df)
        results['fastest_posts'] = self.get_fastest_selling_posts(df, 5)
        
        # Generate visualizations
        self.generate_visualizations(df)
        self.generate_word_clouds(df)
        
        logger.info("Comprehensive analysis completed")
        return results

# Singleton instance
analyzer = None

def get_analyzer():
    """Get or create analyzer instance"""
    global analyzer
    if analyzer is None:
        analyzer = WatchExchangeAnalyzer()
    return analyzer

if __name__ == "__main__":
    # Test the analyzer with sample data
    import pandas as pd
    from datetime import datetime, timedelta
    
    # Create sample data
    data = {
        'id': ['post1', 'post2', 'post3', 'post4'],
        'title': [
            '[WTS] Rolex Submariner - Mint - $8000',
            '[FS] Omega Speedmaster - Excellent Condition',
            '[WTS] Seiko SKX007 - Like New - $300',
            '[SOLD] Tudor Black Bay - Serviced'
        ],
        'selftext': [
            'For sale is my Rolex Submariner in mint condition with box and papers.',
            'Selling my Omega Speedmaster. Excellent condition, recently serviced.',
            'Seiko SKX007 for sale. Like new condition, comes with original bracelet.',
            'Tudor Black Bay sold. Thank you for the quick sale!'
        ],
        'created_utc': [
            int((datetime.utcnow() - timedelta(hours=12)).timestamp()),
            int((datetime.utcnow() - timedelta(hours=24)).timestamp()),
            int((datetime.utcnow() - timedelta(hours=6)).timestamp()),
            int(datetime.utcnow().timestamp())
        ],
        'flair_text': ['For Sale', 'For Sale', 'For Sale', 'SOLD'],
        'upvotes': [25, 15, 8, 12],
        'num_comments': [10, 5, 3, 4],
        'url': ['https://imgur.com/a/abc', 'https://imgur.com/b/def', 'https://imgur.com/c/ghi', 'https://imgur.com/d/jkl'],
        'author': ['user1', 'user1', 'user2', 'user1'],
        'title_clean': [
            'wts rolex submariner mint 8000',
            'fs omega speedmaster excellent condition',
            'wts seiko skx007 like new 300',
            'sold tudor black bay serviced'
        ],
        'selftext_clean': [
            'sale rolex submariner mint condition box papers',
            'selling omega speedmaster excellent condition recently serviced',
            'seiko skx007 sale like new condition original bracelet',
            'tudor black bay sold thank quick sale'
        ],
        'image_count': [3, 2, 1, 0],
        'has_price': [True, False, True, False],
        'price_mentions': [1, 0, 1, 0],
        'emoji_count': [0, 0, 0, 0],
        'has_emojis': [False, False, False, False],
        'title_length': [35, 40, 30, 25],
        'title_word_count': [6, 5, 6, 4],
        'has_all_caps': [False, False, False, False],
        'has_tags': [True, True, True, False],
        'brands_mentioned': [['rolex'], ['omega'], ['seiko'], ['tudor']],
        'brand_count': [1, 1, 1, 1],
        'created_dt': [
            datetime.utcnow() - timedelta(hours=12),
            datetime.utcnow() - timedelta(hours=24),
            datetime.utcnow() - timedelta(hours=6),
            datetime.utcnow()
        ],
        'hour': [14, 12, 18, 20],
        'day_of_week': ['Monday', 'Sunday', 'Monday', 'Monday'],
        'day_of_month': [15, 14, 15, 15],
        'month': ['January', 'January', 'January', 'January']
    }
    
    df = pd.DataFrame(data)
    
    # Add time-to-sell data
    df['time_to_sell_hours'] = [12.0, None, 6.0, 0.5]
    df['time_to_sell_days'] = [0.5, None, 0.25, 0.020833]
    df['sale_speed'] = ['medium', None, 'fast', 'fast']
    df['fs_post_id'] = [None, None, None, 'post3']
    
    analyzer = get_analyzer()
    results = analyzer.analyze_keywords(df)
    
    print("Keyword Analysis Results:")
    print(f"Fast keywords: {len(results.get('fast_keywords', []))}")
    print(f"Slow keywords: {len(results.get('slow_keywords', []))}")
    
    if results.get('fast_keywords'):
        print("\nTop Fast Keywords:")
        for kw in results['fast_keywords'][:5]:
            print(f"  {kw['term']}: {kw.get('fast_freq', 0):.4f} vs {kw.get('slow_freq', 0):.4f}")
