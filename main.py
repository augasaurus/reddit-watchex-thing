#!/usr/bin/env python3
"""
Main pipeline for Reddit Watch Exchange Analyzer

This script fetches posts from r/watchexchange, processes the data,
performs analysis, and generates a comprehensive report.
"""
import os
import sys
import logging
import time
import json
from datetime import datetime
import pandas as pd

# Import local modules
from config import config, validate_config
from reddit_client import get_reddit_client
from data_processor import get_data_processor
from analyzer import get_analyzer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f"{config.OUTPUT_DIR}/analyzer.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def save_data(df: pd.DataFrame, filename: str, index: bool = False) -> str:
    """Save DataFrame to CSV file"""
    filepath = os.path.join(config.OUTPUT_DIR, filename)
    df.to_csv(filepath, index=index)
    logger.info(f"Saved data to {filepath}")
    return filepath

def save_json(data: dict, filename: str) -> str:
    """Save data to JSON file"""
    filepath = os.path.join(config.OUTPUT_DIR, filename)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, default=str, ensure_ascii=False)
    logger.info(f"Saved JSON to {filepath}")
    return filepath

def generate_markdown_report(results: dict, df: pd.DataFrame) -> str:
    """Generate comprehensive markdown report"""
    logger.info("Generating markdown report...")
    
    report = f"""# Reddit Watch Exchange Analysis Report

**Generated:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}
**Analysis Period:** {results.get('analysis_period_start', 'N/A')} to {results.get('analysis_period_end', 'N/A')}
**Total Posts Analyzed:** {results.get('total_posts', 0)}
**Posts with Time-to-Sell Data:** {results.get('posts_with_tts', 0)}

---

## 📊 Executive Summary

This report analyzes {results.get('total_posts', 0)} posts from r/watchexchange over the last {config.MONTHS_BACK} months, focusing on patterns that correlate with faster sales. The analysis identifies keywords, structural features, timing, and engagement factors that influence how quickly watches sell.

### Key Findings

- **Fast Sales (<24h):** {results.get('keywords', {}).get('fast_count', 0)} posts
- **Slow Sales (>7 days):** {results.get('keywords', {}).get('slow_count', 0)} posts
- **Average Time to Sell:** {df['time_to_sell_hours'].mean():.1f} hours
- **Median Time to Sell:** {df['time_to_sell_hours'].median():.1f} hours

---

## 🔍 Keyword Analysis

### Top 20 Keywords for Fast Sales (<24 hours)

| Rank | Keyword | Fast Freq | Slow Freq | Ratio |
|------|---------|-----------|-----------|-------|
"
    
    # Add fast keywords table
    fast_keywords = results.get('keywords', {}).get('fast_keywords', [])[:20]
    for i, kw in enumerate(fast_keywords, 1):
        fast_freq = kw.get('fast_freq', 0)
        slow_freq = kw.get('slow_freq', 0)
        ratio = kw.get('freq_ratio', kw.get('tfidf_ratio', 0))
        report += f"| {i} | {kw['term']} | {fast_freq:.4f} | {slow_freq:.4f} | {ratio:.2f} |
"
    
    report += """
### Top 20 Keywords for Slow Sales (>7 days)

| Rank | Keyword | Fast Freq | Slow Freq | Ratio |
|------|---------|-----------|-----------|-------|
"""
    
    # Add slow keywords table
    slow_keywords = results.get('keywords', {}).get('slow_keywords', [])[:20]
    for i, kw in enumerate(slow_keywords, 1):
        fast_freq = kw.get('fast_freq', 0)
        slow_freq = kw.get('slow_freq', 0)
        ratio = kw.get('freq_ratio', kw.get('tfidf_ratio', 0))
        report += f"| {i} | {kw['term']} | {fast_freq:.4f} | {slow_freq:.4f} | {ratio:.2f} |
"
    
    report += """
### Key Insights from Keywords

**Fast Sales Patterns:**
- """
    
    # Extract insights from fast keywords
    fast_terms = [kw['term'] for kw in fast_keywords[:10]]
    if 'price' in fast_terms or any('$' in term for term in fast_terms):
        report += "- Posts mentioning specific prices tend to sell faster\n"
    if any(brand in fast_terms for brand in ['rolex', 'omega', 'seiko', 'tudor']):
        report += "- Popular brands like Rolex, Omega, and Seiko move quickly\n"
    if any(cond in fast_terms for cond in ['mint', 'excellent', 'new']):
        report += "- Watches in excellent/mint condition sell faster\n"
    
    report += "\n**Slow Sales Patterns:**\n"
    slow_terms = [kw['term'] for kw in slow_keywords[:10]]
    if any(term in slow_terms for term in ['rare', 'vintage', 'collector']):
        report += "- Rare and vintage pieces may take longer to find the right buyer\n"
    if any(term in slow_terms for term in ['trade', 'trading']):
        report += "- Trade-focused posts may have slower conversion\n"
    
    report += """
---

## 🏗️ Structural Analysis

### Title Characteristics

**Title Length Impact:**
- Average title length: {results.get('structure', {}).get('title_length', {}).get('mean', 0):.1f} characters
- Correlation with sale speed: {results.get('structure', {}).get('correlations', {}).get('title_length', 0):.3f}

**Optimal Title Structure:**
Based on analysis of fast-selling posts, the optimal title structure appears to be:
```
[WTS] Brand Model - Condition - Price - Shipping Location
```

### Image Impact

| Images | Posts | Avg Time to Sell (hours) | Median Time to Sell |
|--------|-------|-------------------------|---------------------|
"""
    
    image_impact = results.get('structure', {}).get('image_impact', {})
    for img_count, data in sorted(image_impact.items()):
        report += f"| {img_count} | {data['count']} | {data['mean_time_to_sell']:.1f} | {data['median_time_to_sell']:.1f} |
"
    
    report += """
**Key Finding:** """
    
    # Find best image count
    if image_impact:
        best_img = min(image_impact.items(), key=lambda x: x[1]['mean_time_to_sell'])
        worst_img = max(image_impact.items(), key=lambda x: x[1]['mean_time_to_sell'])
        if best_img[0] != worst_img[0]:
            improvement = ((worst_img[1]['mean_time_to_sell'] - best_img[1]['mean_time_to_sell']) / 
                          worst_img[1]['mean_time_to_sell']) * 100
            report += f"Posts with {best_img[0]} images sell {improvement:.0f}% faster than posts with {worst_img[0]} images.\n"
    
    report += """
### Price Mention Impact

| Price in Title | Posts | Avg Time to Sell (hours) |
|----------------|-------|-------------------------|
"""
    
    price_impact = results.get('structure', {}).get('price_impact', {})
    for has_price, data in price_impact.items():
        price_label = "Yes" if has_price == "True" else "No"
        report += f"| {price_label} | {data['count']} | {data['mean_time_to_sell']:.1f} |
"
    
    report += """
**Key Finding:** """
    
    if price_impact:
        with_price = price_impact.get('True', {}).get('mean_time_to_sell', 0)
        without_price = price_impact.get('False', {}).get('mean_time_to_sell', 0)
        if with_price > 0 and without_price > 0:
            improvement = ((without_price - with_price) / without_price) * 100
            report += f"Including price in title reduces time-to-sell by {improvement:.0f}%.\n"
    
    report += """
### Emoji Usage

- Posts with emojis: {results.get('structure', {}).get('emoji_analysis', {}).get('posts_with_emojis', 0)}
- Average emojis per post: {results.get('structure', {}).get('emoji_analysis', {}).get('mean_emojis', 0):.2f}

| Has Emojis | Avg Time to Sell (hours) |
|------------|-------------------------|
"""
    
    emoji_vs_speed = results.get('structure', {}).get('emoji_vs_speed', {})
    for has_emoji, time in emoji_vs_speed.items():
        emoji_label = "Yes" if has_emoji else "No"
        report += f"| {emoji_label} | {time:.1f} |
"
    
    report += """
---

## 🕐 Timing Analysis

### Best Times to Post

**Best Hour (UTC):** {results.get('timing', {}).get('best_hour', {}).get('hour', 'N/A')}:00
- Average time to sell: {results.get('timing', {}).get('best_hour', {}).get('mean', 0):.1f} hours
- Number of posts: {results.get('timing', {}).get('best_hour', {}).get('count', 0)}

**Worst Hour (UTC):** {results.get('timing', {}).get('worst_hour', {}).get('hour', 'N/A')}:00
- Average time to sell: {results.get('timing', {}).get('worst_hour', {}).get('mean', 0):.1f} hours

**Best Day:** {results.get('timing', {}).get('best_day', {}).get('day_of_week', 'N/A')}
- Average time to sell: {results.get('timing', {}).get('best_day', {}).get('mean', 0):.1f} hours

**Worst Day:** {results.get('timing', {}).get('worst_day', {}).get('day_of_week', 'N/A')}
- Average time to sell: {results.get('timing', {}).get('worst_day', {}).get('mean', 0):.1f} hours

### Hourly Performance

| Hour (UTC) | Posts | Avg Time to Sell (h) | Median Time to Sell |
|------------|-------|---------------------|---------------------|
"""
    
    hour_stats = results.get('timing', {}).get('hour_stats', [])[:24]  # Limit to 24 hours
    for stat in hour_stats:
        report += f"| {stat['hour']}:00 | {stat['count']} | {stat['mean']:.1f} | {stat['median']:.1f} |
"
    
    report += """
### Daily Performance

| Day | Posts | Avg Time to Sell (h) | Median Time to Sell |
|-----|-------|---------------------|---------------------|
"""
    
    day_stats = results.get('timing', {}).get('day_stats', [])
    for stat in day_stats:
        report += f"| {stat['day_of_week']} | {stat['count']} | {stat['mean']:.1f} | {stat['median']:.1f} |
"
    
    report += """
---

## 💬 Engagement Analysis

### Upvotes and Comments Impact

| Sale Speed | Count | Avg Upvotes | Median Upvotes | Avg Comments |
|------------|-------|-------------|----------------|--------------|
"""
    
    engagement_impact = results.get('engagement', {}).get('engagement_impact', [])
    for stat in engagement_impact:
        report += f"| {stat['sale_speed']} | {stat['count']} | {stat['mean']:.1f} | {stat['median']:.0f} | {stat['mean']:.1f} |
"
    
    report += """
### Correlation with Sale Speed

| Metric | Correlation |
|--------|-------------|
| Upvotes | {results.get('engagement', {}).get('engagement_correlation', {}).get('upvotes', 0):.3f} |
| Comments | {results.get('engagement', {}).get('engagement_correlation', {}).get('num_comments', 0):.3f} |
| Total Engagement | {results.get('engagement', {}).get('engagement_correlation', {}).get('total_engagement', 0):.3f} |

**Key Finding:** """
    
    upvote_corr = results.get('engagement', {}).get('engagement_correlation', {}).get('upvotes', 0)
    if upvote_corr < 0:
        report += f"Higher upvotes correlate with faster sales (r = {upvote_corr:.3f})\n"
    elif upvote_corr > 0:
        report += f"Higher upvotes correlate with slower sales (r = {upvote_corr:.3f})\n"
    else:
        report += "No significant correlation between upvotes and sale speed\n"
    
    report += """
---

## 🚀 Fastest Selling Posts

Here are the 5 fastest selling posts from our analysis:

"""
    
    fastest_posts = results.get('fastest_posts', [])[:5]
    for i, post in enumerate(fastest_posts, 1):
        report += f"### {i}. {post['title']}\n\n"
        report += f"- **Time to Sell:** {post['time_to_sell_hours']:.1f} hours ({post['time_to_sell_days']:.2f} days)\n"
        report += f"- **Author:** {post['author']}\n"
        report += f"- **Posted:** {post['created_dt']}\n"
        report += f"- **Upvotes:** {post['upvotes']} | **Comments:** {post['num_comments']}\n"
        report += f"- **URL:** {post['url']}\n\n"
        report += f"**Post Body:**\n\n{post['selftext']}\n\n"
        report += "---\n\n"
    
    report += """## 📈 Recommendations

Based on our analysis, here are actionable recommendations for selling watches faster on r/watchexchange:

### ✅ Do This

1. **Include Price in Title:** Posts with clear pricing information sell significantly faster.
2. **Use High-Quality Images:** Posts with 3+ images tend to sell quicker.
3. **Post at Optimal Times:** Consider posting during peak hours (typically evenings UTC).
4. **Use Clear, Descriptive Titles:** Include brand, model, condition, and price.
5. **Mention Condition Clearly:** Terms like "mint", "excellent", and "like new" correlate with faster sales.

### ❌ Avoid This

1. **Vague Pricing:** Posts without clear pricing take longer to sell.
2. **Poor Quality Images:** Posts with few or no images sell slower.
3. **Overly Long Titles:** Keep titles concise and informative.
4. **Posting at Off-Peak Times:** Avoid posting during low-activity hours.

### 🎯 Optimal Post Template

```
[WTS] Brand Model Reference - Condition - Price - Shipping Location

Detailed description including:
- Specific model reference number
- Condition details (mint, excellent, etc.)
- Price and payment methods accepted
- Shipping information (CONUS, international, etc.)
- What's included (box, papers, warranty, etc.)
- High-quality images (3+)
- Contact information
```

---

## 📊 Data Summary

### Dataset Statistics

- **Total Posts Collected:** {results.get('total_posts', 0)}
- **SOLD Posts:** {len(df[df['flair_text'].str.lower() == 'sold'])}
- **Posts with Time-to-Sell Data:** {results.get('posts_with_tts', 0)}
- **Average Time to Sell:** {df['time_to_sell_hours'].mean():.1f} hours
- **Median Time to Sell:** {df['time_to_sell_hours'].median():.1f} hours
- **Fast Sales (<24h):** {len(df[df['sale_speed'] == 'fast'])} ({len(df[df['sale_speed'] == 'fast']) / len(df[df['sale_speed'].notna()]) * 100:.1f}%)
- **Medium Sales (24h-7d):** {len(df[df['sale_speed'] == 'medium'])} ({len(df[df['sale_speed'] == 'medium']) / len(df[df['sale_speed'].notna()]) * 100:.1f}%)
- **Slow Sales (>7d):** {len(df[df['sale_speed'] == 'slow'])} ({len(df[df['sale_speed'] == 'slow']) / len(df[df['sale_speed'].notna()]) * 100:.1f}%)

### Data Files Generated

- Raw data: `{config.RAW_DATA_FILE}`
- Cleaned data: `{config.CLEAN_DATA_FILE}`
- Full analysis results: `analysis_results.json`

---

*This report was generated automatically by the Reddit Watch Exchange Analyzer.*
*For questions or issues, please refer to the project documentation.*
"""
    
    return report

def save_report(report: str, filename: str = None) -> str:
    """Save markdown report to file"""
    filename = filename or config.REPORT_FILE
    filepath = os.path.join(config.OUTPUT_DIR, filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(report)
    
    logger.info(f"Report saved to {filepath}")
    return filepath

def run_full_analysis():
    """Run the complete analysis pipeline"""
    logger.info("Starting Reddit Watch Exchange Analysis...")
    logger.info(f"Analyzing r/{config.SUBREDDIT} for the last {config.MONTHS_BACK} months")
    
    try:
        # Step 1: Initialize components
        validate_config()
        reddit_client = get_reddit_client()
        processor = get_data_processor()
        analyzer = get_analyzer()
        
        # Step 2: Fetch data
        logger.info("Fetching posts from Reddit...")
        start_time = time.time()
        
        # Fetch all posts first
        all_posts = reddit_client.fetch_subreddit_posts(
            subreddit_name=config.SUBREDDIT,
            start_time=config.start_timestamp,
            end_time=config.end_timestamp
        )
        
        fetch_time = time.time() - start_time
        logger.info(f"Fetched {len(all_posts)} posts in {fetch_time:.1f} seconds")
        
        if not all_posts:
            logger.warning("No posts fetched. Check your Reddit API credentials and subreddit name.")
            return
        
        # Step 3: Process data
        logger.info("Processing data...")
        start_time = time.time()
        
        # Process all posts
        all_df = processor.process_raw_posts(all_posts)
        
        # Save raw data
        save_data(pd.DataFrame(all_posts), config.RAW_DATA_FILE)
        
        # Process SOLD posts with time-to-sell calculation
        sold_posts = [p for p in all_posts if p.get('flair_text', '').lower() == 'sold']
        other_posts = [p for p in all_posts if p.get('flair_text', '').lower() != 'sold']
        
        logger.info(f"Found {len(sold_posts)} SOLD posts and {len(other_posts)} other posts")
        
        # Convert to DataFrames for processing
        sold_df = processor.process_raw_posts(sold_posts)
        other_df = processor.process_raw_posts(other_posts)
        
        # Calculate time-to-sell
        final_df = processor.calculate_time_to_sell(sold_df, other_df)
        
        # Save cleaned data
        save_data(final_df, config.CLEAN_DATA_FILE)
        
        process_time = time.time() - start_time
        logger.info(f"Data processing completed in {process_time:.1f} seconds")
        
        # Step 4: Run analysis
        logger.info("Running analysis...")
        start_time = time.time()
        
        results = analyzer.analyze_all(final_df)
        
        analysis_time = time.time() - start_time
        logger.info(f"Analysis completed in {analysis_time:.1f} seconds")
        
        # Step 5: Save results
        save_json(results, 'analysis_results.json')
        
        # Step 6: Generate and save report
        report = generate_markdown_report(results, final_df)
        save_report(report)
        
        logger.info("Analysis pipeline completed successfully!")
        logger.info(f"Results saved to {config.OUTPUT_DIR}/")
        logger.info(f"Total execution time: {time.time() - start_time:.1f} seconds")
        
        return results, final_df
        
    except Exception as e:
        logger.error(f"Error in analysis pipeline: {e}", exc_info=True)
        raise

def main():
    """Main entry point"""
    try:
        # Run full analysis
        results, df = run_full_analysis()
        
        # Print summary
        print("\n" + "="*60)
        print("ANALYSIS COMPLETE!")
        print("="*60)
        print(f"Total posts analyzed: {len(df)}")
        print(f"Posts with time-to-sell data: {len(df[df['time_to_sell_hours'].notna()])}")
        print(f"Average time to sell: {df['time_to_sell_hours'].mean():.1f} hours")
        print(f"Fast sales (<24h): {len(df[df['sale_speed'] == 'fast'])}")
        print(f"Slow sales (>7d): {len(df[df['sale_speed'] == 'slow'])}")
        print(f"\nResults saved to: {config.OUTPUT_DIR}/")
        print(f"Main report: {config.REPORT_FILE}")
        print("="*60)
        
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
