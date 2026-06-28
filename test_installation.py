#!/usr/bin/env python3
"""
Test script to verify installation and basic functionality
"""
import sys
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_imports():
    """Test that all required modules can be imported"""
    logger.info("Testing imports...")
    
    required_modules = [
        'praw',
        'pandas',
        'numpy',
        'spacy',
        'matplotlib',
        'seaborn',
        'sklearn',
        'wordcloud',
        'python-dotenv',
        'requests',
        'beautifulsoup4'
    ]
    
    missing_modules = []
    for module in required_modules:
        try:
            __import__(module)
            logger.info(f"✓ {module} imported successfully")
        except ImportError as e:
            missing_modules.append(module)
            logger.error(f"✗ {module} import failed: {e}")
    
    if missing_modules:
        logger.error(f"Missing modules: {', '.join(missing_modules)}")
        logger.info("Install missing modules with: pip install " + " ".join(missing_modules))
        return False
    
    return True

def test_spacy_model():
    """Test that spaCy model is available"""
    logger.info("Testing spaCy model...")
    
    try:
        import spacy
        
        # Try to load medium model first
        try:
            nlp = spacy.load("en_core_web_md")
            logger.info("✓ en_core_web_md loaded successfully")
            return True
        except OSError:
            # Fall back to small model
            try:
                nlp = spacy.load("en_core_web_sm")
                logger.info("✓ en_core_web_sm loaded successfully")
                logger.warning("For better performance, install en_core_web_md: python -m spacy download en_core_web_md")
                return True
            except OSError:
                logger.error("✗ No spaCy model found")
                logger.info("Install a spaCy model with: python -m spacy download en_core_web_sm")
                return False
                
    except Exception as e:
        logger.error(f"✗ spaCy test failed: {e}")
        return False

def test_local_modules():
    """Test that local modules can be imported"""
    logger.info("Testing local modules...")
    
    # Add current directory to path
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    
    local_modules = [
        'config',
        'reddit_client',
        'pushshift_client',
        'data_processor',
        'analyzer',
        'utils',
        'main'
    ]
    
    missing_modules = []
    for module in local_modules:
        try:
            __import__(module)
            logger.info(f"✓ {module} imported successfully")
        except ImportError as e:
            missing_modules.append(module)
            logger.error(f"✗ {module} import failed: {e}")
        except Exception as e:
            missing_modules.append(module)
            logger.error(f"✗ {module} failed: {e}")
    
    if missing_modules:
        logger.error(f"Missing local modules: {', '.join(missing_modules)}")
        return False
    
    return True

def test_configuration():
    """Test configuration loading"""
    logger.info("Testing configuration...")
    
    try:
        from config import config, validate_config
        
        # Test basic config
        logger.info(f"✓ Subreddit: {config.SUBREDDIT}")
        logger.info(f"✓ Months back: {config.MONTHS_BACK}")
        logger.info(f"✓ Output dir: {config.OUTPUT_DIR}")
        
        # Test timestamps
        logger.info(f"✓ Start timestamp: {config.start_timestamp}")
        logger.info(f"✓ End timestamp: {config.end_timestamp}")
        
        # Test validation
        try:
            validate_config()
            logger.info("✓ Configuration validated")
            return True
        except ValueError as e:
            logger.warning(f"Configuration validation warning: {e}")
            # This is okay if Reddit credentials are missing (we have Pushshift fallback)
            return True
            
    except Exception as e:
        logger.error(f"✗ Configuration test failed: {e}")
        return False

def test_data_processing():
    """Test basic data processing functionality"""
    logger.info("Testing data processing...")
    
    try:
        from data_processor import get_data_processor
        
        processor = get_data_processor()
        
        # Test with sample data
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
            }
        ]
        
        df = processor.process_raw_posts(test_posts)
        
        if len(df) == 1:
            logger.info("✓ Data processing test passed")
            logger.info(f"✓ Processed {len(df)} posts")
            logger.info(f"✓ Columns: {list(df.columns)}")
            return True
        else:
            logger.error("✗ Data processing test failed")
            return False
            
    except Exception as e:
        logger.error(f"✗ Data processing test failed: {e}")
        return False

def test_analysis():
    """Test basic analysis functionality"""
    logger.info("Testing analysis...")
    
    try:
        from analyzer import get_analyzer
        import pandas as pd
        from datetime import datetime, timedelta
        
        analyzer = get_analyzer()
        
        # Create test DataFrame
        data = {
            'id': ['post1', 'post2'],
            'title': ['[WTS] Rolex - $8000', '[WTS] Omega - $5000'],
            'selftext': ['Great watch!', 'Nice piece!'],
            'created_utc': [1700000000, 1700003600],
            'flair_text': ['SOLD', 'SOLD'],
            'upvotes': [10, 15],
            'num_comments': [5, 8],
            'url': ['https://imgur.com/a/abc', 'https://imgur.com/b/def'],
            'author': ['user1', 'user1'],
            'title_clean': ['wts rolex 8000', 'wts omega 5000'],
            'selftext_clean': ['great watch', 'nice piece'],
            'image_count': [3, 2],
            'has_price': [True, True],
            'price_mentions': [1, 1],
            'emoji_count': [0, 0],
            'has_emojis': [False, False],
            'title_length': [20, 18],
            'title_word_count': [4, 4],
            'has_all_caps': [False, False],
            'has_tags': [True, True],
            'brands_mentioned': [['rolex'], ['omega']],
            'brand_count': [1, 1],
            'created_dt': [datetime.utcnow(), datetime.utcnow()],
            'hour': [14, 15],
            'day_of_week': ['Monday', 'Monday'],
            'day_of_month': [15, 15],
            'month': ['January', 'January']
        }
        
        df = pd.DataFrame(data)
        df['time_to_sell_hours'] = [12.0, 6.0]
        df['time_to_sell_days'] = [0.5, 0.25]
        df['sale_speed'] = ['medium', 'fast']
        
        # Test keyword analysis
        results = analyzer.analyze_keywords(df)
        
        if 'fast_keywords' in results:
            logger.info("✓ Analysis test passed")
            logger.info(f"✓ Found {len(results.get('fast_keywords', []))} fast keywords")
            return True
        else:
            logger.error("✗ Analysis test failed")
            return False
            
    except Exception as e:
        logger.error(f"✗ Analysis test failed: {e}")
        return False

def create_output_directory():
    """Create output directory if it doesn't exist"""
    from config import config
    
    try:
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        logger.info(f"✓ Output directory created: {config.OUTPUT_DIR}")
        return True
    except Exception as e:
        logger.error(f"✗ Failed to create output directory: {e}")
        return False

def main():
    """Run all tests"""
    print("=" * 60)
    print("Reddit Watch Exchange Analyzer - Installation Test")
    print("=" * 60)
    
    tests = [
        ("Python Dependencies", test_imports),
        ("spaCy Model", test_spacy_model),
        ("Local Modules", test_local_modules),
        ("Configuration", test_configuration),
        ("Output Directory", create_output_directory),
        ("Data Processing", test_data_processing),
        ("Analysis", test_analysis),
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n--- {test_name} ---")
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            logger.error(f"Test '{test_name}' crashed: {e}")
            results.append((test_name, False))
    
    # Print summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {test_name}")
        if result:
            passed += 1
    
    print(f"\nPassed: {passed}/{total}")
    
    if passed == total:
        print("\n🎉 All tests passed! The analyzer is ready to use.")
        print("Run 'python main.py' to start the analysis.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
