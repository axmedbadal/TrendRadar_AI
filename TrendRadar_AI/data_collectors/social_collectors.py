"""
Social Media Data Collectors for TrendRadar AI
Handles Reddit and Twitter data collection for sentiment analysis
"""

import asyncio
import aiohttp
import json
import re
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Any
from dataclasses import asdict
import time
from urllib.parse import quote

from ..config import config
from ..utils.logging_utils import get_logger
from ..utils.common_utils import async_retry, rate_limiter, DataCache

logger = get_logger(__name__)

class RedditDataCollector:
    """Reddit API data collector for social sentiment"""
    
    def __init__(self):
        self.name = "Reddit"
        self.cache = DataCache()
        self.access_token = None
        self.token_expires = None
        self.base_url = "https://oauth.reddit.com"
    
    async def get_access_token(self) -> str:
        """Get Reddit access token"""
        if self.access_token and self.token_expires and datetime.now() < self.token_expires:
            return self.access_token
        
        if not config.api.reddit_client_id or not config.api.reddit_client_secret:
            logger.warning("Reddit API credentials not configured")
            return ""
        
        try:
            auth = aiohttp.BasicAuth(
                login=config.api.reddit_client_id,
                password=config.api.reddit_client_secret
            )
            
            data = {"grant_type": "password", "username": "bot", "password": ""}
            headers = {"User-Agent": config.api.reddit_user_agent}
            
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    "https://www.reddit.com/api/v1/access_token",
                    auth=auth,
                    data=data,
                    headers=headers
                ) as response:
                    if response.status == 200:
                        token_data = await response.json()
                        self.access_token = token_data["access_token"]
                        # Token typically expires in 1 hour
                        self.token_expires = datetime.now() + timedelta(hours=1)
                        return self.access_token
                    else:
                        logger.error(f"Failed to get Reddit token: {response.status}")
                        return ""
                        
        except Exception as e:
            logger.error(f"Reddit authentication failed: {str(e)}")
            return ""
    
    @async_retry(max_retries=3, delay=2.0)
    async def _make_reddit_request(self, endpoint: str, params: Dict = None) -> Dict:
        """Make authenticated Reddit API request"""
        access_token = await self.get_access_token()
        if not access_token:
            raise ValueError("No access token available")
        
        headers = {
            "Authorization": f"bearer {access_token}",
            "User-Agent": config.api.reddit_user_agent
        }
        
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        
        async with aiohttp.ClientSession() as session:
            async with session.get(url, params=params, headers=headers) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    logger.error(f"Reddit API error: {response.status}")
                    raise aiohttp.ClientError(f"HTTP {response.status}")
    
    async def get_subreddit_posts(self, subreddit: str, limit: int = 25, 
                                time_filter: str = "day") -> List[Dict]:
        """Get posts from a subreddit"""
        cache_key = f"reddit_{subreddit}_{time_filter}_{limit}"
        cached_data = self.cache.get(cache_key)
        if cached_data:
            return cached_data
        
        try:
            endpoint = f"r/{subreddit}/hot"
            params = {"limit": limit, "t": time_filter}
            
            data = await self._make_reddit_request(endpoint, params)
            posts = data.get("data", {}).get("children", [])
            
            # Process posts
            processed_posts = []
            for post in posts:
                post_data = post.get("data", {})
                if post_data.get("title") and post_data.get("selftext"):
                    processed_posts.append({
                        "id": post_data.get("id"),
                        "title": post_data.get("title", ""),
                        "content": post_data.get("selftext", ""),
                        "author": post_data.get("author", ""),
                        "score": post_data.get("score", 0),
                        "upvote_ratio": post_data.get("upvote_ratio", 0),
                        "num_comments": post_data.get("num_comments", 0),
                        "created_utc": post_data.get("created_utc", 0),
                        "url": f"https://reddit.com{post_data.get('permalink', '')}",
                        "subreddit": subreddit
                    })
            
            # Cache for 15 minutes
            self.cache.set(cache_key, processed_posts)
            return processed_posts
            
        except Exception as e:
            logger.error(f"Failed to get Reddit posts from r/{subreddit}: {str(e)}")
            return []
    
    async def search_posts(self, query: str, subreddits: List[str] = None, 
                         limit: int = 25) -> List[Dict]:
        """Search for posts across subreddits"""
        if not subreddits:
            subreddits = config.data.reddit_subreddits
        
        all_posts = []
        
        for subreddit in subreddits:
            try:
                posts = await self.get_subreddit_posts(subreddit, limit, "week")
                # Filter posts containing the search query
                filtered_posts = [
                    post for post in posts 
                    if query.lower() in post["title"].lower() or 
                       query.lower() in post["content"].lower()
                ]
                all_posts.extend(filtered_posts)
                
                # Add small delay to be respectful
                await asyncio.sleep(0.5)
                
            except Exception as e:
                logger.warning(f"Failed to search r/{subreddit}: {str(e)}")
                continue
        
        # Sort by score and remove duplicates
        unique_posts = []
        seen_ids = set()
        
        for post in sorted(all_posts, key=lambda x: x["score"], reverse=True):
            if post["id"] not in seen_ids:
                seen_ids.add(post["id"])
                unique_posts.append(post)
        
        return unique_posts[:limit]
    
    async def get_crypto_sentiment(self) -> List[Dict]:
        """Get cryptocurrency-related sentiment from Reddit"""
        crypto_terms = ["bitcoin", "btc", "ethereum", "eth", "crypto", "cryptocurrency"]
        
        all_posts = []
        
        for term in crypto_terms:
            try:
                posts = await self.search_posts(term, ["CryptoCurrency", "Bitcoin"], 10)
                for post in posts:
                    post["search_term"] = term
                all_posts.extend(posts)
                
                # Rate limiting
                await asyncio.sleep(1.0)
                
            except Exception as e:
                logger.warning(f"Failed to get sentiment for {term}: {str(e)}")
                continue
        
        return all_posts

class TwitterDataCollector:
    """Twitter API v2 data collector"""
    
    def __init__(self):
        self.name = "Twitter"
        self.cache = DataCache()
    
    @async_retry(max_retries=3, delay=1.0)
    @rate_limiter(calls_per_second=1.0)
    async def search_tweets(self, query: str, max_results: int = 100) -> List[Dict]:
        """Search for tweets using Twitter API v2"""
        if not config.api.twitter_bearer_token:
            logger.warning("Twitter Bearer token not configured")
            return []
        
        cache_key = f"twitter_{hash(query)}_{max_results}"
        cached_data = self.cache.get(cache_key)
        if cached_data:
            return cached_data
        
        url = f"{config.api.twitter_base_url}/tweets/search/recent"
        params = {
            "query": query,
            "max_results": min(max_results, 100),
            "tweet.fields": "created_at,public_metrics,context_annotations",
            "expansions": "author_id",
            "user.fields": "username,public_metrics"
        }
        
        headers = {
            "Authorization": f"Bearer {config.api.twitter_bearer_token}"
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params, headers=headers) as response:
                    if response.status == 200:
                        data = await response.json()
                        tweets = data.get("data", [])
                        
                        # Process tweets
                        processed_tweets = []
                        users = {user["id"]: user for user in data.get("includes", {}).get("users", [])}
                        
                        for tweet in tweets:
                            user = users.get(tweet.get("author_id", ""))
                            metrics = tweet.get("public_metrics", {})
                            
                            processed_tweets.append({
                                "id": tweet.get("id"),
                                "text": tweet.get("text", ""),
                                "created_at": tweet.get("created_at"),
                                "author": user.get("username", "") if user else "",
                                "retweet_count": metrics.get("retweet_count", 0),
                                "like_count": metrics.get("like_count", 0),
                                "reply_count": metrics.get("reply_count", 0),
                                "quote_count": metrics.get("quote_count", 0),
                                "engagement_score": (
                                    metrics.get("retweet_count", 0) * 2 +
                                    metrics.get("like_count", 0) +
                                    metrics.get("reply_count", 0) +
                                    metrics.get("quote_count", 0)
                                )
                            })
                        
                        # Cache for 10 minutes
                        self.cache.set(cache_key, processed_tweets)
                        return processed_tweets
                        
                    else:
                        logger.error(f"Twitter API error: {response.status}")
                        return []
                        
        except Exception as e:
            logger.error(f"Failed to search tweets: {str(e)}")
            return []
    
    async def get_financial_sentiment(self) -> List[Dict]:
        """Get financial market sentiment from Twitter"""
        # Financial market related search terms
        financial_terms = [
            "bitcoin OR btc",
            "ethereum OR eth", 
            "stock market",
            "financial market",
            "trading",
            "crypto"
        ]
        
        all_tweets = []
        
        for term in financial_terms:
            try:
                tweets = await self.search_tweets(term, 20)
                for tweet in tweets:
                    tweet["search_term"] = term
                all_tweets.extend(tweets)
                
                # Rate limiting
                await asyncio.sleep(2.0)
                
            except Exception as e:
                logger.warning(f"Failed to get tweets for {term}: {str(e)}")
                continue
        
        # Remove duplicates and sort by engagement
        unique_tweets = []
        seen_ids = set()
        
        for tweet in sorted(all_tweets, key=lambda x: x["engagement_score"], reverse=True):
            if tweet["id"] not in seen_ids:
                seen_ids.add(tweet["id"])
                unique_tweets.append(tweet)
        
        return unique_tweets

class GoogleTrendsCollector:
    """Google Trends data collector (requires pytrends)"""
    
    def __init__(self):
        self.name = "GoogleTrends"
        self.cache = DataCache()
    
    def get_trending_searches(self, geo: str = "US") -> List[Dict]:
        """Get trending searches from Google Trends"""
        try:
            from pytrends.request import TrendReq
            
            cache_key = f"trends_{geo}"
            cached_data = self.cache.get(cache_key)
            if cached_data:
                return cached_data
            
            pytrends = TrendReq(hl='en-US', tz=360)
            
            # Get trending searches
            trending_searches = pytrends.trending_searches(pn=geo)
            
            processed_trends = []
            for trend in trending_searches[0][:20]:  # Top 20 trends
                processed_trends.append({
                    "keyword": trend,
                    "interest_score": 100,  # Google Trends doesn't provide exact scores via API
                    "timestamp": datetime.now(),
                    "geo": geo
                })
            
            # Cache for 1 hour
            self.cache.set(cache_key, processed_trends)
            return processed_trends
            
        except ImportError:
            logger.warning("pytrends not installed, skipping Google Trends data")
            return []
        except Exception as e:
            logger.error(f"Failed to get Google Trends data: {str(e)}")
            return []
    
    def get_interest_over_time(self, keywords: List[str], timeframe: str = "today 12-m") -> List[Dict]:
        """Get interest over time for keywords"""
        try:
            from pytrends.request import TrendReq
            
            cache_key = f"trends_interest_{hashlib.md5(':'.join(keywords).encode()).hexdigest()}_{timeframe}"
            cached_data = self.cache.get(cache_key)
            if cached_data:
                return cached_data
            
            pytrends = TrendReq(hl='en-US', tz=360)
            pytrends.build_payload(keywords, cat=0, timeframe=timeframe, geo='', gprop='')
            
            interest_data = pytrends.interest_over_time()
            
            processed_data = []
            if not interest_data.empty:
                for keyword in keywords:
                    if keyword in interest_data.columns:
                        for timestamp, value in interest_data[keyword].items():
                            processed_data.append({
                                "keyword": keyword,
                                "timestamp": timestamp,
                                "interest_score": value,
                                "timeframe": timeframe
                            })
            
            # Cache for 2 hours
            self.cache.set(cache_key, processed_data)
            return processed_data
            
        except ImportError:
            logger.warning("pytrends not installed, skipping interest over time data")
            return []
        except Exception as e:
            logger.error(f"Failed to get interest over time: {str(e)}")
            return []

class SocialDataAggregator:
    """Aggregates data from all social media sources"""
    
    def __init__(self):
        self.reddit = RedditDataCollector()
        self.twitter = TwitterDataCollector()
        self.trends = GoogleTrendsCollector()
        self.logger = get_logger(__name__)
    
    async def collect_social_sentiment(self, topics: List[str] = None) -> Dict[str, Any]:
        """Collect sentiment from all social media sources"""
        if topics is None:
            topics = ["bitcoin", "ethereum", "stock market", "cryptocurrency"]
        
        self.logger.info(f"Collecting social sentiment for topics: {topics}")
        
        social_data = {
            "timestamp": datetime.now(),
            "reddit_data": [],
            "twitter_data": [],
            "trends_data": [],
            "errors": []
        }
        
        # Collect Reddit data
        try:
            reddit_posts = []
            for topic in topics:
                posts = await self.reddit.search_posts(topic, limit=10)
                reddit_posts.extend(posts)
                await asyncio.sleep(1.0)  # Rate limiting
            
            social_data["reddit_data"] = reddit_posts
            self.logger.info(f"Collected {len(reddit_posts)} Reddit posts")
            
        except Exception as e:
            self.logger.error(f"Reddit data collection failed: {str(e)}")
            social_data["errors"].append(f"Reddit: {str(e)}")
        
        # Collect Twitter data
        try:
            twitter_posts = await self.twitter.get_financial_sentiment()
            social_data["twitter_data"] = twitter_posts
            self.logger.info(f"Collected {len(twitter_posts)} tweets")
            
        except Exception as e:
            self.logger.error(f"Twitter data collection failed: {str(e)}")
            social_data["errors"].append(f"Twitter: {str(e)}")
        
        # Collect Google Trends data
        try:
            trends_data = self.trends.get_trending_searches()
            social_data["trends_data"] = trends_data
            self.logger.info(f"Collected {len(trends_data)} trending searches")
            
        except Exception as e:
            self.logger.error(f"Google Trends data collection failed: {str(e)}")
            social_data["errors"].append(f"Google Trends: {str(e)}")
        
        return social_data
    
    async def get_crypto_sentiment(self) -> Dict[str, Any]:
        """Get cryptocurrency-specific sentiment"""
        crypto_topics = ["bitcoin", "btc", "ethereum", "eth", "crypto", "cryptocurrency"]
        return await self.collect_social_sentiment(crypto_topics)

# Test function
async def test_social_collectors():
    """Test social media data collectors"""
    print("Testing social media data collectors...")
    
    # Test Reddit (if configured)
    reddit = RedditDataCollector()
    try:
        posts = await reddit.get_subreddit_posts("CryptoCurrency", 5)
        print(f"Reddit: Collected {len(posts)} posts from r/CryptoCurrency")
    except Exception as e:
        print(f"Reddit test failed: {e}")
    
    # Test Twitter (if configured)
    twitter = TwitterDataCollector()
    try:
        tweets = await twitter.search_tweets("bitcoin", 5)
        print(f"Twitter: Collected {len(tweets)} tweets")
    except Exception as e:
        print(f"Twitter test failed: {e}")
    
    # Test Google Trends
    trends = GoogleTrendsCollector()
    try:
        trending = trends.get_trending_searches()
        print(f"Google Trends: Collected {len(trending)} trending searches")
    except Exception as e:
        print(f"Google Trends test failed: {e}")
    
    print("Social media data collection test completed!")

if __name__ == "__main__":
    import hashlib
    asyncio.run(test_social_collectors())