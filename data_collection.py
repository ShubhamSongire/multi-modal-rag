"""
Wikipedia Data Collection Module
Handles fetching and storing Wikipedia articles
"""
import json
import random
import time
from typing import List, Dict, Optional
from pathlib import Path
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm
import wikipediaapi
from loguru import logger

import config


class WikipediaDataCollector:
    """Collects Wikipedia articles for RAG system"""
    
    def __init__(self):
        """Initialize Wikipedia API and requests session"""
        self.wiki_wiki = wikipediaapi.Wikipedia(
            language=config.WIKIPEDIA_LANGUAGE,
            user_agent='HybridRAGSystem/1.0'
        )
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'HybridRAGSystem/1.0 (Educational project; Python/requests)'
        })
        self.fixed_urls = []
        self.random_urls = []
        
    def get_random_wikipedia_urls(self, count: int, min_words: int = 200) -> List[str]:
        """
        Get random Wikipedia article URLs
        
        Args:
            count: Number of URLs to fetch
            min_words: Minimum word count per article
            
        Returns:
            List of Wikipedia URLs
        """
        urls = []
        attempts = 0
        max_attempts = count * 5  # Allow some failures
        
        logger.info(f"Collecting {count} random Wikipedia URLs...")
        
        with tqdm(total=count) as pbar:
            while len(urls) < count and attempts < max_attempts:
                try:
                    # Get random article
                    logger.debug(f"Attempt {attempts + 1}/{max_attempts}: Fetching random article...")
                    response = self.session.get(
                        "https://en.wikipedia.org/wiki/Special:Random",
                        timeout=config.REQUEST_TIMEOUT,
                        allow_redirects=True
                    )
                    
                    # The final URL after redirect is the actual article
                    url = response.url
                    logger.debug(f"Got redirected URL: {url}")
                    
                    # Skip if it's still the Special:Random page (shouldn't happen)
                    if "Special:Random" in url:
                        logger.warning("Got Special:Random URL instead of article - skipping")
                        attempts += 1
                        time.sleep(0.5)
                        continue
                    
                    # Extract page title from URL
                    title = url.split('/wiki/')[-1]
                    logger.debug(f"Checking page: {title}")
                    
                    # Fetch page content using wikipediaapi
                    page = self.wiki_wiki.page(title)
                    
                    if page.exists():
                        word_count = len(page.text.split())
                        logger.debug(f"Page exists with {word_count} words")
                        
                        if word_count >= min_words and url not in urls:
                            urls.append(url)
                            pbar.update(1)
                            logger.info(f"[{len(urls)}/{count}] Added: {title} ({word_count} words)")
                        elif word_count < min_words:
                            logger.debug(f"Skipped {title}: too short ({word_count} < {min_words})")
                        else:
                            logger.debug(f"Skipped {title}: duplicate")
                    else:
                        logger.debug(f"Page {title} does not exist")
                    
                    attempts += 1
                    time.sleep(0.5)  # Rate limiting
                    
                except Exception as e:
                    logger.warning(f"Error fetching random article (attempt {attempts + 1}): {e}")
                    attempts += 1
                    time.sleep(1)  # Longer wait on error
                    continue
        
        logger.info(f"Successfully collected {len(urls)} URLs")
        return urls
    
    def fetch_article_content(self, url: str) -> Optional[Dict]:
        """
        Fetch content from a Wikipedia URL
        
        Args:
            url: Wikipedia article URL
            
        Returns:
            Dictionary with article data or None if failed
        """
        try:
            title = url.split('/wiki/')[-1].replace('_', ' ')
            page = self.wiki_wiki.page(title)
            
            if not page.exists():
                logger.warning(f"Page does not exist: {title}")
                return None
            
            # Get main content (exclude references, external links, etc.)
            text = page.text
            summary = page.summary
            
            return {
                "url": url,
                "title": page.title,
                "text": text,
                "summary": summary,
                "word_count": len(text.split()),
                "categories": list(page.categories.keys()) if page.categories else []
            }
            
        except Exception as e:
            logger.error(f"Error fetching {url}: {e}")
            return None
    
    def save_fixed_urls(self, urls: List[str], filepath: Path = None):
        """
        Save fixed URLs to JSON file
        
        Args:
            urls: List of Wikipedia URLs
            filepath: Path to save file (default: config.FIXED_URLS_FILE)
        """
        if filepath is None:
            filepath = config.FIXED_URLS_FILE
        
        data = {
            "count": len(urls),
            "urls": urls,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved {len(urls)} fixed URLs to {filepath}")
    
    def load_fixed_urls(self, filepath: Path = None) -> List[str]:
        """
        Load fixed URLs from JSON file
        
        Args:
            filepath: Path to load file (default: config.FIXED_URLS_FILE)
            
        Returns:
            List of Wikipedia URLs
        """
        if filepath is None:
            filepath = config.FIXED_URLS_FILE
        
        if not filepath.exists():
            logger.warning(f"Fixed URLs file not found: {filepath}")
            return []
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        urls = data.get("urls", [])
        logger.info(f"Loaded {len(urls)} fixed URLs from {filepath}")
        return urls
    
    def collect_corpus(self, use_existing_fixed: bool = True) -> List[Dict]:
        """
        Collect complete corpus: fixed + random URLs
        
        Args:
            use_existing_fixed: Use existing fixed URLs if available
            
        Returns:
            List of article dictionaries
        """
        # Load or create fixed URLs
        if use_existing_fixed and config.FIXED_URLS_FILE.exists():
            self.fixed_urls = self.load_fixed_urls()
        else:
            logger.info("Generating new fixed URLs...")
            self.fixed_urls = self.get_random_wikipedia_urls(
                config.FIXED_URLS_COUNT,
                config.MIN_WORDS_PER_PAGE
            )
            self.save_fixed_urls(self.fixed_urls)
        
        # Generate random URLs
        logger.info("Generating random URLs...")
        self.random_urls = self.get_random_wikipedia_urls(
            config.RANDOM_URLS_COUNT,
            config.MIN_WORDS_PER_PAGE
        )
        
        # Combine all URLs
        all_urls = self.fixed_urls + self.random_urls
        logger.info(f"Total URLs: {len(all_urls)} (Fixed: {len(self.fixed_urls)}, Random: {len(self.random_urls)})")
        
        # Fetch content for all URLs
        corpus = []
        logger.info("Fetching article content...")
        
        for url in tqdm(all_urls, desc="Downloading articles"):
            content = self.fetch_article_content(url)
            if content:
                corpus.append(content)
            time.sleep(0.3)  # Rate limiting
        
        logger.info(f"Successfully fetched {len(corpus)} articles")
        
        # Save corpus
        corpus_path = config.DATA_DIR / "raw_corpus.json"
        with open(corpus_path, 'w', encoding='utf-8') as f:
            json.dump(corpus, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved corpus to {corpus_path}")
        return corpus


def main():
    """Main function for testing"""
    collector = WikipediaDataCollector()
    
    # Collect corpus
    corpus = collector.collect_corpus(use_existing_fixed=False)
    
    print(f"\nCorpus Statistics:")
    print(f"Total articles: {len(corpus)}")
    print(f"Average word count: {sum(a['word_count'] for a in corpus) / len(corpus):.0f}")
    print(f"Total words: {sum(a['word_count'] for a in corpus):,}")


if __name__ == "__main__":
    main()
