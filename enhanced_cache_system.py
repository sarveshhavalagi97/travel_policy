import threading
import time
from typing import Dict, Any, Optional, Callable, Set
from datetime import datetime, timedelta
import hashlib
import weakref
from pymongo.change_stream import ChangeStream
from pymongo import MongoClient
import json
from dataclasses import dataclass
from enum import Enum

class CacheEventType(Enum):
    SET = "set"
    GET = "get"
    DELETE = "delete"
    INVALIDATE = "invalidate"
    EXPIRE = "expire"

@dataclass
class CacheEntry:
    """Represents a single cache entry with metadata"""
    value: Any
    created_at: datetime
    last_accessed: datetime
    access_count: int
    ttl: Optional[int] = None  # Time to live in seconds
    tags: Set[str] = None  # Tags for grouped invalidation
    
    def __post_init__(self):
        if self.tags is None:
            self.tags = set()
    
    @property
    def is_expired(self) -> bool:
        """Check if the cache entry has expired"""
        if self.ttl is None:
            return False
        return (datetime.now() - self.created_at).total_seconds() > self.ttl
    
    def touch(self):
        """Update last accessed time and increment access count"""
        self.last_accessed = datetime.now()
        self.access_count += 1

class CacheStats:
    """Cache statistics tracking"""
    def __init__(self):
        self.hits = 0
        self.misses = 0
        self.sets = 0
        self.deletes = 0
        self.invalidations = 0
        self.expirations = 0
        self.lock = threading.RLock()
    
    def hit(self):
        with self.lock:
            self.hits += 1
    
    def miss(self):
        with self.lock:
            self.misses += 1
    
    def set(self):
        with self.lock:
            self.sets += 1
    
    def delete(self):
        with self.lock:
            self.deletes += 1
    
    def invalidate(self):
        with self.lock:
            self.invalidations += 1
    
    def expire(self):
        with self.lock:
            self.expirations += 1
    
    @property
    def hit_rate(self) -> float:
        with self.lock:
            total = self.hits + self.misses
            return self.hits / total if total > 0 else 0.0
    
    def get_stats(self) -> dict:
        with self.lock:
            return {
                'hits': self.hits,
                'misses': self.misses,
                'sets': self.sets,
                'deletes': self.deletes,
                'invalidations': self.invalidations,
                'expirations': self.expirations,
                'hit_rate': self.hit_rate,
                'total_operations': self.hits + self.misses
            }

class EnhancedInMemoryCache:
    """
    High-performance in-memory cache with Redis-like functionality
    Features:
    - TTL support
    - LRU eviction
    - Tag-based invalidation
    - Thread-safe operations
    - Cache statistics
    - Memory usage tracking
    - Automatic cleanup
    """
    
    def __init__(self, 
                 max_size: int = 10000,
                 default_ttl: Optional[int] = 3600,  # 1 hour default
                 cleanup_interval: int = 300,  # 5 minutes
                 max_memory_mb: int = 512):
        
        self.max_size = max_size
        self.default_ttl = default_ttl
        self.cleanup_interval = cleanup_interval
        self.max_memory_bytes = max_memory_mb * 1024 * 1024
        
        # Core cache storage
        self._cache: Dict[str, CacheEntry] = {}
        self._access_order: Dict[str, float] = {}  # For LRU tracking
        
        # Tag mapping for grouped invalidation
        self._tag_to_keys: Dict[str, Set[str]] = {}
        self._key_to_tags: Dict[str, Set[str]] = {}
        
        # Thread safety
        self._lock = threading.RLock()
        
        # Statistics and monitoring
        self.stats = CacheStats()
        
        # Event callbacks
        self._event_callbacks: Dict[CacheEventType, list] = {
            event_type: [] for event_type in CacheEventType
        }
        
        # Background cleanup thread
        self._cleanup_thread = None
        self._stop_cleanup = threading.Event()
        self._start_cleanup_thread()
        
        print(f"Enhanced cache initialized: max_size={max_size}, default_ttl={default_ttl}s, max_memory={max_memory_mb}MB")
    
    def _start_cleanup_thread(self):
        """Start background thread for cache maintenance"""
        def cleanup_worker():
            while not self._stop_cleanup.is_set():
                try:
                    self._cleanup_expired()
                    self._enforce_memory_limit()
                except Exception as e:
                    print(f"Cache cleanup error: {e}")
                
                # Wait for next cleanup cycle
                self._stop_cleanup.wait(self.cleanup_interval)
        
        self._cleanup_thread = threading.Thread(target=cleanup_worker, daemon=True)
        self._cleanup_thread.start()
    
    def _generate_key(self, *args, **kwargs) -> str:
        """Generate a consistent cache key from arguments"""
        key_data = {
            'args': args,
            'kwargs': sorted(kwargs.items()) if kwargs else {}
        }
        key_string = json.dumps(key_data, sort_keys=True, default=str)
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get value from cache"""
        with self._lock:
            entry = self._cache.get(key)
            
            if entry is None:
                self.stats.miss()
                self._emit_event(CacheEventType.GET, key, None, hit=False)
                return default
            
            if entry.is_expired:
                # Remove expired entry
                self._remove_key(key)
                self.stats.miss()
                self.stats.expire()
                self._emit_event(CacheEventType.EXPIRE, key, entry.value)
                return default
            
            # Update access information for LRU
            entry.touch()
            self._access_order[key] = time.time()
            
            self.stats.hit()
            self._emit_event(CacheEventType.GET, key, entry.value, hit=True)
            return entry.value
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None, tags: Optional[Set[str]] = None):
        """Set value in cache"""
        with self._lock:
            # Use default TTL if not specified
            if ttl is None:
                ttl = self.default_ttl
            
            # Create cache entry
            entry = CacheEntry(
                value=value,
                created_at=datetime.now(),
                last_accessed=datetime.now(),
                access_count=1,
                ttl=ttl,
                tags=tags or set()
            )
            
            # Remove existing entry if it exists
            if key in self._cache:
                self._remove_key(key)
            
            # Check size limits before adding
            if len(self._cache) >= self.max_size:
                self._evict_lru()
            
            # Add to cache
            self._cache[key] = entry
            self._access_order[key] = time.time()
            
            # Update tag mappings
            self._update_tag_mappings(key, entry.tags)
            
            self.stats.set()
            self._emit_event(CacheEventType.SET, key, value)
    
    def delete(self, key: str) -> bool:
        """Delete key from cache"""
        with self._lock:
            if key in self._cache:
                value = self._cache[key].value
                self._remove_key(key)
                self.stats.delete()
                self._emit_event(CacheEventType.DELETE, key, value)
                return True
            return False
    
    def invalidate_by_tag(self, tag: str):
        """Invalidate all cache entries with the specified tag"""
        with self._lock:
            keys_to_remove = self._tag_to_keys.get(tag, set()).copy()
            
            for key in keys_to_remove:
                if key in self._cache:
                    value = self._cache[key].value
                    self._remove_key(key)
                    self._emit_event(CacheEventType.INVALIDATE, key, value, tag=tag)
            
            if keys_to_remove:
                self.stats.invalidations += len(keys_to_remove)
                print(f"Invalidated {len(keys_to_remove)} cache entries with tag '{tag}'")
    
    def invalidate_by_pattern(self, pattern: str):
        """Invalidate all cache entries matching a key pattern"""
        import re
        with self._lock:
            keys_to_remove = []
            regex_pattern = re.compile(pattern)
            
            for key in self._cache.keys():
                if regex_pattern.match(key):
                    keys_to_remove.append(key)
            
            for key in keys_to_remove:
                value = self._cache[key].value
                self._remove_key(key)
                self._emit_event(CacheEventType.INVALIDATE, key, value, pattern=pattern)
            
            if keys_to_remove:
                self.stats.invalidations += len(keys_to_remove)
                print(f"Invalidated {len(keys_to_remove)} cache entries matching pattern '{pattern}'")
    
    def clear(self):
        """Clear all cache entries"""
        with self._lock:
            count = len(self._cache)
            self._cache.clear()
            self._access_order.clear()
            self._tag_to_keys.clear()
            self._key_to_tags.clear()
            print(f"Cleared {count} cache entries")
    
    def _remove_key(self, key: str):
        """Remove a key and clean up all associated metadata"""
        if key in self._cache:
            entry = self._cache[key]
            
            # Remove from main cache
            del self._cache[key]
            
            # Remove from access order
            self._access_order.pop(key, None)
            
            # Clean up tag mappings
            if key in self._key_to_tags:
                tags = self._key_to_tags[key]
                for tag in tags:
                    if tag in self._tag_to_keys:
                        self._tag_to_keys[tag].discard(key)
                        # Remove empty tag sets
                        if not self._tag_to_keys[tag]:
                            del self._tag_to_keys[tag]
                del self._key_to_tags[key]
    
    def _update_tag_mappings(self, key: str, tags: Set[str]):
        """Update tag-to-key mappings"""
        # Remove old mappings
        if key in self._key_to_tags:
            old_tags = self._key_to_tags[key]
            for tag in old_tags:
                self._tag_to_keys[tag].discard(key)
                if not self._tag_to_keys[tag]:
                    del self._tag_to_keys[tag]
        
        # Add new mappings
        if tags:
            self._key_to_tags[key] = tags
            for tag in tags:
                if tag not in self._tag_to_keys:
                    self._tag_to_keys[tag] = set()
                self._tag_to_keys[tag].add(key)
        elif key in self._key_to_tags:
            del self._key_to_tags[key]
    
    def _evict_lru(self):
        """Evict least recently used entries"""
        if not self._access_order:
            return
        
        # Sort by access time and remove oldest
        sorted_keys = sorted(self._access_order.items(), key=lambda x: x[1])
        keys_to_remove = [key for key, _ in sorted_keys[:max(1, len(sorted_keys) // 10)]]
        
        for key in keys_to_remove:
            if key in self._cache:
                self._remove_key(key)
    
    def _cleanup_expired(self):
        """Remove expired entries"""
        with self._lock:
            current_time = datetime.now()
            expired_keys = []
            
            for key, entry in self._cache.items():
                if entry.is_expired:
                    expired_keys.append(key)
            
            for key in expired_keys:
                value = self._cache[key].value
                self._remove_key(key)
                self.stats.expire()
                self._emit_event(CacheEventType.EXPIRE, key, value)
            
            if expired_keys:
                print(f"Cleaned up {len(expired_keys)} expired cache entries")
    
    def _enforce_memory_limit(self):
        """Enforce memory usage limits (approximate)"""
        # This is a simplified memory check
        # In production, you might want more sophisticated memory tracking
        if len(self._cache) > self.max_size * 0.9:  # 90% threshold
            self._evict_lru()
    
    def _emit_event(self, event_type: CacheEventType, key: str, value: Any, **kwargs):
        """Emit cache events to registered callbacks"""
        callbacks = self._event_callbacks.get(event_type, [])
        for callback in callbacks:
            try:
                callback(event_type, key, value, **kwargs)
            except Exception as e:
                print(f"Cache event callback error: {e}")
    
    def on_event(self, event_type: CacheEventType, callback: Callable):
        """Register event callback"""
        self._event_callbacks[event_type].append(callback)
    
    def get_info(self) -> dict:
        """Get cache information and statistics"""
        with self._lock:
            return {
                'size': len(self._cache),
                'max_size': self.max_size,
                'tag_count': len(self._tag_to_keys),
                'default_ttl': self.default_ttl,
                'stats': self.stats.get_stats()
            }
    
    def __del__(self):
        """Cleanup when cache is destroyed"""
        if hasattr(self, '_stop_cleanup'):
            self._stop_cleanup.set()
        if hasattr(self, '_cleanup_thread') and self._cleanup_thread:
            self._cleanup_thread.join(timeout=1)

# Cache decorator for easy function memoization
def cached(cache_instance: EnhancedInMemoryCache, 
          ttl: Optional[int] = None, 
          tags: Optional[Set[str]] = None,
          key_func: Optional[Callable] = None):
    """
    Decorator for caching function results
    
    Args:
        cache_instance: The cache instance to use
        ttl: Time to live for cached results
        tags: Tags for grouped invalidation
        key_func: Custom function to generate cache keys
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            # Generate cache key
            if key_func:
                cache_key = key_func(*args, **kwargs)
            else:
                cache_key = f"{func.__name__}:{cache_instance._generate_key(*args, **kwargs)}"
            
            # Try to get from cache
            result = cache_instance.get(cache_key)
            if result is not None:
                return result
            
            # Execute function and cache result
            result = func(*args, **kwargs)
            cache_instance.set(cache_key, result, ttl=ttl, tags=tags)
            
            return result
        return wrapper
    return decorator