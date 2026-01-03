import threading
import time
from typing import Dict, Set, Callable, Optional
from pymongo.change_stream import ChangeStream
from pymongo.errors import PyMongoError, OperationFailure
import logging
from enum import Enum
from enhanced_cache_system import EnhancedInMemoryCache, cached, CacheEventType
import datetime

class ChangeEventType(Enum):
    INSERT = "insert"
    UPDATE = "update" 
    REPLACE = "replace"
    DELETE = "delete"

class DatabaseChangeMonitor:
    """
    Monitors MongoDB change streams and triggers cache invalidation
    Handles automatic cache invalidation when database documents change
    """
    
    def __init__(self, cache_instance: 'EnhancedInMemoryCache', mongo_client):
        self.cache = cache_instance
        self.mongo_client = mongo_client
        self.monitoring_threads = {}
        self.change_streams = {}
        self.stop_events = {}
        
        # Collection to cache tag mappings
        self.collection_tag_mappings = {
            'tp_profile': {'profile'},
            'tp_usersegment': {'segment', 'policy'},
            'tp_travelpolicy': {'policy'},
            'tp_policyconstraints': {'constraint', 'policy'}
        }
        
        # Pattern-based invalidation rules
        self.invalidation_patterns = {
            'tp_profile': [
                r'profile_.*',
                r'user_.*',
                r'segments_.*'
            ],
            'tp_usersegment': [
                r'segments_.*',
                r'policy_.*'
            ],
            'tp_travelpolicy': [
                r'policy_.*',
                r'constraints_.*'
            ],
            'tp_policyconstraints': [
                r'constraint_.*',
                r'policy_.*'
            ]
        }
        
        self.logger = logging.getLogger(__name__)
        self.is_monitoring = False
        
    def start_monitoring(self, collections: Optional[list] = None):
        """
        Start monitoring specified collections for changes
        
        Args:
            collections: List of collection names to monitor. If None, monitors all configured collections.
        """
        if collections is None:
            collections = list(self.collection_tag_mappings.keys())
        
        for collection_name in collections:
            if collection_name not in self.monitoring_threads:
                self._start_collection_monitor(collection_name)
        
        self.is_monitoring = True
        print(f"Started monitoring {len(collections)} collections for database changes")
    
    # In your db_change_monitor.py file, inside the DatabaseChangeMonitor class:

    def stop_monitoring(self):
        """
        [UPGRADED] Stop all change stream monitoring in a thread-safe manner.
        """
        if not self.is_monitoring:
            return

        self.is_monitoring = False
        print("Stopping all database change monitoring...")
        
        # Step 1: Signal all threads to stop their loops.
        for stop_event in self.stop_events.values():
            stop_event.set()
        
        # Step 2: Safely close the change streams by creating a snapshot first.
        streams_to_close = list(self.change_streams.values())
        print(f"  - Closing {len(streams_to_close)} active change streams...")
        
        for stream in streams_to_close:
            try:
                stream.close()
            except Exception as e:
                self.logger.error(f"  - Error closing a change stream: {e}")

        # Step 3: Wait for all background threads to finish executing.
        threads_to_join = list(self.monitoring_threads.values())
        print(f"  - Waiting for {len(threads_to_join)} monitoring threads to join...")

        for thread in threads_to_join:
            thread.join(timeout=5)
        
        # Step 4: Safely clear all tracking dictionaries.
        self.monitoring_threads.clear()
        self.change_streams.clear()
        self.stop_events.clear()
        
        print("Stopped all database change monitoring successfully.")
    
    def _start_collection_monitor(self, collection_name: str):
        """Start monitoring a specific collection"""
        stop_event = threading.Event()
        self.stop_events[collection_name] = stop_event
        
        def monitor_worker():
            while not stop_event.is_set():
                try:
                    self._monitor_collection_changes(collection_name, stop_event)
                except Exception as e:
                    self.logger.error(f"Error in change monitor for {collection_name}: {e}")
                    # Wait before retrying
                    if not stop_event.wait(5):
                        continue
                    break
        
        thread = threading.Thread(
            target=monitor_worker,
            name=f"ChangeMonitor-{collection_name}",
            daemon=True
        )
        thread.start()
        
        self.monitoring_threads[collection_name] = thread
        print(f"Started change monitoring for collection: {collection_name}")
    
    def _monitor_collection_changes(self, collection_name: str, stop_event: threading.Event):
        """Monitor changes for a specific collection"""
        try:
            db = self.mongo_client.get_database("chatbot_db")
            collection = db[collection_name]
            
            # Create change stream
            pipeline = [
                {
                    '$match': {
                        'operationType': {'$in': ['insert', 'update', 'replace', 'delete']}
                    }
                }
            ]
            
            # Use resume_after for production resilience
            change_stream = collection.watch(pipeline, full_document='updateLookup')
            self.change_streams[collection_name] = change_stream
            
            # print(f"Watching collection '{collection_name}' for changes...")
            
            try:
                for change in change_stream:
                    if stop_event.is_set():
                        break
                    self._handle_change_event(collection_name, change)
            
            except PyMongoError as e:
                # This will catch the "CursorKilled" error during shutdown
                if stop_event.is_set():
                    # If the stop event is set, this error is expected. Log it calmly.
                    self.logger.info(f"Change stream for '{collection_name}' was gracefully interrupted during shutdown.")
                else:
                    # If the stop event was NOT set, it's an unexpected error.
                    self.logger.error(f"MongoDB error in change monitor for {collection_name}: {e}")
                    raise # Re-raise the exception because it was not planned
                
        except OperationFailure as e:
            if e.code == 40573:  # Change streams not supported
                self.logger.warning(f"Change streams not supported for {collection_name}")
                # Fallback to polling mechanism
                self._fallback_polling_monitor(collection_name, stop_event)
            else:
                raise
        except PyMongoError as e:
            self.logger.error(f"MongoDB error in change monitor for {collection_name}: {e}")
            raise
        finally:
            # Clean up change stream
            if collection_name in self.change_streams:
                try:
                    self.change_streams[collection_name].close()
                    del self.change_streams[collection_name]
                except Exception as e:
                    self.logger.error(f"Error closing change stream: {e}")
    
    def _handle_change_event(self, collection_name: str, change_doc: dict):
        """Handle a single change event"""
        operation_type = change_doc.get('operationType')
        document_key = change_doc.get('documentKey', {})
        document_id = document_key.get('_id')
        
        self.logger.info(f"Change detected in {collection_name}: {operation_type} for document {document_id}")
        
        # Method 1: Invalidate by tags
        tags = self.collection_tag_mappings.get(collection_name, set())
        for tag in tags:
            self.cache.invalidate_by_tag(tag)
        
        # Method 2: Invalidate by patterns
        patterns = self.invalidation_patterns.get(collection_name, [])
        for pattern in patterns:
            self.cache.invalidate_by_pattern(pattern)
        
        # Method 3: Specific invalidation based on document content
        self._invalidate_specific_cache_keys(collection_name, change_doc)
        
        # Emit custom events if needed
        self._emit_change_event(collection_name, operation_type, document_id, change_doc)
    
    def _invalidate_specific_cache_keys(self, collection_name: str, change_doc: dict):
        """Invalidate specific cache keys based on the changed document"""
        document_key = change_doc.get('documentKey', {})
        document_id = str(document_key.get('_id', ''))
        
        if collection_name == 'tp_profile':
            # Invalidate profile-specific caches
            profile_patterns = [
                f".*{document_id}.*",
                f"profile_{document_id}",
                f"segments_{document_id}",
                f"policies_{document_id}"
            ]
            for pattern in profile_patterns:
                self.cache.invalidate_by_pattern(pattern)
        
        elif collection_name == 'tp_usersegment':
            # Invalidate segment-related caches
            segment_patterns = [
                f".*{document_id}.*",
                f"segment_{document_id}"
            ]
            for pattern in segment_patterns:
                self.cache.invalidate_by_pattern(pattern)
        
        elif collection_name == 'tp_travelpolicy':
            # Invalidate policy-related caches  
            policy_patterns = [
                f".*policy.*",
                f"constraints_.*"
            ]
            for pattern in policy_patterns:
                self.cache.invalidate_by_pattern(pattern)
        
        elif collection_name == 'tp_policyconstraints':
            # Invalidate constraint-related caches
            constraint_patterns = [
                f".*constraint.*",
                f".*{document_id}.*"
            ]
            for pattern in constraint_patterns:
                self.cache.invalidate_by_pattern(pattern)
    
    def _emit_change_event(self, collection_name: str, operation_type: str, document_id: str, change_doc: dict):
        """Emit change events for custom handling"""
        # You can add custom event handlers here
        print(f"Database change: {operation_type} in {collection_name} for document {document_id}")
    
    def _fallback_polling_monitor(self, collection_name: str, stop_event: threading.Event, poll_interval: int = 30):
        """
        Fallback polling mechanism for databases that don't support change streams
        """
        self.logger.info(f"Using polling fallback for {collection_name}")
        
        db = self.mongo_client.get_database("chatbot_db")
        collection = db[collection_name]
        
        last_check = {}  # Track last modification times
        
        while not stop_event.is_set():
            try:
                # Simple polling: check for documents modified in last poll_interval
                current_time = time.time()
                
                # This is a simplified approach - you might want to add timestamp fields
                # to your documents for more accurate tracking
                
                # For now, we'll just invalidate cache periodically
                tags = self.collection_tag_mappings.get(collection_name, set())
                for tag in tags:
                    self.cache.invalidate_by_tag(tag)
                
                self.logger.info(f"Polling refresh for {collection_name} - invalidated cache")
                
            except Exception as e:
                self.logger.error(f"Error in polling monitor for {collection_name}: {e}")
            
            # Wait for next poll cycle
            stop_event.wait(poll_interval)
    
    def add_collection_mapping(self, collection_name: str, tags: Set[str], patterns: Optional[list] = None):
        """Add new collection to cache mapping configuration"""
        self.collection_tag_mappings[collection_name] = tags
        if patterns:
            self.invalidation_patterns[collection_name] = patterns
        
        # Start monitoring if already running
        if self.is_monitoring:
            self._start_collection_monitor(collection_name)
    
    def get_monitoring_status(self) -> dict:
        """Get current monitoring status"""
        return {
            'is_monitoring': self.is_monitoring,
            'monitored_collections': list(self.monitoring_threads.keys()),
            'active_threads': len([t for t in self.monitoring_threads.values() if t.is_alive()]),
            'active_streams': len(self.change_streams)
        }

# Smart cache invalidation strategies
class CacheInvalidationStrategy:
    """Advanced cache invalidation strategies"""
    
    @staticmethod
    def time_based_invalidation(cache: 'EnhancedInMemoryCache', max_age_seconds: int = 3600):
        """Invalidate entries older than specified age"""
        current_time = time.time()
        keys_to_invalidate = []
        
        with cache._lock:
            for key, entry in cache._cache.items():
                age_seconds = (datetime.now() - entry.created_at).total_seconds()
                if age_seconds > max_age_seconds:
                    keys_to_invalidate.append(key)
        
        for key in keys_to_invalidate:
            cache.delete(key)
        
        return len(keys_to_invalidate)
    
    @staticmethod 
    def memory_pressure_invalidation(cache: 'EnhancedInMemoryCache', target_size: int):
        """Invalidate entries when cache size exceeds target"""
        current_size = len(cache._cache)
        if current_size <= target_size:
            return 0
        
        entries_to_remove = current_size - target_size
        
        # Sort by access time (LRU) and remove oldest
        with cache._lock:
            sorted_entries = sorted(
                cache._cache.items(),
                key=lambda x: (x[1].last_accessed, x[1].access_count)
            )
            
            keys_to_remove = [key for key, _ in sorted_entries[:entries_to_remove]]
        
        for key in keys_to_remove:
            cache.delete(key)
        
        return len(keys_to_remove)
    
    @staticmethod
    def adaptive_ttl_adjustment(cache: 'EnhancedInMemoryCache', hit_rate_threshold: float = 0.8):
        """Adjust TTL based on cache hit rate"""
        hit_rate = cache.stats.hit_rate
        
        if hit_rate < hit_rate_threshold:
            # Increase TTL for better hit rate
            new_ttl = int(cache.default_ttl * 1.2) if cache.default_ttl else 3600
            cache.default_ttl = min(new_ttl, 7200)  # Max 2 hours
            return f"Increased TTL to {cache.default_ttl}s (hit rate: {hit_rate:.2f})"
        elif hit_rate > 0.95:
            # Decrease TTL to ensure freshness
            new_ttl = int(cache.default_ttl * 0.8) if cache.default_ttl else 1800
            cache.default_ttl = max(new_ttl, 300)  # Min 5 minutes
            return f"Decreased TTL to {cache.default_ttl}s (hit rate: {hit_rate:.2f})"
        
        return f"TTL unchanged at {cache.default_ttl}s (hit rate: {hit_rate:.2f})"