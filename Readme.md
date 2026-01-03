1) class CacheEventType(Enum)

SET = "set": Represents the event of a new value being set in the cache.
GET = "get": Represents the event of a value being accessed from the cache.
DELETE = "delete": Represents the event of a value being explicitly deleted.
INVALIDATE = "invalidate": Represents the event of a value being removed as part of a group invalidation.
Eg- if 'user 123' changes their username, the cached details are now outdated
EXPIRE = "expire": Represents the event of a value being removed because its Time to Live (TTL) has ended.
which is 3600 seconds, or 1 hour, by default

2) CacheEntry

This class acts as a container for each item stored in the cache. It holds not just the data but also important metadata about it.
- __post_init__(self): This is a special method for dataclasses. It runs right after the object has been initialized. Here, it ensures that if tags are not provided when a CacheEntry is created, it is initialized as an empty set (set()) instead of being None.
- is_expired(self) -> bool (Property): This method checks if the cache entry is still valid.
It first checks if a ttl (Time to Live) was set. If ttl is None, the entry never expires, and it returns False.
If there is a ttl, it calculates the time elapsed since the entry was created (datetime.now() - self.created_at).
It returns True if the elapsed time is greater than the ttl, meaning the entry has expired. Otherwise, it returns False.
- _cleanup_expired method is called periodically. It loops through the cache, finds items where is_expired is true, and removes them.
- touch(self): This method is called whenever an entry is accessed (a "cache hit"). It updates the entry's metadata to reflect this access.
self.last_accessed = datetime.now(): It updates the timestamp of the last access to the current time. This is crucial for the LRU (Least Recently Used) eviction policy.
self.access_count += 1: It increments a counter to keep track of how many times this entry has been accessed.

3) CacheStats

This class is responsible for tracking statistics about the cache's performance. All its methods are thread-safe thanks to the use of threading.RLock().
- hit(self): Increments the hits counter by one. This is called every time a get operation successfully finds a valid item in the cache.
- miss(self): Increments the misses counter by one. This is called when a get operation fails to find the requested item. This is a result you get when you try to retrieve data that is not in the cache. It is the outcome of a failed get operation. The misses counter is incremented when you call cache.get(...) for a key that doesn't exist or has expired.
- set(self): Increments the sets counter by one. This is called every time a new item is added or updated in the cache.
- delete(self): Increments the deletes counter by one. Called when an item is explicitly removed with the delete method.
- invalidate(self): Increments the invalidations counter by one. This is intended to be used by the main cache class when invalidating items.
- expire(self): Increments the expirations counter by one. Called when an item is removed because it has expired.
- hit_rate(self) -> float (Property): This method calculates the cache's efficiency.
The hit rate is the ratio of hits to the total number of attempts (hits + misses).
A high hit rate (e.g., above 0.9 or 90%) means the cache is very effective.
It returns 0.0 if there have been no operations to avoid a division-by-zero error.
get_stats(self) -> dict: This method returns a dictionary containing all the current statistics (hits, misses, sets, deletes, etc.). This is useful for monitoring and debugging the cache's performance.

4) class EnhancedInMemoryCache:

- __init__(self, max_size, default_ttl, cleanup_interval, max_memory_mb)
Purpose: This is the constructor, called when you create a new cache instance (e.g., my_cache = EnhancedInMemoryCache()). It sets up all the necessary properties and starts the background maintenance thread.
Parameters:
max_size: The maximum number of items the cache can hold before it starts removing old ones.
default_ttl: The default "Time to Live" in seconds for a cache item if no specific TTL is provided when it's set.
cleanup_interval: How often, in seconds, the background thread should run to clean up expired items.
max_memory_mb: An approximate memory limit in megabytes.
What it does:
Initializes the core data structures:
_cache: A dictionary to store the CacheEntry objects.
_access_order: A dictionary to track the last access time of each key for the LRU (Least Recently Used) policy.
_tag_to_keys & _key_to_tags: Dictionaries to manage relationships for tag-based invalidation.
Creates a thread lock (_lock) to make all operations thread-safe.
Initializes the CacheStats tracker.
Sets up a dictionary to hold event callback functions.
Calls _start_cleanup_thread() to begin the automatic background maintenance.

- _start_cleanup_thread(self)
Purpose: To create and start a background thread that periodically cleans the cache.
What it does:
It defines a cleanup_worker function that runs in an infinite loop.
Inside the loop, the worker calls _cleanup_expired() to remove old items and _enforce_memory_limit() to check size constraints.
After a cleaning cycle, it waits for the cleanup_interval before running again.
It creates a new threading.Thread with this worker function, marks it as a "daemon" (so it doesn't prevent the program from exiting), and starts it.
- __del__(self)
Purpose: This is a special "destructor" method called when the cache object is about to be garbage-collected. It ensures a clean shutdown of the background thread.
What it does:
It sets a _stop_cleanup event, which signals the cleanup_worker loop to exit.
It waits for the _cleanup_thread to finish, preventing it from being abruptly terminated.
Core Public Methods

- get(self, key, default=None)
Purpose: To retrieve an item from the cache.
What it does:
Acquires the lock to ensure thread safety.
Tries to find the CacheEntry for the given key.
If not found (Cache Miss): It increments the misses stat, emits a GET event, and returns the default value.
If found: It checks if the entry is_expired.
If expired: It removes the entry, increments misses and expirations stats, emits an EXPIRE event, and returns the default value.
If valid (Cache Hit): It calls entry.touch() to update the last access time (for LRU), increments the hits stat, emits a GET event, and returns the entry's value.

- set(self, key, value, ttl=None, tags=None)
Purpose: To add a new item to the cache or update an existing one.
What it does:
Acquires the lock.
Determines the ttl (using the default if none is provided).
Creates a CacheEntry object containing the value and all its metadata (timestamps, ttl, tags).
If the key already exists, it first calls _remove_key to clean up the old entry.
Checks if the cache is full (len(self._cache) >= self.max_size). If so, it calls _evict_lru() to make space.
Adds the new CacheEntry to the _cache dictionary.
Updates the _access_order with the current time for LRU tracking.
Calls _update_tag_mappings to link the key with its tags.
Increments the sets stat and emits a SET event.

- delete(self, key)
Purpose: To explicitly remove a single item from the cache by its key.
What it does:
Acquires the lock.
Checks if the key exists.
If it exists, it calls the internal _remove_key(key) method to perform the deletion and cleanup.
Increments the deletes stat and emits a DELETE event.
Returns True if successful, False otherwise.
Invalidation and Clearing

- invalidate_by_tag(self, tag)
Purpose: To remove all cache entries that have been marked with a specific tag.
What it does:
Acquires the lock.
Looks up the tag in its _tag_to_keys mapping to get the set of all associated keys.
It iterates through a copy of this set (important to avoid issues while modifying it).
For each key, it calls _remove_key and emits an INVALIDATE event.
Updates the invalidations statistic with the number of items removed.

- invalidate_by_pattern(self, pattern)
Purpose: To remove all cache entries where the key matches a given regular expression.
What it does:
Acquires the lock.
Compiles the pattern into a regex object for efficiency.
Iterates through all keys in the cache.
If a key matches the regex, it's added to a keys_to_remove list.
It then loops through keys_to_remove and calls _remove_key for each, emitting an INVALIDATE event.
Updates the invalidations statistic.

- clear(self)
Purpose: To completely empty the entire cache.
What it does:
Acquires the lock.
Calls the .clear() method on all the internal dictionaries (_cache, _access_order, etc.), effectively wiping all data.
Internal Helper Methods

- _remove_key(self, key)
Purpose: This is the central internal function for all removals. It ensures that when a key is deleted, all its associated metadata across all internal data structures are cleaned up consistently.
What it does:
Deletes the key from the main _cache dictionary.
Removes the key from the _access_order dictionary (for LRU).
Removes all tag mappings associated with the key from _key_to_tags and _tag_to_keys to prevent memory leaks and incorrect invalidations.

- _update_tag_mappings(self, key, tags)
Purpose: To manage the two-way relationship between keys and tags.
What it does:
Removes any old tag mappings that might have existed for the key.
If new tags are provided, it adds the mappings:
In _key_to_tags, it maps key -> {tag1, tag2}.
In _tag_to_keys, it maps tag1 -> {key, ...} and tag2 -> {key, ...}.

- _evict_lru(self)
Purpose: To remove the least recently used item(s) to make space when the cache is full.
What it does:
Sorts the _access_order dictionary based on its values (the timestamps) in ascending order.
The keys at the beginning of the sorted list are the least recently used.
It takes a small batch of these keys and calls _remove_key for each one.

- _cleanup_expired(self)
Purpose: The main function for the background thread to find and remove expired items.
What it does:
Acquires the lock.
Iterates through the cache items and checks entry.is_expired.
Adds all expired keys to a list.
Iterates through the expired keys list and calls _remove_key for each one, updating stats and emitting EXPIRE events.

========================================================================================================

Class DatabaseChangeMonitor
This class connects to a MongoDB instance and listens for real-time changes (inserts, updates, deletes) to specified collections. When a change is detected, it intelligently invalidates the appropriate items in the cache.
Key Functionalities:
Connection to Cache and DB: It is initialized with an instance of the EnhancedInMemoryCache and a MongoDB client, linking the two systems.
Change Stream Monitoring: For modern MongoDB setups, it uses "change streams," a powerful feature that pushes real-time notifications of data changes.
It starts a separate background thread (threading.Thread) for each collection it needs to monitor, allowing it to watch multiple collections concurrently without blocking the main application.
The _monitor_collection_changes method is the core of this process, opening a watch cursor on a collection.
Multi-Layered Invalidation Logic: When a change is detected in a collection (e.g., tp_profile), the _handle_change_event method is triggered, which uses a three-pronged approach to clear out potentially stale cache data:
Invalidation by Tags: It uses a predefined mapping (collection_tag_mappings) to look up general tags associated with the collection (e.g., any change in tp_profile invalidates the 'profile' tag).
Invalidation by Patterns: It uses another mapping (invalidation_patterns) to clear cache entries whose keys match predefined regular expression patterns (e.g., a change in tp_profile might invalidate all keys starting with profile_ or user_).
Specific Invalidation: The _invalidate_specific_cache_keys method performs the most granular invalidation. It uses the _id of the changed document to craft highly specific patterns, ensuring that only the cache entries related to that exact document are removed.
Graceful Shutdown: The upgraded stop_monitoring method ensures that all monitoring threads and database connections are closed cleanly and safely, preventing resource leaks.
Fallback Polling: For older database systems or configurations that do not support change streams, it includes a _fallback_polling_monitor. This method periodically "wakes up" (e.g., every 30 seconds) and invalidates cache tags associated with the collection. This is less efficient than real-time change streams but provides a robust fallback.
Dynamic Configuration: The add_collection_mapping method allows you to add new database collections to monitor on the fly, even after the system has started.

Class CacheInvalidationStrategy
This class is a collection of static methods that implement more advanced, proactive cache management policies. These strategies are not reactive to database events but instead manage the cache's health based on its own state and metrics.
time_based_invalidation: This method can be called to perform a manual cleanup of all cache entries that are older than a specified age (e.g., older than 1 hour), regardless of their individual TTL.
memory_pressure_invalidation: This strategy helps enforce a strict memory limit. If the number of items in the cache grows beyond a target size, it will remove the least valuable items (based on a combination of last access time and access count) until the cache is back down to its target size.
adaptive_ttl_adjustment: This is an intelligent, self-tuning mechanism. It monitors the cache's hit_rate (from the CacheStats class).
If the hit rate is too low, it assumes the cache entries are expiring too quickly and automatically increases the default TTL to improve performance.
If the hit rate is extremely high, it might mean the data could be getting stale, so it cautiously decreases the default TTL to prioritize data freshness.
