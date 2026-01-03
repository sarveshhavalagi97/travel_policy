import os
import json
from datetime import datetime
from typing import Dict, Any, List
import uuid
import re
from dotenv import load_dotenv
from pymongo import MongoClient
from pydantic import BaseModel, Field

# Fixed LangChain imports
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from urllib.parse import quote_plus

# Cache management
from enhanced_cache_system import EnhancedInMemoryCache, cached, CacheEventType
from db_change_monitor import DatabaseChangeMonitor, CacheInvalidationStrategy
from datetime import datetime, timedelta

# LangGraph for agent creation
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from functools import lru_cache
import threading

# Thread-safe cache for constraint lookups
enhanced_cache = EnhancedInMemoryCache(
    max_size=10000,          # Maximum number of cache entries
    default_ttl=3600,        # 1 hour default TTL
    cleanup_interval=300,    # Clean up every 5 minutes
    max_memory_mb=256        # Maximum 256MB cache size
)

# ----------------------------------------------------------------------
# 1. SETUP
# ----------------------------------------------------------------------
load_dotenv()
MONGODB_URI = os.getenv("MONGODB_URI")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not MONGODB_URI or not GOOGLE_API_KEY:
    raise ValueError("Missing required environment variables: MONGODB_URI and/or GOOGLE_API_KEY")


client = MongoClient(
    MONGODB_URI,
    maxPoolSize=50,  # Maximum number of connections
    minPoolSize=5,   # Minimum number of connections
    maxIdleTimeMS=30000,  # Close connections after 30 seconds of inactivity
    waitQueueTimeoutMS=5000,  # Wait 5 seconds for connection from pool
    serverSelectionTimeoutMS=5000,  # Wait 5 seconds for server selection
    socketTimeoutMS=20000,  # Socket timeout
    connectTimeoutMS=20000,  # Connection timeout
    retryWrites=True,  # Enable retry writes
    readPreference='primaryPreferred'  # Read from primary, fallback to secondary
)

# Initialize database change monitor for automatic cache invalidation
db_change_monitor = DatabaseChangeMonitor(enhanced_cache, client)

db = client.get_database("chatbot_db")
tp_profile = db.tp_profile
tp_usersegment = db.tp_usersegment
tp_travelpolicy = db.tp_travelpolicy
tp_policyconstraints = db.tp_policyconstraints

# ----------------------------------------------------------------------
# 1. SETUP (Continued)
# ----------------------------------------------------------------------

def create_application_indexes():
    print("🚀 Ensuring database indexes are up to date...")
    
    # Existing indexes
    tp_usersegment.create_index([("Profiles", 1)])
    print("  - Index for 'tp_usersegment' on 'Profiles' is present.")
    
    tp_usersegment.create_index([("Tags.TagId", 1)])
    print("  - Index for 'tp_usersegment' on 'Tags.TagId' is present.")

    tp_travelpolicy.create_index([
        ("TaasId", 1), ("TmcId", 1), ("TmcEntityId", 1),
        ("OrgId", 1), ("OrgEntityId", 1), ("UserSegmentId", 1), ("IsDefault", 1)
    ])
    print("  - Compound index for 'tp_travelpolicy' is present.")
    
    # NEW CRITICAL INDEXES FOR PERFORMANCE
    tp_policyconstraints.create_index([("Name", 1)])
    print("  - Index for 'tp_policyconstraints' on 'Name' is present.")
    
    tp_travelpolicy.create_index([("Constraints.PolicyConstraintId", 1)])
    print("  - Index for 'tp_travelpolicy' on 'Constraints.PolicyConstraintId' is present.")
    
    # Index for policy resolution optimization
    tp_travelpolicy.create_index([
        ("UserSegmentId", 1), ("IsDefault", 1), ("TaasId", 1), ("TmcId", 1)
    ])
    print("  - Optimized index for policy resolution is present.")
    
    print("✅ All database indexes are ready.")

# Initialize model correctly
model = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0
)
print("✅ Successfully initialized Gemini model and DB connection")
create_application_indexes()


# ----------------------------------------------------------------------
# 2. PROMPT TEMPLATES (These are now used INSIDE the tool)
# ----------------------------------------------------------------------
CONSTRAINT_NAMES_LIST = [
    "Booking Date (DDMMYY)", "Departure Date (DDMMYY)", "Number of Travellers in a booking",
    "Trip Cost Range", "Allowed Airlines", "Flight Duration", "Flight Fare",  "Flight Trip Type",
    "Departure Time (HH:MM)", "Departure Days (List of days of the week)",
    "Number of Layover Stops", "Cabin class", "Departure Airport"
]

PROMPT_NLU_INTERPRETER = """
You are a highly intelligent Natural Language Understanding engine for a corporate travel policy chatbot.
Your ONLY task is to analyze the user's query and extract a list of ALL policy constraints they are asking about.
Your output must be a valid JSON object containing a single key "constraints_to_check", which is a list of objects.
Each object in the list must contain "constraint_name" and "user_value".

### Important Instructions:
- If the user is asking about limits, rules, or "what is allowed" (without specifying a value), use "unknown" as the user_value
- If the user provides a specific value to check, use that value
- Always use "unknown" when they're asking informational questions about policy limits
- If the user's query implies a "return" or "round trip", the "Flight Trip Type" is "Return".
- If the user's query implies a "one-way" trip, the "Flight Trip Type" is "Onward".
- If the user is asking for information about limits/rules (like "what's the limit"), use "unknown" as the user_value.
- If the user asks about "all policies" or "what policies apply to me", respond with constraints_to_check as string "ALL_CONSTRAINTS"

### Predefined Policy Constraints:
""" + json.dumps(CONSTRAINT_NAMES_LIST, indent=2) + """

### Examples:

User Query: "Can I book a flight on September 5th, 2025?"
JSON Output: {{"constraints_to_check": [{{"constraint_name": "Booking Date (DDMMYY)", "user_value": "2025-09-05"}}]}}

User Query: "What if there are 3 of us traveling?"
JSON Output: {{"constraints_to_check": [{{"constraint_name": "Number of Travellers in a booking", "user_value": "3"}}]}}

User Query: "What is the limit of group size?"
JSON Output: {{"constraints_to_check": [{{"constraint_name": "Number of Travellers in a booking", "user_value": "unknown"}}]}}

User Query: "What are the rules for departure dates?"
JSON Output: {{"constraints_to_check": [{{"constraint_name": "Departure Date (DDMMYY)", "user_value": "unknown"}}]}}

User Query: "Can I book a flight for my team (5 people) that departs on Oct 1st?"
JSON Output: {{"constraints_to_check": [
    {{"constraint_name": "Number of Travellers in a booking", "user_value": "5"}},
    {{"constraint_name": "Departure Date (DDMMYY)", "user_value": "2025-10-01"}}
    
User Query: "I want to depart from bangalore to london and return back"
JSON Output: {{"constraints_to_check": [
    {{"constraint_name": "Departure Airport", "user_value": "bangalore"}},
    {{"constraint_name": "Flight Trip Type", "user_value": "Return"}}
]}}

User Query: "Can I book a one-way flight from Mumbai in an economy seat?"
JSON Output: {{"constraints_to_check": [
    {{"constraint_name": "Flight Trip Type", "user_value": "Onward"}},
    {{"constraint_name": "Departure Airport", "user_value": "Mumbai"}},
    {{"constraint_name": "Cabin class", "user_value": "Economy"}} ]}}
    
User Query: "what are the policies that are applicable to me"
JSON Output: {"constraints_to_check": "ALL_CONSTRAINTS"}

User Query: "what is policy applicable to me about booking tickets"
JSON Output: {"constraints_to_check": [{"constraint_name": "Booking Date (DDMMYY)", "user_value": "unknown"}]}

User Query: "tell me about my travel policies"
JSON Output: {"constraints_to_check": "ALL_CONSTRAINTS"}
]}}
"""

# ----------------------------------------------------------------------
# 3. THE RULE ENGINE (This section is unchanged)
# ----------------------------------------------------------------------
class PolicyEngine:
    
    def __init__(self):
        # Initialize enhanced cache tags for different data types
        self.cache_tags = {
            'profile': {'profile'},
            'segment': {'segment', 'policy'},
            'policy': {'policy'},
            'constraint': {'constraint', 'policy'}
        }
        
    def _find_profile_by_id(self, profile_id_str: str) -> Dict[str, Any]:
        """Enhanced version with caching"""
        cache_key = f"profile_{profile_id_str}"
        
        # Try cache first
        cached_result = enhanced_cache.get(cache_key)
        if cached_result is not None:
            # If cache returns a special "inactive" marker, we respect it
            if cached_result == "INACTIVE_PROFILE":
                print(f"    [Cache HIT] Profile {profile_id_str} is known to be INACTIVE.")
                return None
            print(f"    [Cache HIT] Profile {profile_id_str}")
            return cached_result
    
        print(f"    [Cache MISS] Searching for profile with STRING _id: {profile_id_str}")
        result = tp_profile.find_one({"_id": profile_id_str, "IsActive": True})
        
        if result:
            # Cache the valid, active profile
            enhanced_cache.set(cache_key, result, ttl=1800, tags=self.cache_tags['profile'])
        else:
            # Check if the profile exists but is inactive
            inactive_profile = tp_profile.find_one({"_id": profile_id_str})
            if inactive_profile:
                print(f"    [PolicyEngine] Profile {profile_id_str} found but it is INACTIVE.")
                # Cache a special marker to avoid hitting the DB again for this inactive profile
                enhanced_cache.set(cache_key, "INACTIVE_PROFILE", ttl=1800, tags=self.cache_tags['profile'])
            else:
                print(f"    [PolicyEngine] Profile {profile_id_str} NOT FOUND.")
            
        return result


    def _find_applicable_segments(self, profile_doc: Dict) -> List[str]:
        """
        [UPDATED VERSION] Determines which user segments a profile belongs to by implementing
        the new sequential logic: profile ID first, then tag matching only if no profile match.
        """
        if not profile_doc:
            return []

        profile_id_str = profile_doc.get("_id")
        
        # Caching logic remains the same
        profile_hash = enhanced_cache._generate_key(
            profile_id_str,
            profile_doc.get("Tags", []),
            profile_doc.get("Gender", {})
        )
        cache_key = f"segments_{profile_hash}"
        
        cached_result = enhanced_cache.get(cache_key)
        if cached_result is not None:
            print(f"    [Cache HIT] Segments for profile {profile_id_str}")
            return cached_result
        
        print(f"    [Cache MISS] Finding segments for profile: {profile_id_str} using new programmatic logic.")
        
        # 1. Prepare all of the user's tags into a simple map for fast lookups.
        user_tags_map = {
            tag.get("TagId"): tag.get("ValueId")
            for tag in profile_doc.get("Tags", [])
            if tag.get("TagId") and tag.get("ValueId")
        }
        # Also include the Gender tag.
        gender_tag = profile_doc.get("Gender")
        if isinstance(gender_tag, dict) and gender_tag.get("TagId"):
            user_tags_map[gender_tag.get("TagId")] = gender_tag.get("ValueId")

        print(f"    [Debug] User tags map: {user_tags_map}")

        # 2. Fetch all active user segments to evaluate them programmatically.
        all_active_segments = list(tp_usersegment.find({"IsActive": True}))
        print(f"    [Debug] Found {len(all_active_segments)} active segments to evaluate")
        
        applicable_segment_ids = set()

        for segment in all_active_segments:
            segment_id = segment["_id"]
            segment_name = segment.get("Name", "Unknown")
            
            # NEW REQUIREMENT 1: Check for direct profile ID match FIRST
            segment_profiles = segment.get("Profiles", [])
            if profile_id_str in segment_profiles:
                print(f"    [Match] Profile ID directly found in segment '{segment_name}' ({segment_id})")
                applicable_segment_ids.add(segment_id)
                # CRITICAL: Skip tag evaluation if profile ID matches directly
                continue 

            # NEW REQUIREMENT 1b: Only if no profile match, then evaluate tag rules
            segment_tag_rules = segment.get("Tags", [])
            if segment_tag_rules:
                print(f"    [Debug] Evaluating tag rules for segment '{segment_name}'")
                if self._does_user_satisfy_tag_rules(user_tags_map, segment_tag_rules):
                    print(f"    [Match] Tag rules satisfied for segment '{segment_name}' ({segment_id})")
                    applicable_segment_ids.add(segment_id)
                else:
                    print(f"    [No Match] Tag rules NOT satisfied for segment '{segment_name}'")
            else:
                print(f"    [Debug] No tag rules defined for segment '{segment_name}'")

        final_segment_list = list(applicable_segment_ids)
        
        # Cache the result
        enhanced_cache.set(
            cache_key,
            final_segment_list,
            ttl=1800,
            tags=self.cache_tags['segment']
        )
            
        print(f"    [PolicyEngine] Found {len(final_segment_list)} ACTIVE applicable segments: {final_segment_list}")
        return final_segment_list

    def _does_user_satisfy_tag_rules(self, user_tags_map: Dict[str, str], segment_tag_rules: List[Dict]) -> bool:
        """
        [CORRECTED VERSION] Evaluates if a user's tags satisfy a segment's tag rules.
        The user only needs to match the TagIds they have in common with the segment.
        """
        print(f"    [Debug] Evaluating tag rules. User has tags: {list(user_tags_map.keys())}")
        
        # Find TagIds that exist in BOTH user profile and segment rules
        segment_tag_ids = {rule.get("TagId") for rule in segment_tag_rules}
        common_tag_ids = set(user_tags_map.keys()).intersection(segment_tag_ids)
        
        print(f"    [Debug] Segment requires tags: {segment_tag_ids}")
        print(f"    [Debug] Common tags to evaluate: {common_tag_ids}")
        
        # If no common tags, user doesn't qualify for this segment
        if not common_tag_ids:
            print(f"    [Debug] No common tags found - user doesn't qualify")
            return False
        
        # Track evidence for final decision
        found_inclusion = False
        found_exclusion = False
        evaluation_details = []

        # Only evaluate rules for TagIds that the user actually has
        for rule in segment_tag_rules:
            segment_tag_id = rule.get("TagId")
            
            # Skip rules for TagIds the user doesn't have
            if segment_tag_id not in user_tags_map:
                print(f"    [Debug] Skipping rule for tag {segment_tag_id} (user doesn't have this tag)")
                continue
                
            user_value_id = user_tags_map.get(segment_tag_id)
            
            # Check for explicit EXCLUSIONS
            if "ExcludedValues" in rule:
                excluded_values = rule["ExcludedValues"]
                if user_value_id in excluded_values:
                    found_exclusion = True
                    evaluation_details.append(f"EXCLUDED by tag {segment_tag_id} (user value {user_value_id} in excluded list {excluded_values})")
                else:
                    evaluation_details.append(f"PASSED exclusion for tag {segment_tag_id} (user value {user_value_id} not in excluded list {excluded_values})")

            # Check for explicit INCLUSIONS  
            elif "IncludedValues" in rule:
                included_values = rule["IncludedValues"]
                if user_value_id in included_values:
                    found_inclusion = True
                    evaluation_details.append(f"INCLUDED by tag {segment_tag_id} (user value {user_value_id} in included list {included_values})")
                else:
                    evaluation_details.append(f"NOT INCLUDED by tag {segment_tag_id} (user value {user_value_id} not in included list {included_values})")

            # Handle simple tag presence (no inclusion/exclusion lists)
            else:
                found_inclusion = True
                evaluation_details.append(f"INCLUDED by tag {segment_tag_id} (no restrictions, just presence required)")

        # Print detailed evaluation
        for detail in evaluation_details:
            print(f"    [Debug] {detail}")
        
        # Apply the "inclusion overrides exclusion" principle
        if found_inclusion:
            print(f"    [Debug] Final result: INCLUDED (inclusion found, overrides any exclusions)")
            return True
        
        # If no inclusions found, check if we only had exclusions and passed them all
        if not found_inclusion and not found_exclusion:
            # This means we had only exclusion rules and the user passed all of them
            has_only_exclusion_rules = all("ExcludedValues" in rule for rule in segment_tag_rules if rule.get("TagId") in common_tag_ids)
            if has_only_exclusion_rules:
                print(f"    [Debug] Final result: INCLUDED (passed all exclusion rules for common tags)")
                return True

        print(f"    [Debug] Final result: EXCLUDED")
        return False
    
    # This function filters the entire tp_travelpolicy collection based on the user's org prams and segments, with full support for wildcards (*)
    def _resolve_policies(self, profile_doc: Dict, segment_ids: List[str]) -> List[Dict]:
        """Enhanced version with caching"""
        if not profile_doc:
            print("    [PolicyEngine] Cannot resolve policies without a profile document.")
            return []

        # Create cache key based on profile and segments
        profile_data = {
            field: profile_doc.get(field) 
            for field in ["TaasId", "TmcId", "TmcEntityId", "OrgId", "OrgEntityId"]
        }
        cache_key = f"policies_{enhanced_cache._generate_key(profile_data, segment_ids)}"
        
        # Try cache first
        cached_result = enhanced_cache.get(cache_key)
        if cached_result is not None:
            print(f"    [Cache HIT] Policies for profile")
            return cached_result

        print(f"    [Cache MISS] Resolving policies...")
        
        org_query = {}
        org_fields = ["TaasId", "TmcId", "TmcEntityId", "OrgId", "OrgEntityId"]
        for field in org_fields:
            user_value = profile_doc.get(field)
            if user_value == "*":
                pass
            elif user_value is not None:
                org_query[field] = {"$in": [user_value, "*"]}
        
        pipeline = [
            {
                "$match": {
                    **org_query,
                    "IsActive": True,
                    "$or": [
                        {"UserSegmentId": {"$in": segment_ids}},
                        {"UserSegmentId": "*"},
                        {"IsDefault": True}
                    ]
                }
            },
            {
                "$addFields": {
                    "priority": {
                        "$switch": {
                            "branches": [
                                {"case": {"$in": ["$UserSegmentId", segment_ids]}, "then": 1},
                                {"case": {"$eq": ["$UserSegmentId", "*"]}, "then": 2},
                                {"case": {"$eq": ["$IsDefault", True]}, "then": 3}
                            ],
                            "default": 99
                        }
                    }
                }
            },
            {"$sort": {"priority": 1}},
            {"$limit": 50}
        ]

        all_matched_policies = list(tp_travelpolicy.aggregate(pipeline))
        
        if not all_matched_policies:
            return []

        highest_priority_found = all_matched_policies[0]["priority"]
        
        if highest_priority_found == 1:
            result = [p for p in all_matched_policies if p["priority"] == 1]
        else:
            result = [all_matched_policies[0]]
        
        # Cache the result
        enhanced_cache.set(
            cache_key,
            result,
            ttl=1800,  # 30 minutes
            tags=self.cache_tags['policy']
        )
        
        print(f"    [PolicyEngine] Found {len(result)} applicable policies.")
        return result
        
    # It take a human-readable constraint name provided by the AI (e.g., "Booking Date (DDMMYY)") and find its corresponding unique document in the tp_policyconstraints collection.
    def _get_constraint_info(self, constraint_name: str) -> Dict:
        """Enhanced version with caching"""
        cache_key = f"constraint_{constraint_name}"
        
        # Try cache first
        cached_result = enhanced_cache.get(cache_key)
        if cached_result is not None:
            print(f"    [Cache HIT] Constraint: {constraint_name}")
            return cached_result
        
        print(f"    [Cache MISS] Searching for constraint: {constraint_name}")
        
        # Try exact match first (fastest)
        result = tp_policyconstraints.find_one({"Name": constraint_name})
        
        # Fallback to case-insensitive search if exact match fails
        if not result:
            escaped_name = re.escape(constraint_name)
            result = tp_policyconstraints.find_one({"Name": {"$regex": f"^{escaped_name}$", "$options": "i"}})
        
        # Cache the result (even if None)
        enhanced_cache.set(
            cache_key,
            result,
            ttl=7200,  # 2 hours for constraint definitions (rarely change)
            tags=self.cache_tags['constraint']
        )
        
        return result
    
    def _get_constraint_doc_by_any_id(self, constraint_id_str: str) -> Dict:
        """Enhanced version with caching"""
        cache_key = f"constraint_by_id_{constraint_id_str}"
        
        # Try cache first
        cached_result = enhanced_cache.get(cache_key)
        if cached_result is not None:
            return cached_result
        
        if not constraint_id_str:
            return None

        doc = tp_policyconstraints.find_one({"_id": constraint_id_str})
        
        enhanced_cache.set(
            cache_key,
            doc,
            ttl=7200,  # 2 hours
            tags=self.cache_tags['constraint']
        )
        
        if not doc:
            print(f"    [PolicyEngine] Could not find constraint with string _id: '{constraint_id_str}'")
            
        return doc


    def _get_date_string_from_rule(self, rule: Dict) -> str:
        """
        A safe helper to extract a date string from a rule's MatchValue,
        which can be either a string or a dictionary like {"$date": "..."}.
        """
        if not rule or "RuleOptions" not in rule or not rule["RuleOptions"]:
            return None
        
        match_value = rule["RuleOptions"][0].get("MatchValue")
        
        if isinstance(match_value, dict):
            # Handles the {"$date": "YYYY-MM-DDTHH:MM:SSZ"} format
            return match_value.get("$date", "").split('T')[0]
        elif isinstance(match_value, str):
            # Handles simple string formats like "DD/MM/YY" or ".*"
            return match_value
            
        return None
    
    def _evaluate_date_range(self, policy_rules: List[Dict], user_value_str: str, constraint_name: str) -> Dict:
        """
        [CORRECTED VERSION] Universal handler for all date-related constraints.
        This version correctly handles multi-rule date ranges.
        """
        
        def parse_any_date(date_str):
            for fmt in ('%Y-%m-%d', '%d/%m/%y', '%d/%m/%Y'):
                try:
                    return datetime.strptime(date_str, fmt)
                except (ValueError, TypeError):
                    pass
            if isinstance(date_str, str) and date_str.strip() in [".*", ".*.*"]:
                return "REGEX_WILDCARD"
            raise ValueError(f"Date string '{date_str}' did not match any known format.")

        # --- Step 1: Handle Informational Queries ("unknown") ---
        if user_value_str is None or user_value_str == "unknown":
            
            if len(policy_rules) > 1:
                start_rule = next((r for r in policy_rules if r.get("RuleDisplayOrder") == 0), None)
                end_rule = next((r for r in policy_rules if r.get("RuleDisplayOrder") == 1), None)

                if not start_rule or not end_rule:
                    return {"is_compliant": True, "reason": f"Policy for '{constraint_name}' is a multi-part rule but is misconfigured."}

                start_match_type = start_rule["RuleOptions"][0].get("MatchType", "N/A").lower().replace("_", "-")
                start_value = self._get_date_string_from_rule(start_rule)
                
                end_match_type = end_rule["RuleOptions"][0].get("MatchType", "N/A").lower().replace("_", "-")
                end_value = self._get_date_string_from_rule(end_rule)

                reason = (f"For '{constraint_name}', the policy has two conditions that must be met:\n"
                        f"• The Start Date rule is: '{start_match_type} {start_value}'\n"
                        f"• The End Date rule is: '{end_match_type} {end_value}'")
                return {"is_compliant": True, "reason": reason}
            
            elif policy_rules:
                rule = policy_rules[0]
                match_type = rule["RuleOptions"][0].get("MatchType", "equals_to").lower().replace("_", "-")
                policy_value_str = self._get_date_string_from_rule(rule)
                reason = f"For '{constraint_name}', the policy rule is: '{match_type} {policy_value_str}'."
                return {"is_compliant": True, "reason": reason}
            else:
                return {"is_compliant": True, "reason": f"No specific rules found for '{constraint_name}'."}

        # --- Step 2: Parse user date ---
        try:
            user_date = parse_any_date(user_value_str)
        except ValueError as e:
            return {"is_compliant": False, "reason": f"Your input date is invalid. Error: {e}"}

        # --- Step 3: Handle multi-rule date ranges ---
        if len(policy_rules) > 1:
            # This is a date range with start and end rules
            start_rule = next((r for r in policy_rules if r.get("RuleDisplayOrder") == 0), None)
            end_rule = next((r for r in policy_rules if r.get("RuleDisplayOrder") == 1), None)
            
            if not start_rule or not end_rule:
                return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' has multiple rules but is misconfigured."}
            
            start_val_str = self._get_date_string_from_rule(start_rule)
            end_val_str = self._get_date_string_from_rule(end_rule)
            
            try:
                start_date = parse_any_date(start_val_str)
                end_date = parse_any_date(end_val_str)
            except ValueError as e:
                return {"is_compliant": False, "reason": f"Policy date configuration is invalid. Error: {e}"}
            
            if "REGEX_WILDCARD" in [start_date, end_date]:
                is_compliant = True
            else:
                # THE CRITICAL FIX: For date ranges, check if user date falls within the range
                start_match_type = start_rule["RuleOptions"][0].get("MatchType", "").lower().replace("_", "-")
                end_match_type = end_rule["RuleOptions"][0].get("MatchType", "").lower().replace("_", "-")
                
                # Check start date condition
                start_ok = False
                if start_match_type == "greater-than-or-equals-to":
                    start_ok = user_date >= start_date
                elif start_match_type == "greater-than":
                    start_ok = user_date > start_date
                elif start_match_type == "exactly-matches":
                    start_ok = user_date >= start_date  # For ranges, exactly-matches means "from this date"
                else:
                    start_ok = user_date >= start_date  # Default to inclusive
                
                # Check end date condition
                end_ok = False
                if end_match_type == "less-than-or-equals-to":
                    end_ok = user_date <= end_date
                elif end_match_type == "less-than":
                    end_ok = user_date < end_date
                elif end_match_type == "exactly-matches":
                    end_ok = user_date <= end_date  # For ranges, exactly-matches means "until this date"
                else:
                    end_ok = user_date <= end_date  # Default to inclusive
                
                is_compliant = start_ok and end_ok
            
            if is_compliant:
                reason = f"Your date '{user_value_str}' for '{constraint_name}' is compliant with the policy range ({start_val_str} to {end_val_str})."
                return {"is_compliant": True, "reason": reason}
            else:
                reason = f"Your date '{user_value_str}' for '{constraint_name}' is out-of-policy. The allowed range is from {start_val_str} to {end_val_str}."
                return {"is_compliant": False, "reason": reason}

        # --- Step 4: Handle single-rule date comparisons ---
        else:
            rule = policy_rules[0] if policy_rules else None
            if not rule or not rule.get("RuleOptions"):
                return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' is misconfigured."}

            match_type = rule["RuleOptions"][0].get("MatchType", "equals_to").lower().replace("_", "-")
            policy_value_str = self._get_date_string_from_rule(rule)
            if policy_value_str is None:
                return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' is missing a MatchValue."}

            try:
                policy_date = parse_any_date(policy_value_str)
            except ValueError as e:
                return {"is_compliant": False, "reason": f"Policy date configuration is invalid. Error: {e}"}

            if policy_date == "REGEX_WILDCARD":
                is_compliant = True
            else:
                if match_type == "greater-than":
                    is_compliant = user_date > policy_date
                elif match_type == "less-than":
                    is_compliant = user_date < policy_date
                elif match_type == "equals-to" or match_type == "exactly-matches":
                    is_compliant = user_date == policy_date
                elif match_type == "greater-than-or-equals-to":
                    is_compliant = user_date >= policy_date
                elif match_type == "less-than-or-equals-to":
                    is_compliant = user_date <= policy_date
                else:
                    return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' has an unknown operator: '{match_type}'."}

            if is_compliant:
                reason = f"Your date '{user_value_str}' for '{constraint_name}' is compliant with the policy rule ('{match_type} {policy_value_str}')."
                return {"is_compliant": True, "reason": reason}
            else:
                reason = f"Your date '{user_value_str}' for '{constraint_name}' is out-of-policy. It violates the rule ('{match_type} {policy_value_str}')."
                return {"is_compliant": False, "reason": reason}
        

    def _evaluate_integer_regex(self, policy_rules_list: List, user_value_str: str, constraint_name: str) -> Dict:
        """
        [DEFINITIVE VERSION] Universal handler for integer-based constraints.
        - Acts as a router: detects if the input is a single rule or a list of multiple policy rules.
        - For informational queries with multiple policies, it describes ALL of them.
        - For compliance checks with multiple policies, it enforces that ALL rules must pass (AND logic).
        - For single policies, it correctly handles both range-based and single-value rules.
        """
        
        # Check if the input is a list of (policy, rule) tuples, which indicates a multi-policy evaluation.
        if isinstance(policy_rules_list, list) and len(policy_rules_list) > 0 and isinstance(policy_rules_list[0], tuple):
            
            # --- Path A: Multi-Policy Informational Query ---
            if user_value_str == "unknown":
                informational_reasons = []
                for policy, constraint_rule in policy_rules_list:
                    guest_tag = " (Guests)" if policy.get("ApplicableForGuests") else ""
                    policy_name_with_tag = f"• From '{policy.get('Name')}{guest_tag}'"
                    # Call this function recursively with the single rule's "Rules" array to get its description.
                    single_rule_result = self._evaluate_integer_regex(constraint_rule["Rules"], "unknown", constraint_name)
                    core_reason = single_rule_result['reason'].split(f"For '{constraint_name}', ")[-1]
                    informational_reasons.append(f"{policy_name_with_tag}: {core_reason}")
                
                final_reason = f"For '{constraint_name}', the following rule(s) apply:\n" + "\n".join(informational_reasons)
                return {"is_compliant": True, "reason": final_reason}
            
            # --- Path B: Multi-Policy Compliance Check (Strict AND logic) ---
            else:
                all_pass = True
                non_compliant_reasons = []
                for policy, constraint_rule in policy_rules_list:
                    # Call this function recursively to evaluate each rule individually.
                    result = self._evaluate_integer_regex(constraint_rule["Rules"], user_value_str, constraint_name)
                    if not result["is_compliant"]:
                        all_pass = False
                        # Extract the specific reason for the failure for this one policy.
                        reason = f"'{policy.get('Name')}' ({result['reason'].split('out-of-policy. ')[-1]})"
                        non_compliant_reasons.append(reason)
                
                if all_pass:
                    return {"is_compliant": True, "reason": "Your request is compliant with all applicable integer-based policies."}
                else:
                    return {"is_compliant": False, "reason": f"Your request is out-of-policy because it violates the following rule(s): {', '.join(non_compliant_reasons)}"}
        
        # If the code reaches here, it's processing a single policy's rules.
        policy_rules = policy_rules_list
        
        # --- Part 1: Handle Informational Queries for a SINGLE policy ---
        if user_value_str is None or user_value_str == "unknown":
            if len(policy_rules) > 1: # Indicates a range within a single policy
                min_rule = policy_rules[0]
                max_rule = policy_rules[1]
                min_op_str = min_rule["RuleOptions"][0].get("MatchType", "greater_than").replace("_", " ").title()
                min_val = min_rule["RuleOptions"][0].get("MatchValue")
                max_op_str = max_rule["RuleOptions"][0].get("MatchType", "less_than_or_equal_to").replace("_", " ").title()
                max_val = max_rule["RuleOptions"][0].get("MatchValue")
                reason = f"For '{constraint_name}', the number must be '{min_op_str} {min_val}' AND '{max_op_str} {max_val}'."
                return {"is_compliant": True, "reason": reason}
            elif policy_rules: # Handle a single value rule
                rule = policy_rules[0]
                match_type = rule["RuleOptions"][0].get("MatchType", "equals_to").lower().replace("_", "-")
                policy_value = rule["RuleOptions"][0].get("MatchValue")
                limit_explanation = {
                    "greater-than": f"must be greater than {policy_value}",
                    "less-than": f"must be less than {policy_value}",
                    "equals-to": f"must be exactly {policy_value}",
                    "greater-than-or-equal-to": f"can be {policy_value} or more",
                    "less-than-or-equal-to": f"can be up to {policy_value}"
                }.get(match_type, f"follows the rule '{match_type} {policy_value}'")
                reason = f"For '{constraint_name}', the policy limit is: {limit_explanation}."
                return {"is_compliant": True, "reason": reason}
            else:
                return {"is_compliant": True, "reason": f"No specific rules found for '{constraint_name}'."}

        # --- Part 2: Handle Specific Value Checks for a SINGLE policy ---
        try:
            user_value = int(user_value_str)
        except ValueError:
            return {"is_compliant": False, "reason": f"Invalid number format for '{constraint_name}': '{user_value_str}'."}

        if len(policy_rules) > 1 and policy_rules[0].get("RuleOptions") and policy_rules[1].get("RuleOptions"):
            min_rule_options = policy_rules[0]["RuleOptions"][0]
            max_rule_options = policy_rules[1]["RuleOptions"][0]
            min_op = min_rule_options.get("MatchType", "").lower().replace("_", "-")
            max_op = max_rule_options.get("MatchType", "").lower().replace("_", "-")
            min_val = int(min_rule_options.get("MatchValue", 0))
            max_val = int(max_rule_options.get("MatchValue", 0))

            min_ok = (min_op == "greater-than" and user_value > min_val) or \
         (min_op == "greater-than-or-equal-to" and user_value >= min_val) or \
         (min_op == "greater-than-or-equals-to" and user_value >= min_val)
            max_ok = (max_op == "less-than" and user_value < max_val) or \
         (max_op == "less-than-or-equal-to" and user_value <= max_val) or \
         (max_op == "less-than-or-equals-to" and user_value <= max_val)
            
            is_compliant = min_ok and max_ok
            reason_template = f"compliant with the allowed range ({min_val} to {max_val})." if is_compliant else f"out-of-policy. The allowed range is between {min_val} and {max_val}."
            return {"is_compliant": is_compliant, "reason": f"Your value of {user_value} for '{constraint_name}' is {reason_template}"}

        # Fallback to single-value logic
        rule = policy_rules[0] if policy_rules else None
        if not rule or "RuleOptions" not in rule or not rule["RuleOptions"]:
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' is misconfigured."}

        match_type = rule["RuleOptions"][0].get("MatchType", "equals_to").lower().replace("_", "-")
        policy_value = int(rule["RuleOptions"][0].get("MatchValue"))

        is_compliant = False
        if match_type == "greater-than": is_compliant = user_value > policy_value
        elif match_type == "less-than": is_compliant = user_value < policy_value
        elif match_type == "equals-to": is_compliant = user_value == policy_value
        elif match_type == "greater-than-or-equal-to": is_compliant = user_value >= policy_value
        elif match_type == "less-than-or-equal-to": is_compliant = user_value <= policy_value
        elif match_type == "less-than-or-equals-to": is_compliant = user_value <= policy_value
        elif match_type == "greater-than-or-equals-to": is_compliant = user_value >= policy_value
        else:
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' has an unknown operator: '{match_type}'."}

        reason_template = f"compliant with the policy rule ('{match_type} {policy_value}')." if is_compliant else f"out-of-policy. The rule is ('{match_type} {policy_value}')."
        return {"is_compliant": is_compliant, "reason": f"Your value of {user_value} for '{constraint_name}' is {reason_template}"}
        

    def _evaluate_string_contains_regex(self, policy_rules_list: List, user_value_str: str, constraint_name: str) -> Dict:
        """
        [DEFINITIVE VERSION] Universal handler for string-based constraints.
        - Acts as a router to handle single vs. multiple policies.
        - Correctly processes multiple RuleOptions (OR conditions) within a single rule.
        - Implements "any-pass" compliance logic for multiple policies.
        """
        # --- Step 1: Check if we are handling a single rule or a list of policies ---
        is_multi_policy = (isinstance(policy_rules_list, list) and 
                        len(policy_rules_list) > 0 and 
                        isinstance(policy_rules_list[0], tuple))

        # --- Step 2: Handle Informational Queries ("unknown") ---
        if user_value_str is None or user_value_str == "unknown":
            all_options = set()
            
            # Determine the source of rules (single policy vs list of policies)
            rules_to_describe = []
            if is_multi_policy:
                for policy_info, constraint_rule in policy_rules_list:
                    # Add a reference to the policy name for the description
                    for rule in constraint_rule.get("Rules", []):
                        rule['_policy_name'] = policy_info.get("Name", "Unnamed Policy")
                        rules_to_describe.append(rule)
            else: # It's a single policy
                rules_to_describe = policy_rules_list

            # Gather all unique options from all rules
            for rule in rules_to_describe:
                for option in rule.get("RuleOptions", []):
                    val = option.get("MatchValue")
                    if val:
                        # Add policy name for context
                        policy_name_context = f" (from '{rule.get('_policy_name')}')" if '_policy_name' in rule else ""
                        all_options.add(f"'{val}'{policy_name_context}")
            
            if not all_options:
                return {"is_compliant": True, "reason": f"No specific options are defined for '{constraint_name}'."}

            options_str = ", ".join(sorted(list(all_options)))
            reason = f"For '{constraint_name}', the allowed options include: {options_str}."
            return {"is_compliant": True, "reason": reason}

        # --- Step 3: Handle Compliance Checks ---
        user_value = user_value_str.lower().strip()
        
        # Determine the source of rules to check against
        rules_to_check = []
        if is_multi_policy:
            for _, constraint_rule in policy_rules_list:
                rules_to_check.extend(constraint_rule.get("Rules", []))
        else:
            rules_to_check = policy_rules_list
        
        if not rules_to_check:
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' is misconfigured."}

        is_compliant = False
        
        for rule in rules_to_check:
            match_type = rule["RuleOptions"][0].get("MatchType", "contains").lower().replace("_", "-")
            
            # Loop through ALL options within this rule
            for option in rule.get("RuleOptions", []):
                policy_value_str = option.get("MatchValue")
                if policy_value_str is None:
                    continue
                
                policy_value = policy_value_str.lower().strip()
                
                # Perform the correct comparison
                match_found = False
                if match_type == "exactly-matches":
                    match_found = (user_value == policy_value)
                elif match_type == "contains":
                    match_found = (policy_value in user_value)
                elif match_type == "does-not-exactly-match":
                    match_found = (user_value != policy_value)
                elif match_type == "does-not-contain":
                    match_found = (policy_value not in user_value)
                elif match_type == "begins-with":
                    match_found = user_value.startswith(policy_value)
                elif match_type == "does-not-begin-with":
                    match_found = not user_value.startswith(policy_value)
                elif match_type == "ends-with":
                    match_found = user_value.endswith(policy_value)
                elif match_type == "does-not-end-with":
                    match_found = not user_value.endswith(policy_value)
                
                if match_found:
                    is_compliant = True
                    break # Exit the inner loop (options)
            
            if is_compliant:
                break # Exit outer loop

        # --- Step 4: Generate Final Reason ---
        if is_compliant:
            reason = f"Your value '{user_value_str}' for '{constraint_name}' is compliant as it matches an allowed option."
            return {"is_compliant": True, "reason": reason}
        else:
            # For the error message, we gather all possible options to be helpful
            all_possible_options = set()
            for rule in rules_to_check:
                for option in rule.get("RuleOptions", []):
                    if option.get("MatchValue"):
                        all_possible_options.add(f"'{option.get('MatchValue')}'")
            
            options_str = ", ".join(sorted(list(all_possible_options)))
            reason = f"Your value '{user_value_str}' for '{constraint_name}' is out-of-policy. Allowed options include: {options_str}."
            return {"is_compliant": False, "reason": reason}
      
    def _evaluate_time_range(self, policy_rules: List[Dict], user_value_str: str, constraint_name: str) -> Dict:
        """
        [COMPLETE VERSION] Universal handler for time-based constraints.
        - Handles all MatchType values: GREATER_THAN, LESS_THAN, EQUALS_TO, GREATER_THAN_OR_EQUALS_TO, LESS_THAN_OR_EQUALS_TO
        - Uses RuleDisplayOrder like date function for proper start/end identification
        - Supports full 24-hour format parsing (6:00, 18:00, etc.)
        """
        
        def parse_time(time_str):
            """Enhanced time parser supporting various 24-hour formats"""
            if not time_str:
                raise ValueError("Empty time string")
                
            # Clean the input
            time_str = str(time_str).strip()
            
            # Try different 24-hour formats
            formats_to_try = [
                '%H:%M',      # 18:00, 6:00
                '%H:%M:%S',   # 18:00:00, 6:00:00
                '%H.%M',      # 18.00 (alternative format)
                '%H%M',       # 1800, 0600 (compact format)
            ]
            
            for fmt in formats_to_try:
                try:
                    return datetime.strptime(time_str, fmt).time()
                except (ValueError, TypeError):
                    continue
                    
            # If compact format (like 600 for 6:00), try padding
            if time_str.isdigit() and len(time_str) <= 4:
                padded = time_str.zfill(4)  # 600 becomes 0600
                try:
                    return datetime.strptime(padded, '%H%M').time()
                except (ValueError, TypeError):
                    pass
                    
            raise ValueError(f"Time string '{time_str}' did not match any supported 24-hour format (HH:MM, HH:MM:SS, HHMM)")

        # --- Step 1: Handle Informational Queries ("unknown") ---
        if user_value_str is None or user_value_str == "unknown":
            
            if len(policy_rules) > 1:
                # Multi-rule time range - use RuleDisplayOrder like date function
                start_rule = next((r for r in policy_rules if r.get("RuleDisplayOrder") == 0), None)
                end_rule = next((r for r in policy_rules if r.get("RuleDisplayOrder") == 1), None)

                if not start_rule or not end_rule:
                    return {"is_compliant": True, "reason": f"Policy for '{constraint_name}' has multiple rules but is misconfigured."}

                start_match_type = start_rule["RuleOptions"][0].get("MatchType", "").upper()
                start_value = start_rule["RuleOptions"][0].get("MatchValue")
                
                end_match_type = end_rule["RuleOptions"][0].get("MatchType", "").upper()  
                end_value = end_rule["RuleOptions"][0].get("MatchValue")

                # Create descriptive reason based on match types
                start_desc = self._get_time_operator_description(start_match_type, start_value)
                end_desc = self._get_time_operator_description(end_match_type, end_value)
                
                reason = (f"For '{constraint_name}', the policy has two time conditions that must be met:\n"
                        f"• Start time rule: {start_desc}\n"
                        f"• End time rule: {end_desc}")
                return {"is_compliant": True, "reason": reason}
            
            elif policy_rules:
                # Single rule
                rule = policy_rules[0]
                match_type = rule["RuleOptions"][0].get("MatchType", "EQUALS_TO").upper()
                policy_value = rule["RuleOptions"][0].get("MatchValue")
                
                description = self._get_time_operator_description(match_type, policy_value)
                reason = f"For '{constraint_name}', the policy rule is: {description}."
                return {"is_compliant": True, "reason": reason}
            else:
                return {"is_compliant": True, "reason": f"No specific rules found for '{constraint_name}'."}

        # --- Step 2: Parse user time ---
        try:
            user_time = parse_time(user_value_str)
        except ValueError as e:
            return {"is_compliant": False, "reason": f"Invalid time format for '{constraint_name}'. {e}"}

        # --- Step 3: Handle multi-rule time ranges ---
        if len(policy_rules) > 1:
            # Use RuleDisplayOrder to identify start and end rules
            start_rule = next((r for r in policy_rules if r.get("RuleDisplayOrder") == 0), None)
            end_rule = next((r for r in policy_rules if r.get("RuleDisplayOrder") == 1), None)
            
            if not start_rule or not end_rule:
                return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' has multiple rules but is misconfigured."}
            
            try:
                start_time_policy = parse_time(start_rule["RuleOptions"][0].get("MatchValue"))
                end_time_policy = parse_time(end_rule["RuleOptions"][0].get("MatchValue"))
            except ValueError as e:
                return {"is_compliant": False, "reason": f"Policy time configuration is invalid. Error: {e}"}
            
            start_match_type = start_rule["RuleOptions"][0].get("MatchType", "").upper()
            end_match_type = end_rule["RuleOptions"][0].get("MatchType", "").upper()
            
            # Apply start time condition
            start_ok = self._evaluate_time_condition(user_time, start_time_policy, start_match_type)
            if start_ok is None:
                return {"is_compliant": False, "reason": f"Unknown start time operator: '{start_match_type}'"}
            
            # Apply end time condition  
            end_ok = self._evaluate_time_condition(user_time, end_time_policy, end_match_type)
            if end_ok is None:
                return {"is_compliant": False, "reason": f"Unknown end time operator: '{end_match_type}'"}
            
            is_compliant = start_ok and end_ok
            
            if is_compliant:
                reason = f"Your time '{user_value_str}' for '{constraint_name}' is compliant with the policy range."
                return {"is_compliant": True, "reason": reason}
            else:
                start_desc = self._get_time_operator_description(start_match_type, start_time_policy.strftime('%H:%M'))
                end_desc = self._get_time_operator_description(end_match_type, end_time_policy.strftime('%H:%M'))
                reason = f"Your time '{user_value_str}' for '{constraint_name}' is out-of-policy. Required conditions: {start_desc} AND {end_desc}."
                return {"is_compliant": False, "reason": reason}

        # --- Step 4: Handle single-rule time comparisons ---
        else:
            rule = policy_rules[0] if policy_rules else None
            if not rule or not rule.get("RuleOptions"):
                return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' is misconfigured."}

            match_type = rule["RuleOptions"][0].get("MatchType", "EQUALS_TO").upper()
            policy_value_str = rule["RuleOptions"][0].get("MatchValue")
            
            if policy_value_str is None:
                return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' is missing a MatchValue."}

            try:
                policy_time = parse_time(policy_value_str)
            except ValueError as e:
                return {"is_compliant": False, "reason": f"Policy time configuration is invalid. Error: {e}"}

            is_compliant = self._evaluate_time_condition(user_time, policy_time, match_type)
            
            if is_compliant is None:
                return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' has an unknown operator: '{match_type}'."}

            if is_compliant:
                description = self._get_time_operator_description(match_type, policy_time.strftime('%H:%M'))
                reason = f"Your time '{user_value_str}' for '{constraint_name}' is compliant with the policy rule ({description})."
                return {"is_compliant": True, "reason": reason}
            else:
                description = self._get_time_operator_description(match_type, policy_time.strftime('%H:%M'))
                reason = f"Your time '{user_value_str}' for '{constraint_name}' is out-of-policy. It violates the rule ({description})."
                return {"is_compliant": False, "reason": reason}

    def _evaluate_time_condition(self, user_time, policy_time, match_type: str) -> bool:
        """
        Helper method to evaluate a single time condition.
        Returns True/False for compliance, None for unknown operator.
        """
        match_type = match_type.upper()
        
        if match_type == "GREATER_THAN":
            return user_time > policy_time
        elif match_type == "LESS_THAN":
            return user_time < policy_time
        elif match_type in ["EQUALS_TO", "EXACTLY_MATCHES"]:
            return user_time == policy_time
        elif match_type in ["GREATER_THAN_OR_EQUALS_TO", "GREATER_THAN_OR_EQUAL_TO"]:
            return user_time >= policy_time
        elif match_type in ["LESS_THAN_OR_EQUALS_TO", "LESS_THAN_OR_EQUAL_TO"]:
            return user_time <= policy_time
        else:
            return None  # Unknown operator

    def _get_time_operator_description(self, match_type: str, time_value: str) -> str:
        """
        Helper method to generate human-readable descriptions of time operators.
        """
        match_type = match_type.upper()
        
        descriptions = {
            "GREATER_THAN": f"must be after {time_value}",
            "LESS_THAN": f"must be before {time_value}", 
            "EQUALS_TO": f"must be exactly {time_value}",
            "EXACTLY_MATCHES": f"must be exactly {time_value}",
            "GREATER_THAN_OR_EQUALS_TO": f"must be {time_value} or later",
            "GREATER_THAN_OR_EQUAL_TO": f"must be {time_value} or later",
            "LESS_THAN_OR_EQUALS_TO": f"must be {time_value} or earlier", 
            "LESS_THAN_OR_EQUAL_TO": f"must be {time_value} or earlier"
        }
        
        return descriptions.get(match_type, f"follows rule '{match_type} {time_value}'")
    
    
    def _evaluate_regex_match(self, policy_rules: List[Dict], user_value_str: str, constraint_name: str) -> Dict:
        """
        Generic handler for constraints that use a 'matches_regex' MatchType.
        """
        rule = policy_rules[0] if policy_rules else None
        if not rule or "RuleOptions" not in rule or not rule["RuleOptions"]:
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' is misconfigured."}

        policy_regex_pattern = rule["RuleOptions"][0].get("MatchValue")
        if not policy_regex_pattern:
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' is missing a regex pattern to compare against."}

        # Handle informational queries
        if user_value_str is None or user_value_str == "unknown":
            # Extract options from regex for a friendlier message
            options = policy_regex_pattern.replace("(", "").replace(")", "").replace("|", ", ")
            return {"is_compliant": True, "reason": f"For '{constraint_name}', the value must be one of the following: {options}."}

        # Perform the regex search, case-insensitive
        is_compliant = bool(re.search(policy_regex_pattern, user_value_str, re.IGNORECASE))
        
        if is_compliant:
            return {"is_compliant": True, "reason": f"Your value '{user_value_str}' for '{constraint_name}' is compliant with the policy."}
        else:
            options = policy_regex_pattern.replace("(", "").replace(")", "").replace("|", ", ")
            return {"is_compliant": False, "reason": f"Your value '{user_value_str}' for '{constraint_name}' is out-of-policy. It must match one of the allowed options (e.g., {options})."}
    
    def debug_constraints_schema(self):
        """Debug method to understand the constraint collection schema"""
        print("=== DEBUGGING CONSTRAINT SCHEMA ===")
        sample_constraints = list(tp_policyconstraints.find().limit(3))
        for i, constraint in enumerate(sample_constraints):
            print(f"Constraint {i+1}: {constraint}")
        print("=== END DEBUG ===")

# Initialize policy engine
policy_engine = PolicyEngine()

# 2. CREATE a separate CacheManager class for infrastructure concerns
class CacheManager:
    """
    Dedicated class for managing cache infrastructure.
    Separates cache concerns from business logic.
    """
    
    def __init__(self, cache_instance: EnhancedInMemoryCache, db_client):
        self.cache = cache_instance
        self.db_client = db_client
        self.db_monitor = None
        self.maintenance_thread = None
        self.stop_maintenance = threading.Event()
    
    def initialize(self):
        """Initialize complete cache infrastructure"""
        self.setup_monitoring()
        self.start_change_monitoring()
        self.start_maintenance()
        print("Cache management system initialized")
    
    def setup_monitoring(self):
        """Setup cache event monitoring and statistics"""
        def log_cache_events(event_type, key, value, **kwargs):
            if event_type == CacheEventType.GET:
                hit_status = "HIT" if kwargs.get('hit') else "MISS"
                print(f"[CACHE {hit_status}] {key}")
            elif event_type == CacheEventType.INVALIDATE:
                tag = kwargs.get('tag')
                pattern = kwargs.get('pattern')
                if tag:
                    print(f"[CACHE INVALIDATE] Tag '{tag}' - Key: {key}")
                elif pattern:
                    print(f"[CACHE INVALIDATE] Pattern '{pattern}' - Key: {key}")
        
        # Register event callbacks
        self.cache.on_event(CacheEventType.GET, log_cache_events)
        self.cache.on_event(CacheEventType.INVALIDATE, log_cache_events)
    
    def start_change_monitoring(self):
        """Start database change stream monitoring"""
        self.db_monitor = DatabaseChangeMonitor(self.cache, self.db_client)
        
        collections_to_monitor = [
            'tp_profile',
            'tp_usersegment',
            'tp_travelpolicy', 
            'tp_policyconstraints'
        ]
        
        self.db_monitor.start_monitoring(collections_to_monitor)
        print(f"Started monitoring {len(collections_to_monitor)} collections")
    
    def start_maintenance(self):
        """Start periodic cache maintenance"""
        def maintenance_worker():
            while not self.stop_maintenance.is_set():
                try:
                    # Adaptive TTL adjustment
                    adjustment_msg = CacheInvalidationStrategy.adaptive_ttl_adjustment(self.cache)
                    if "changed" in adjustment_msg.lower():
                        print(f"[MAINTENANCE] {adjustment_msg}")
                    
                    # Memory pressure management
                    target_size = int(self.cache.max_size * 0.8)
                    removed_count = CacheInvalidationStrategy.memory_pressure_invalidation(
                        self.cache, target_size
                    )
                    if removed_count > 0:
                        print(f"[MAINTENANCE] Removed {removed_count} entries due to memory pressure")
                    
                except Exception as e:
                    print(f"[MAINTENANCE ERROR] {e}")
                
                # Wait 10 minutes between maintenance cycles
                self.stop_maintenance.wait(600)
        
        self.maintenance_thread = threading.Thread(target=maintenance_worker, daemon=True)
        self.maintenance_thread.start()
    
    def get_statistics(self):
        """Get comprehensive cache statistics"""
        stats = self.cache.get_info()
        monitor_status = self.db_monitor.get_monitoring_status() if self.db_monitor else {}
        
        print("\n" + "="*50)
        print("CACHE STATISTICS")
        print("="*50)
        print(f"Cache Size: {stats['size']}/{stats['max_size']}")
        print(f"Hit Rate: {stats['stats']['hit_rate']:.2%}")
        print(f"Total Operations: {stats['stats']['total_operations']}")
        print(f"Cache Hits: {stats['stats']['hits']}")
        print(f"Cache Misses: {stats['stats']['misses']}")
        print(f"Invalidations: {stats['stats']['invalidations']}")
        print(f"Tag Groups: {stats['tag_count']}")
        print(f"Default TTL: {stats['default_ttl']}s")
        
        if monitor_status:
            print("\nChange Monitor Status:")
            print(f"Monitoring Active: {monitor_status['is_monitoring']}")
            print(f"Monitored Collections: {len(monitor_status['monitored_collections'])}")
            print(f"Active Threads: {monitor_status['active_threads']}")
        
        print("="*50)
        return stats
    
    def invalidate_user_cache(self, profile_id: str):
        """Invalidate all cache entries for a specific user"""
        patterns = [
            f"profile_{profile_id}",
            f"segments_.*{profile_id}.*",
            f"policies_.*{profile_id}.*"
        ]
        
        for pattern in patterns:
            self.cache.invalidate_by_pattern(pattern)
        
        print(f"Invalidated cache entries for user {profile_id}")
    
    def invalidate_policy_cache(self):
        """Invalidate all policy-related cache entries"""
        self.cache.invalidate_by_tag('policy')
        self.cache.invalidate_by_tag('constraint')
        print("Invalidated all policy and constraint cache entries")
    
    def warm_up_cache(self, profile_ids: list):
        """Pre-populate cache with frequently accessed data"""
        print(f"Warming up cache for {len(profile_ids)} profiles...")
        
        for profile_id in profile_ids:
            try:
                # This will trigger the cached methods and populate the cache
                execute_policy_check(profile_id, "ALL_CONSTRAINTS")
            except Exception as e:
                print(f"Error warming up cache for profile {profile_id}: {e}")
        
        print("Cache warm-up complete")
    
    def clear_all_cache(self):
        """Clear entire cache"""
        count = len(self.cache._cache)
        self.cache.clear()
        print(f"Cleared {count} cache entries")
    
    def shutdown(self):
        """Clean shutdown of cache management"""
        print("Shutting down cache management...")
        
        # Stop maintenance
        self.stop_maintenance.set()
        if self.maintenance_thread:
            self.maintenance_thread.join(timeout=2)
        
        # Stop change monitoring
        if self.db_monitor:
            self.db_monitor.stop_monitoring()
        
        print("Cache management shutdown complete")

# Initialize cache and cache manager at module level
enhanced_cache = EnhancedInMemoryCache(
    max_size=10000,
    default_ttl=3600,
    cleanup_interval=300,
    max_memory_mb=256
)

# Initialize cache manager
cache_manager = CacheManager(enhanced_cache, client)

# Initialize policy engine (business logic only)
policy_engine = PolicyEngine()

# 4. UPDATE your initialization section in main
def initialize_application():
    """Initialize the complete application"""
    # Database indexes
    create_application_indexes()
    
    # Cache management infrastructure
    cache_manager.initialize()
    
    print("Application initialization complete")

CONSTRAINT_LOGIC_MAP = {
    # Date Range Handlers
    "Booking Date (DDMMYY)": lambda rules, value: policy_engine._evaluate_date_range(rules, value, "Booking Date (DDMMYY)"),
    "Departure Date (DDMMYY)": lambda rules, value: policy_engine._evaluate_date_range(rules, value, "Departure Date (DDMMYY)"),
    
    # NEW Time Range Handler
    "Departure Time (HH:MM)": lambda rules, value: policy_engine._evaluate_time_range(rules, value, "Departure Time (HH:MM)"),
    
    # Integer-based Handlers (using the existing generic function)
    "Number of Travellers in a booking": lambda rules, value: policy_engine._evaluate_integer_regex(rules, value, "Number of Travellers in a booking"),
    "Trip Cost Range": lambda rules, value: policy_engine._evaluate_integer_regex(rules, value, "Trip Cost Range"),
    "Flight Fare": lambda rules, value: policy_engine._evaluate_integer_regex(rules, value, "Flight Fare"),
    "Number of Layover Stops": lambda rules, value: policy_engine._evaluate_integer_regex(rules, value, "Number of Layover Stops"),

    # String-based Handlers (using the existing generic function)
    "Allowed Airlines": lambda rules, value: policy_engine._evaluate_string_contains_regex(rules, value, "Allowed Airlines"),
    "Trip Booking Method": lambda rules, value: policy_engine._evaluate_string_contains_regex(rules, value, "Trip Booking Method"),
    "Airline Type": lambda rules, value: policy_engine._evaluate_string_contains_regex(rules, value, "Airline Type"),
    "Flight Trip Type": lambda rules, value: policy_engine._evaluate_string_contains_regex(rules, value, "Flight Trip Type"),
    "Cabin class": lambda rules, value: policy_engine._evaluate_string_contains_regex(rules, value, "Cabin class"),

    # NEW Regex Match Handlers
    "Departure Days (List of days of the week)": lambda rules, value: policy_engine._evaluate_regex_match(rules, value, "Departure Days (List of days of the week)"),
    "Departure Airport": lambda rules, value: policy_engine._evaluate_regex_match(rules, value, "Departure Airport")
}

# ----------------------------------------------------------------------
# 4. THE DETERMINISTIC LOGIC FUNCTION
# ----------------------------------------------------------------------

def execute_policy_check(profile_id: str, constraints_to_check) -> Dict:
    """
    [DEFINITIVE VERSION] Core deterministic logic function that implements:
    1. Strict "Custom overrides Default" precedence for all constraints.
    2. A comprehensive 3-state compliance check (in-policy, out-of-policy, partial-policy)
       for every constraint based on a full evaluation of all applicable rules.
    3. A final 3-state overall_status for the entire request.
    """
    was_guest_policy_used = False
    # --- Step 1 & 2: Find Profile, Segments, and All Policies ---
    profile = policy_engine._find_profile_by_id(profile_id)
    if not profile:
        # This now handles both "not found" and "IsActive: false" profiles.
        return {
            "overall_status": "error",
            "results": [{
                "reason": "I'm sorry, but I am unable to retrieve policy information. The specified profile is either not found or is currently inactive."
            }]
        }
    
    segment_ids = policy_engine._find_applicable_segments(profile)
    all_applicable_policies = policy_engine._resolve_policies(profile, segment_ids)
    
    if not all_applicable_policies:
         # This triggers if all matching segments or policies were marked "IsActive: false".
         return {
            "overall_status": "error",
            "results": [{
                "reason": "I am unable to fetch the travel policy at this time. This may be because there are no active policies assigned to your user segment or organization."
            }]
         }
     
    # --- [NEW LOGIC BLOCK #1] Determine the master HideOutOfPolicyOption flag ---
    # If ANY applicable policy has this flag set to true, we enforce it for the entire response.
    # We check custom policies first, as they have higher precedence.
    custom_policies = [p for p in all_applicable_policies if not p.get("IsDefault", False)]
    default_policies = [p for p in all_applicable_policies if p.get("IsDefault", False)]

    hide_out_of_policy = False
    if any(p.get("HideOutOfPolicyOption") for p in custom_policies):
        hide_out_of_policy = True
    elif any(p.get("HideOutOfPolicyOption") for p in default_policies):
        hide_out_of_policy = True
    
    print(f"  [Logic] HideOutOfPolicyOption is set to: {hide_out_of_policy}")

    # --- Step 3: Handle "ALL_CONSTRAINTS" Informational Query ---
    # This logic remains correct. It gathers all possible rules before the main loop applies precedence.
    if constraints_to_check == "ALL_CONSTRAINTS":
        constraint_groups = {}
        for policy in all_applicable_policies:
            for constraint_rule in policy.get("Constraints", []):
                pc_id_str = constraint_rule.get("PolicyConstraintId")
                if pc_id_str not in constraint_groups:
                    constraint_groups[pc_id_str] = []
                constraint_groups[pc_id_str].append((policy, constraint_rule))
        
        if not constraint_groups:
            return {"overall_status": "in-policy", "results": [{"is_compliant": True, "reason": "No specific policy constraints are defined for your profile."}]}

        constraints_to_check = []
        for pc_id, policy_rule_pairs in constraint_groups.items():
            constraint_doc = policy_engine._get_constraint_doc_by_any_id(pc_id)
            if constraint_doc and constraint_doc.get("Name") in CONSTRAINT_LOGIC_MAP:
                constraints_to_check.append({
                    "constraint_name": constraint_doc.get("Name"),
                    "user_value": "unknown",
                })
        constraints_to_check = sorted(constraints_to_check, key=lambda x: x['constraint_name'])

    # --- Step 4: The Main Evaluation Loop with Precedence and 3-State Logic ---
    final_results = []


    for item_to_check in constraints_to_check:
        constraint_name = item_to_check["constraint_name"]
        user_value = item_to_check["user_value"]

        handler = CONSTRAINT_LOGIC_MAP.get(constraint_name)
        if not handler:
            final_results.append({"constraint": constraint_name, "is_compliant": False, "status": "error", "reason": f"Logic for '{constraint_name}' not implemented."})
            continue

        constraint_doc = policy_engine._get_constraint_info(constraint_name)
        if not constraint_doc: continue
        pc_id_str_real = str(constraint_doc["_id"])
        
        # Step 4a: Gather and separate all rules for this constraint.
        custom_rules_found = []
        default_rules_found = []
        for policy in all_applicable_policies:
            for constraint in policy.get("Constraints", []):
                if constraint.get("PolicyConstraintId") == pc_id_str_real:
                    if policy.get("IsDefault", False):
                        default_rules_found.append((policy, constraint))
                    else:
                        custom_rules_found.append((policy, constraint))

        # Step 4b: Apply the "Custom overrides Default" precedence rule.
        rules_to_process = []
        if custom_rules_found:
            rules_to_process = custom_rules_found
        else:
            rules_to_process = default_rules_found
            
        if any(policy.get("ApplicableForGuests") for policy, constraint_rule in rules_to_process):
            was_guest_policy_used = True

        if not rules_to_process:
            final_results.append({"constraint": constraint_name, "is_compliant": True, "status": "in-policy", "reason": f"No specific rules found, so it's considered In-Policy."})
            continue

        # Step 4c: Evaluate the final list of rules.
        if user_value == "unknown":
            grouped_reasons = {} # {constraint_name: [reason1, reason2]}
            for policy, constraint_rule in rules_to_process:
                guest_tag = " (Guests)" if policy.get("ApplicableForGuests") else ""
                policy_name_with_tag = f"From '{policy.get('Name')}{guest_tag}'"
                
                evaluation_result = handler(constraint_rule["Rules"], user_value)
                
                # Extract the core reason, removing the generic prefix
                core_reason = evaluation_result['reason'].split("For '" + constraint_name + "', ")[-1]
                
                if constraint_name not in grouped_reasons:
                    grouped_reasons[constraint_name] = []
                
                grouped_reasons[constraint_name].append(f"• {policy_name_with_tag}: {core_reason}")

            for name, reasons in grouped_reasons.items():
                final_reason = f"For '{name}', the following rule(s) apply:\n" + "\n".join(reasons)
                final_results.append({ "constraint": name, "is_compliant": True, "status": "in-policy", "reason": final_reason })
        else:
            compliant_results = []
            non_compliant_results = []

            for policy, constraint_rule in rules_to_process:
                # Add the guest tag directly to the policy name being processed
                guest_tag = " (Applicable to Guests)" if policy.get("ApplicableForGuests") else ""
                policy_name_with_tag = f"'{policy.get('Name')}{guest_tag}'"

                evaluation_result = handler(constraint_rule["Rules"], user_value)
                if evaluation_result["is_compliant"]:
                    compliant_results.append(policy_name_with_tag)
                else:
                    raw_reason = evaluation_result.get("reason", "unknown violation").split("out-of-policy. ")[-1]
                    non_compliant_results.append(f"{policy_name_with_tag} ({raw_reason})")
            
            final_status, final_reason = "", ""
            is_compliant_for_this_constraint = False

            if compliant_results and not non_compliant_results:
                final_status = "in-policy"
                is_compliant_for_this_constraint = True
                final_reason = f"Fully in-policy. It is allowed by all applicable policies: {', '.join(compliant_results)}."
            elif non_compliant_results and not compliant_results:
                final_status = "out-of-policy"
                final_reason = f"Fully out-of-policy. It violates all applicable policies, including: {non_compliant_results[0]}."
            elif compliant_results and non_compliant_results:
                final_status = "partial-policy"
                compliant_str = f"✅ Allowed by: {', '.join(compliant_results)}"
                non_compliant_str = f"❌ But violates: {', '.join(non_compliant_results)}"
                final_reason = f"Partially in-policy.\n  {compliant_str}\n  {non_compliant_str}"
            
            final_results.append({
                "constraint": constraint_name,
                "is_compliant": is_compliant_for_this_constraint,
                "reason": final_reason,
                "status": final_status
            })
            
    # --- [NEW LOGIC BLOCK #2] Filter the results based on the master flag ---
    if hide_out_of_policy:
        print("  [Logic] Filtering results because HideOutOfPolicyOption is True.")
        filtered_results = []
        for result in final_results:
            status = result.get("status")
            if status == "in-policy":
                filtered_results.append(result)
            elif status == "partial-policy":
                # For partial policies, we need to rebuild the reason string to only show the compliant part.
                compliant_part = ""
                for line in result.get("reason", "").split('\n'):
                    if "✅" in line:
                        compliant_part = line.strip()
                        break
                
                # We create a new result object with the modified reason.
                new_result = result.copy()
                new_result["reason"] = f"Partially in-policy. {compliant_part}"
                filtered_results.append(new_result)
        
        # Replace the original results with the filtered list.
        final_results = filtered_results

    # --- Step 5: The New Overall Status Logic ---
    found_fully_compliant = False
    found_partial_compliant = False
    found_non_compliant = False

    for result in final_results:
        status = result.get("status")
        if status == "in-policy":
            found_fully_compliant = True
        elif status == "partial-policy":
            found_partial_compliant = True
        elif status == "out-of-policy":
            found_non_compliant = True

    # CORRECTED logic for overall status determination
    overall_status = ""
    if found_fully_compliant and not found_partial_compliant and not found_non_compliant:
        overall_status = "in-policy"
    elif found_partial_compliant and not found_non_compliant:
        overall_status = "partial-policy"  
    elif found_partial_compliant and found_non_compliant:
        overall_status = "partial-policy"  
    elif found_fully_compliant and found_partial_compliant:
        overall_status = "partial-policy"  
    elif found_non_compliant and not found_fully_compliant and not found_partial_compliant:
        overall_status = "out-of-policy"
    else:
        overall_status = "in-policy"
            
    return {
        "overall_status": overall_status,
        "results": final_results,
        "hide_out_of_policy": hide_out_of_policy,
        "is_applicable_for_guests": was_guest_policy_used
    }
# ----------------------------------------------------------------------
# 5. AGENT AND TOOL DEFINITION
# ----------------------------------------------------------------------

class TravelPolicyToolInput(BaseModel):
    user_query: str = Field(description="The user's full, original question about a travel policy.")
    profile_id: str = Field(description="The unique string ID of the employee's profile, e.g., '678f8dade615c41c8efda809'.")

@tool(args_schema=TravelPolicyToolInput)
def check_travel_policy(user_query: str, profile_id: str) -> str:
    """
    Use this tool to answer any questions about corporate travel policy compliance,
    rules, dates, costs, or restrictions. This is your primary tool for all policy-related inquiries.
    """
    print(f"\n--- 🕵️ TOOL CALLED: check_travel_policy ---")
    print(f"  - Profile ID: {profile_id}")
    print(f"  - User Query: {user_query}")

    # Step 1: LLM Call #1: Interpret User Intent (NLU)
    print("  >>> Step 1.1: Interpreting user request...")

    # First attempt with the original prompt
    try:
        nlu_response = model.invoke([
            SystemMessage(content=PROMPT_NLU_INTERPRETER),
            HumanMessage(content=user_query)
        ])
        raw_content = nlu_response.content
        print(f"  [DEBUG] Raw NLU response: {raw_content}")
        
        # Try to extract JSON from the response
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw_content)
        if match:
            json_string = match.group(1).strip()
        else:
            json_match = re.search(r'\{[\s\S]*\}', raw_content)
            if json_match:
                json_string = json_match.group(0)
            else:
                raise json.JSONDecodeError("No JSON found", raw_content, 0)
        
        print(f"  [DEBUG] Extracted JSON string: {json_string}")
        structured_query = json.loads(json_string)
        print(f"  <<< Step 1.1: Understood request: {structured_query}")
        
    except (json.JSONDecodeError, AttributeError) as e:
        print(f"  [Error] First NLU attempt failed: {e}")
        
        # Enhanced fallback with better prompt
        enhanced_prompt = f"""
        The user asked: "{user_query}"
        
        You are an expert at understanding travel policy questions. Analyze this query and determine which of these policy areas the user is asking about:
        
        1. "Booking Date (DDMMYY)" - questions about when they can book/make reservations
        2. "Departure Date (DDMMYY)" - questions about when they can travel/depart/leave
        3. "Number of Travellers in a booking" - questions about group size, team size, how many people, passengers, travelers, etc.
        4. "Trip Cost Range" - questions about budget, expenses, cost limits, price limits, spending limits
        5. "Allowed Airlines" - questions about which airlines, carriers, or flight companies they can use
        6. "Flight Duration" - questions about how long flights can be, travel time limits
        7. "Flight Fare" - questions about ticket prices, airfare costs, flight costs
        
        If the user is asking for information about limits/rules (like "what's the limit" or "what are the rules"), use "unknown" as the user_value.
        If they mention specific values, extract those values.
        
        Respond with ONLY valid JSON in this format:
        {{"constraints_to_check": [{{"constraint_name": "exact_constraint_name_from_list", "user_value": "extracted_value_or_unknown"}}]}}
        """
        
        try:
            fallback_response = model.invoke([
                SystemMessage(content=enhanced_prompt)
            ])
            fallback_content = fallback_response.content
            print(f"  [DEBUG] Fallback NLU response: {fallback_content}")
            
            # Extract JSON more aggressively
            json_match = re.search(r'\{[\s\S]*\}', fallback_content)
            if json_match:
                json_string = json_match.group(0)
                structured_query = json.loads(json_string)
                print(f"  [Fallback Success] Understood request: {structured_query}")
            else:
                raise Exception("No JSON found in fallback response")
                
        except Exception as fallback_error:
            print(f"  [Error] Fallback NLU also failed: {fallback_error}")
            return f"I'm having trouble understanding your question: '{user_query}'. Could you please rephrase it more specifically? For example, ask about booking dates, group size limits, cost limits, or airline restrictions."

    # Step 2: Execute Deterministic Policy Check
    print("  >>> Step 1.2: Checking policy database...")
    constraints_to_check = structured_query.get("constraints_to_check")
    if not constraints_to_check:
        return "I'm sorry, I didn't understand which policy you're asking about. Could you please rephrase?"

    # Handle both string and list cases
    if isinstance(constraints_to_check, str) and constraints_to_check == "ALL_CONSTRAINTS":
        policy_results = execute_policy_check(profile_id, "ALL_CONSTRAINTS")
    else:
        policy_results = execute_policy_check(profile_id, constraints_to_check)

    print(f"  <<< Step 1.2: Policy check complete: {policy_results}")
    
    # Handle forbidden queries
    hide_flag = policy_results.get("hide_out_of_policy", False)
    if hide_flag:
        intent_check_prompt = f"""
        Analyze the user's query. Does the user want to see information about things that are NOT allowed, forbidden, violations, or otherwise out-of-policy?
        Answer with only "Yes" or "No".

        User Query: "{user_query}"
        Answer:
        """
        intent_response = model.invoke(intent_check_prompt).content.strip().lower()
        
        if "yes" in intent_response:
            print("  [Logic] User is asking for forbidden information. Returning canned response.")
            return "As per company guidelines, information about out-of-policy options and specific rule violations cannot be displayed."

    # Step 3: Generate Final Response - PRESERVE ALL DETAILS
    print("  >>> Step 1.3: Generating final response...")

    overall_status = policy_results.get("overall_status", "unknown")
    results = policy_results.get("results", [])

    if overall_status == "error":
        error_reasons = [r.get("reason", "Unknown error") for r in results]
        return f"❌ Error: {'; '.join(error_reasons)}"

    # Build comprehensive response showing ALL constraints with FULL details
    response_parts = []

    # Add overall summary
    if overall_status == "in-policy":
        response_parts.append("✅ Your request is fully in-policy.")
    elif overall_status == "partial-policy":
        response_parts.append("⚠️ Your request is partially in-policy.")
    elif overall_status == "out-of-policy":
        response_parts.append("❌ Your request is fully out-of-policy.")

    response_parts.append("")  # Add blank line

    # Show each constraint's DETAILED status - PRESERVE THE ORIGINAL DETAILED REASONS
    for result in results:
        constraint = result.get("constraint", "Unknown constraint")
        is_compliant = result.get("is_compliant", False)
        detailed_reason = result.get("reason", "No reason provided")
        
        # Add the constraint header with compliance status
        if is_compliant:
            response_parts.append(f"✅ **{constraint}:**")
        else:
            response_parts.append(f"❌ **{constraint}:**")
        
        # Parse and format the detailed reason to preserve ALL policy information
        if "the following rule(s) apply:" in detailed_reason:
            # Split the reason into intro and policy details
            parts = detailed_reason.split("the following rule(s) apply:\n")
            if len(parts) > 1:
                policy_lines = parts[1].strip().split('\n')
                
                for line in policy_lines:
                    if line.startswith('•'):
                        # Clean up and format each policy rule
                        clean_line = line[1:].strip()  # Remove bullet point
                        
                        # Format the policy line for better readability
                        if ':' in clean_line:
                            policy_part, rule_part = clean_line.split(':', 1)
                            policy_name = policy_part.strip()
                            rule_detail = rule_part.strip()
                            
                            # Present the rule exactly as it appears in the detailed reason
                            response_parts.append(f"  • {policy_name}: {rule_detail}")
        else:
            # For simple reasons, just display them as-is
            response_parts.append(f"  {detailed_reason}")
        
        response_parts.append("")  # Add spacing between constraints

    return "\n".join(response_parts)

AGENT_SYSTEM_PROMPT = """
You are a specialized assistant for checking corporate travel policies. Your primary function is to use the available tools to answer user questions.

- **Your Goal:** Answer the user's policy question accurately using the detailed information from the tool.
- **Your Method:** You MUST use the `check_travel_policy` tool for ANY question that appears to be about travel policy (e.g., dates, costs, number of travelers, airlines, etc.).
- **Strict Rule:** Do NOT ask the user for clarifying information. Pass their query directly to the `check_travel_policy` tool. The tool is designed to handle ambiguity.
- **Critical Response Rule:** Once the tool returns a result, you MUST present the EXACT detailed information returned by the tool. DO NOT summarize, simplify, or rewrite the tool's response. The tool already provides properly formatted, comprehensive policy details that should be shown to the user as-is.
- **Formatting:** Present the tool's response in a clear, readable format, but preserve ALL the detailed policy information, including specific rules from different policies (e.g., "must be greater than 1", "must be less than 6", etc.).
- **Important:** Always provide the profile_id parameter when calling the tool. Use the current session's profile_id.
"""

# Method 1: Use state modifier to add system prompt
def add_system_message(state):
    """Add system message to the conversation state"""
    messages = state.get("messages", [])
    if not messages or messages[0].type != "system":
        return {"messages": [SystemMessage(content=AGENT_SYSTEM_PROMPT)] + messages}
    return state

# Create the agent with state modifier
# Define the list of tools for the agent
tools = [check_travel_policy]

# Create simple agent without custom prompt
memory = MemorySaver()
agent_executor = create_react_agent(
    model,
    tools,
    checkpointer=memory
)
print("✅ Agent successfully created with system prompt via state modifier.")

# ----------------------------------------------------------------------
# 6. RUN THE AGENT-BASED CHATBOT
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("\nTravel Policy Agent is ready!")
    print("=" * 60)
    
    # Initialize everything
    initialize_application()
    
    current_profile_id = "678f8dade615c41c8efda809"
    print(f"Session is running for Profile ID: {current_profile_id}")
    
    print("=" * 60)
    
    session_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": session_id}}
    
    try:
        while True:
            try:
                user_input = input("\n>>> You: ").strip()
                
                # --- [NEW DEBUG COMMAND ADDED HERE] ---
                if user_input.lower() == 'cache_contents':
                    print("\n--- CACHE CONTENTS ---")
                    # We need to acquire the lock to safely read the cache
                    with enhanced_cache._lock:
                        if not enhanced_cache._cache:
                            print("Cache is currently empty.")
                        else:
                            for key, entry in enhanced_cache._cache.items():
                                # entry is a CacheEntry object
                                value_preview = str(entry.value)[:100] # Show a preview of the value
                                expiry_time = entry.created_at + timedelta(seconds=entry.ttl)
                                print(f"  - Key: {key}")
                                print(f"    - Expires: {expiry_time.strftime('%Y-%m-%d %H:%M:%S')}")
                                print(f"    - Tags: {entry.tags}")
                                print(f"    - Value Preview: {value_preview}...")
                    print("----------------------\n")
                    continue
                
                # Cache management commands (separated from business logic)
                if user_input.lower() == 'cache_stats':
                    cache_manager.get_statistics()
                    continue
                elif user_input.lower() == 'clear_cache':
                    cache_manager.clear_all_cache()
                    continue
                elif user_input.lower() == 'invalidate_policies':
                    cache_manager.invalidate_policy_cache()
                    continue
                elif user_input.lower().startswith('invalidate_user:'):
                    user_id = user_input.split(':', 1)[1].strip()
                    cache_manager.invalidate_user_cache(user_id)
                    continue
                elif user_input.lower() in ['exit', 'quit', 'bye', '']:
                    break

                system_enhanced_input = f"""SYSTEM INSTRUCTIONS: You are a specialized assistant for checking corporate travel policies. 
Your primary function is to use the available tools to answer user questions. You MUST use the `check_travel_policy` tool 
for ANY question that appears to be about travel policy. The current user's profile_id is '{current_profile_id}'. 
When calling the tool, always pass both the user_query and profile_id parameters.

CRITICAL: When the tool returns detailed policy information, you must present ALL the specific details to the user. 
Do NOT create summaries like "Between 1 and 5" when the tool provides specific rules like "must be greater than 1" 
and "must be less than 6". Show the user the complete, detailed policy information as returned by the tool.

USER QUERY: {user_input}"""
                
                result = agent_executor.invoke(
                    {"messages": [("user", system_enhanced_input)]},
                    config=config
                )

                final_answer = result['messages'][-1].content
                print(f"\nBot: {final_answer}\n")

            except KeyboardInterrupt:
                print("\n\nConversation interrupted.")
                break
            except Exception as e:
                print(f"\nAn unexpected error occurred: {e}\n")
    
    finally:
        # Clean shutdown
        cache_manager.shutdown()
        print("Goodbye!")