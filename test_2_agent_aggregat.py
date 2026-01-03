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

# LangGraph for agent creation
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from functools import lru_cache
import threading

# Thread-safe cache for constraint lookups
_constraint_cache = {}
_cache_lock = threading.Lock()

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
    
    # Compound index for common query patterns
    tp_usersegment.create_index([("Profiles", 1), ("Tags.TagId", 1)])
    print("  - Compound index for 'tp_usersegment' on 'Profiles' and 'Tags.TagId' is present.")
    
    # Index for policy resolution optimization
    tp_travelpolicy.create_index([
        ("UserSegmentId", 1), ("IsDefault", 1), ("TaasId", 1), ("TmcId", 1)
    ])
    print("  - Optimized index for policy resolution is present.")
    
    print("✅ All database indexes are ready.")

# For Production: In a large-scale production environment, creating indexes on millions of records can be 
# a resource-intensive operation. It is often a task performed manually by a database administrator (DBA) 
# or via a separate deployment script during a planned maintenance window, rather than automatically 
# on application startup.- create_application_indexes

# The rest of your script (model initialization, prompts, etc.) follows...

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

PROMPT_RESPONSE_GENERATOR = """
You are a helpful and friendly corporate travel assistant.
Your task is to clearly explain the policy check results to the user by breaking down each component of their request.

### Instructions:
1.  Start with a brief, one-sentence overall summary (e.g., "Your request is partially out-of-policy.").
2.  Then, go through the list of results provided.
3.  For each item that **IS compliant**, state it positively. Start the line with a checkmark emoji (✅).
4.  For each item that **IS NOT compliant**, state it clearly as "out-of-policy". Start the line with a cross emoji (❌) and then explain the reason provided.
5.  Structure your response for maximum clarity.

### Policy Check Results:
{results_json_str}
"""

# ----------------------------------------------------------------------
# 3. THE RULE ENGINE (This section is unchanged)
# ----------------------------------------------------------------------
class PolicyEngine:
    def _find_profile_by_id(self, profile_id_str: str) -> Dict[str, Any]:
        """Looks up a profile document by its STRING _id."""
        print(f"    [PolicyEngine] Searching for profile with STRING _id: {profile_id_str}")
        return tp_profile.find_one({"_id": profile_id_str})


    def _find_applicable_segments(self, profile_doc: Dict) -> List[str]:
        """
        [OPTIMIZED VERSION] Determines which user segments a profile belongs to
        with minimal memory usage by fetching only _id fields.
        """
        if not profile_doc:
            return []

        profile_id_str = profile_doc.get("_id")
                
        # Get all TagIds from the "Tags" array and "Gender" object
        user_tag_ids_from_array = {
            tag.get("TagId") 
            for tag in profile_doc.get("Tags", []) 
            if tag.get("TagId")
        }
        
        gender_tag = profile_doc.get("Gender")
        if isinstance(gender_tag, dict) and gender_tag.get("TagId"):
            user_tag_ids_from_array.add(gender_tag.get("TagId"))

        user_tag_ids = list(user_tag_ids_from_array)
        
        print(f"    [PolicyEngine] Finding segments for profile: {profile_id_str} with COMBINED tags: {user_tag_ids}")

        profile_match_condition = {"Profiles": profile_id_str}
        
        if user_tag_ids:
            tag_match_condition = {"Tags.TagId": {"$in": user_tag_ids}}
            query = {"$or": [profile_match_condition, tag_match_condition]}
        else:
            query = profile_match_condition

        print(f"    [PolicyEngine] Executing segment query: {query}")
        
        # OPTIMIZATION: Only fetch _id field to minimize memory usage
        applicable_segments_cursor = tp_usersegment.find(query, {"_id": 1})
        
        # Convert cursor to list of IDs efficiently
        applicable_segment_ids = [segment["_id"] for segment in applicable_segments_cursor]
        
        print(f"    [PolicyEngine] Found {len(applicable_segment_ids)} applicable segments based on optimized logic.")
        return applicable_segment_ids

    # This function filters the entire tp_travelpolicy collection based on the user's org prams and segments, with full support for wildcards (*)
    def _resolve_policies(self, profile_doc: Dict, segment_ids: List[str]) -> List[Dict]:
        """
        [HIGHLY OPTIMIZED VERSION] Finds applicable travel policies using optimized
        MongoDB aggregation with early filtering and result limiting.
        """
        if not profile_doc:
            print("    [PolicyEngine] Cannot resolve policies without a profile document.")
            return []

        # Build the organization query (unchanged)
        org_query = {}
        org_fields = ["TaasId", "TmcId", "TmcEntityId", "OrgId", "OrgEntityId"]
        for field in org_fields:
            user_value = profile_doc.get(field)
            if user_value == "*":
                pass
            elif user_value is not None:
                org_query[field] = {"$in": [user_value, "*"]}
        
        # OPTIMIZED AGGREGATION PIPELINE
        pipeline = [
            # Stage 1: EARLY FILTERING - Only match relevant policies first
            {
                "$match": {
                    **org_query,
                    "$or": [
                        {"UserSegmentId": {"$in": segment_ids}},
                        {"UserSegmentId": "*"},
                        {"IsDefault": True}
                    ]
                }
            },
            # Stage 2: Add priority field only for relevant documents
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
            # Stage 3: Sort by priority
            {"$sort": {"priority": 1}},
            # Stage 4: LIMIT RESULTS - Only take what we need
            {"$limit": 50}  # Reasonable limit for most use cases
        ]

        print(f"    [PolicyEngine] Executing optimized aggregation pipeline...")
        
        # Execute the aggregation pipeline
        all_matched_policies = list(tp_travelpolicy.aggregate(pipeline))
        
        print(f"    [PolicyEngine] Optimized aggregation found {len(all_matched_policies)} total matching policies.")

        if not all_matched_policies:
            return []

        # Conditional fallback logic (unchanged but now processes fewer documents)
        highest_priority_found = all_matched_policies[0]["priority"]

        if highest_priority_found == 1:
            specific_matches = [p for p in all_matched_policies if p["priority"] == 1]
            print(f"    [PolicyEngine] Returning {len(specific_matches)} specific segment policies (Priority 1).")
            return specific_matches
        else:
            print(f"    [PolicyEngine] No specific policies found. Returning best available fallback policy (Priority {highest_priority_found}).")
            return [all_matched_policies[0]]
        
    # It take a human-readable constraint name provided by the AI (e.g., "Booking Date (DDMMYY)") and find its corresponding unique document in the tp_policyconstraints collection.
    def _get_constraint_info(self, constraint_name: str) -> Dict:
        """
        [CACHED VERSION] Retrieves a constraint definition by name with caching.
        """
        # Check cache first
        with _cache_lock:
            if constraint_name in _constraint_cache:
                print(f"    [PolicyEngine] Using cached constraint: {constraint_name}")
                return _constraint_cache[constraint_name]
        
        print(f"    [PolicyEngine] Searching for constraint: {constraint_name}")
        
        # Try exact match first (fastest)
        result = tp_policyconstraints.find_one({"Name": constraint_name})
        
        # Fallback to case-insensitive search if exact match fails
        if not result:
            escaped_name = re.escape(constraint_name)
            result = tp_policyconstraints.find_one({"Name": {"$regex": f"^{escaped_name}$", "$options": "i"}})
        
        # Cache the result (even if None)
        with _cache_lock:
            _constraint_cache[constraint_name] = result
            # Prevent cache from growing too large
            if len(_constraint_cache) > 1000:
                # Clear oldest entries (simple approach)
                keys_to_remove = list(_constraint_cache.keys())[:100]
                for key in keys_to_remove:
                    del _constraint_cache[key]
        
        return result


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
        [DEFINITIVE VERSION] Universal handler for all date-related constraints.
        This version now correctly describes multi-part rules in informational queries.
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
            
            # --- Fallback to original logic for single-rule policies ---
            elif policy_rules:
                rule = policy_rules[0]
                match_type = rule["RuleOptions"][0].get("MatchType", "equals_to").lower().replace("_", "-")
                policy_value_str = self._get_date_string_from_rule(rule)
                reason = f"For '{constraint_name}', the policy rule is: '{match_type} {policy_value_str}'."
                return {"is_compliant": True, "reason": reason}
            else:
                return {"is_compliant": True, "reason": f"No specific rules found for '{constraint_name}'."}

        # --- Step 2 & 3: The rest of the function for compliance checking is unchanged, as it was already correct ---
        rule = policy_rules[0] if policy_rules else None
        if not rule or not rule.get("RuleOptions"):
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' is misconfigured."}

        match_type = rule["RuleOptions"][0].get("MatchType", "equals_to").lower().replace("_", "-")
        policy_value_str = self._get_date_string_from_rule(rule)
        if policy_value_str is None:
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' is missing a MatchValue."}

        string_operators = ["exactly-matches", "does-not-exactly-match", "contains", "does-not-contain", 
                            "begins-with", "does-not-begin-with", "ends-with", "does-not-end-with", "matches-regex"]
        
        comparison_operators = ["greater-than", "less-than", "equals-to", 
                                "greater-than-or-equals-to", "less-than-or-equals-to"]
        is_compliant = False
        
        if match_type in string_operators:
            user_date_str_check = user_value_str
            if match_type == "matches-regex": is_compliant = bool(re.search(policy_value_str, user_date_str_check))
            else:
                if match_type == "exactly-matches": is_compliant = user_date_str_check == policy_value_str
                elif match_type == "does-not-exactly-match": is_compliant = user_date_str_check != policy_value_str
                elif match_type == "contains": is_compliant = policy_value_str in user_date_str_check
                elif match_type == "does-not-contain": is_compliant = policy_value_str not in user_date_str_check
                elif match_type == "begins-with": is_compliant = user_date_str_check.startswith(policy_value_str)
                elif match_type == "does-not-begin-with": is_compliant = not user_date_str_check.startswith(policy_value_str)
                elif match_type == "ends-with": is_compliant = user_date_str_check.endswith(policy_value_str)
                elif match_type == "does-not-end-with": is_compliant = not user_date_str_check.endswith(policy_value_str)

        elif match_type in comparison_operators or len(policy_rules) > 1:
            try:
                user_date = parse_any_date(user_value_str)
            except ValueError as e:
                return {"is_compliant": False, "reason": f"Your input date is invalid. Error: {e}"}

            if len(policy_rules) > 1:
                start_val_str = self._get_date_string_from_rule(policy_rules[0])
                end_val_str = self._get_date_string_from_rule(policy_rules[1])
                start_date = parse_any_date(start_val_str)
                end_date = parse_any_date(end_val_str)
                
                if "REGEX_WILDCARD" in [start_date, end_date]: is_compliant = True
                else: is_compliant = start_date <= user_date <= end_date
            
            else:
                policy_date = parse_any_date(policy_value_str)
                if policy_date == "REGEX_WILDCARD": is_compliant = True
                else:
                    if match_type == "greater-than": is_compliant = user_date > policy_date
                    elif match_type == "less-than": is_compliant = user_date < policy_date
                    elif match_type == "equals-to": is_compliant = user_date == policy_date
                    elif match_type == "greater-than-or-equals-to": is_compliant = user_date >= policy_date
                    elif match_type == "less-than-or-equals-to": is_compliant = user_date <= policy_date
        else:
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' has an unknown or unsupported operator: '{match_type}'."}

        if is_compliant:
            reason = f"Your input '{user_value_str}' for '{constraint_name}' is compliant with the policy rule ('{match_type} {policy_value_str}')."
            return {"is_compliant": True, "reason": reason}
        else:
            reason = f"Your input '{user_value_str}' for '{constraint_name}' is out-of-policy. It violates the rule ('{match_type} {policy_value_str}')."
            return {"is_compliant": False, "reason": reason}

    def _evaluate_integer_regex(self, policy_rules: List[Dict], user_value_str: str, constraint_name: str) -> Dict:
        """
        Enhanced generic handler for integer-based constraints.
        It now correctly handles BOTH single-value rules and range-based rules (min/max).
        It also handles case-insensitivity for operators.
        """
        # --- Part 1: Handle Informational Queries ("unknown" value) ---
        if user_value_str is None or user_value_str == "unknown":
            if len(policy_rules) > 1: # Indicates a likely range
                min_rule = policy_rules[0]
                max_rule = policy_rules[1]
                min_val = min_rule["RuleOptions"][0].get("MatchValue")
                max_val = max_rule["RuleOptions"][0].get("MatchValue")
                reason = f"For '{constraint_name}', the allowed range is between {min_val} and {max_val}."
            else: # Handle single value rule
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

        # --- Part 2: Handle Specific Value Checks ---
        try:
            user_value = int(user_value_str)
        except ValueError:
            return {"is_compliant": False, "reason": f"Invalid number format for '{constraint_name}': '{user_value_str}'."}

        if len(policy_rules) > 1 and policy_rules[0].get("RuleOptions") and policy_rules[1].get("RuleOptions"):
            min_rule_options = policy_rules[0]["RuleOptions"][0]
            max_rule_options = policy_rules[1]["RuleOptions"][0]
            
            # Normalize operators to be safe
            min_op = min_rule_options.get("MatchType", "").lower().replace("_", "-")
            max_op = max_rule_options.get("MatchType", "").lower().replace("_", "-")
            
            min_val = int(min_rule_options.get("MatchValue", 0))
            max_val = int(max_rule_options.get("MatchValue", 0))

            # Check compliance against the range
            min_ok = (min_op == "greater-than" and user_value > min_val) or (min_op == "greater-than-or-equal-to" and user_value >= min_val)
            max_ok = (max_op == "less-than" and user_value < max_val) or (max_op == "less-than-or-equal-to" and user_value <= max_val)

            is_compliant = min_ok and max_ok
            
            if is_compliant:
                reason = f"Your value of {user_value} for '{constraint_name}' is compliant with the allowed range ({min_val} to {max_val})."
                return {"is_compliant": True, "reason": reason}
            else:
                reason = f"Your value of {user_value} for '{constraint_name}' is out-of-policy. The allowed range is between {min_val} and {max_val}."
                return {"is_compliant": False, "reason": reason}

        # --- Fallback to original single-value logic if not a range ---
        rule = policy_rules[0] if policy_rules else None
        if not rule or "RuleOptions" not in rule or not rule["RuleOptions"]:
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' is misconfigured."}

        # Normalize operator to handle both "GREATER_THAN" and "greater_than"
        match_type = rule["RuleOptions"][0].get("MatchType", "equals_to").lower().replace("_", "-")
        policy_value = int(rule["RuleOptions"][0].get("MatchValue"))

        is_compliant = False
        if match_type == "greater-than":
            is_compliant = user_value > policy_value
        elif match_type == "less-than-or-equal-to":
            is_compliant = user_value <= policy_value
        else:
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' has an unknown operator: '{match_type}'."}

        if is_compliant:
            reason = f"Your value of {user_value} for '{constraint_name}' is compliant with the policy rule ('{match_type} {policy_value}')."
            return {"is_compliant": True, "reason": reason}
        else:
            # ... (reason generation is the same as before) ...
            reason = f"Your value of {user_value} for '{constraint_name}' is out-of-policy."
            return {"is_compliant": False, "reason": reason}
        


    def _evaluate_string_contains_regex(self, policy_rules: List[Dict], user_value_str: str, constraint_name: str) -> Dict:
        """
        Generic handler for any constraint using string-based "contains" regex logic
        (exactly matches, contains, begins with, ends with, etc.).
        """
        if user_value_str is None or user_value_str == "unknown":
            rule = policy_rules[0] if policy_rules else None
            if not rule or "RuleOptions" not in rule or not rule["RuleOptions"]:
                return {"is_compliant": True, "reason": f"No specific policy rules found for '{constraint_name}'."}
            match_type = rule["RuleOptions"][0].get("MatchType", "exactly_matches")
            policy_value_str = rule["RuleOptions"][0].get("MatchValue")
            if policy_value_str is None:
                return {"is_compliant": True, "reason": f"No specific restrictions configured for '{constraint_name}'."}
            rule_explanation = {
                "exactly_matches": f"must exactly match: {policy_value_str}",
                "contains": f"must contain: {policy_value_str}",
                "does_not_contain": f"must NOT contain: {policy_value_str}"
            }.get(match_type, f"follows the rule '{match_type} {policy_value_str}'")
            reason = f"For '{constraint_name}', the policy rule is: {rule_explanation}."
            return {"is_compliant": True, "reason": reason}

        user_value = user_value_str.lower().strip()
        
        rule = policy_rules[0] if policy_rules else None
        if not rule or "RuleOptions" not in rule or not rule["RuleOptions"]:
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' is misconfigured or has no options."}

        match_type = rule["RuleOptions"][0].get("MatchType", "exactly_matches")
        policy_value_str = rule["RuleOptions"][0].get("MatchValue")
        
        if policy_value_str is None:
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' is missing a value to compare against."}
            
        policy_value = policy_value_str.lower().strip()

        is_compliant = False
        if match_type == "exactly_matches":
            # This is the key change: we check if the user's value IS the policy value.
            is_compliant = (user_value == policy_value)
        elif match_type == "contains":
            # This now correctly checks if the policy value is a substring of the user's value
            is_compliant = (policy_value in user_value)
        elif match_type == "does_not_exactly_match":
            is_compliant = (user_value != policy_value)
        elif match_type == "does_not_contain":
            is_compliant = (policy_value not in user_value)
        elif match_type == "begins_with":
            is_compliant = user_value.startswith(policy_value)
        elif match_type == "does_not_begin_with":
            is_compliant = not user_value.startswith(policy_value)
        elif match_type == "ends_with":
            is_compliant = user_value.endswith(policy_value)
        elif match_type == "does_not_end_with":
            is_compliant = not user_value.endswith(policy_value)
        else:
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' has an unknown string operator: '{match_type}'."}

        if is_compliant:
            reason = f"Your value '{user_value_str}' for '{constraint_name}' is compliant with the policy rule ('{match_type} \"{policy_value_str}\"')."
            return {"is_compliant": True, "reason": reason}
        else:
            reason = f"Your value '{user_value_str}' for '{constraint_name}' is out-of-policy. The rule is ('{match_type} \"{policy_value_str}\"')."
            return {"is_compliant": False, "reason": reason}
      
    def _evaluate_time_range(self, policy_rules: List[Dict], user_value_str: str, constraint_name: str) -> Dict:
        """
        [UPGRADED] Universal handler for time-based constraints.
        Handles both ranges (Start/End Time) and single comparisons (>, <, >=, <=, ==).
        """
        def parse_time(time_str):
            for fmt in ('%H:%M', '%H:%M:%S'):
                try:
                    return datetime.strptime(time_str, fmt).time()
                except (ValueError, TypeError):
                    pass
            raise ValueError(f"Time string '{time_str}' did not match a known format.")

        # Handle informational queries
        if user_value_str is None or user_value_str == "unknown":
            if len(policy_rules) > 1: # It's a range
                start_time = policy_rules[0]["RuleOptions"][0]["MatchValue"]
                end_time = policy_rules[1]["RuleOptions"][0]["MatchValue"]
                return {"is_compliant": True, "reason": f"For '{constraint_name}', the allowed time is between {start_time} and {end_time}."}
            else: # It's a single comparison
                match_type = policy_rules[0]["RuleOptions"][0].get("MatchType", "equals_to").lower().replace("_", "-")
                policy_value = policy_rules[0]["RuleOptions"][0].get("MatchValue")
                reason = f"For '{constraint_name}', the policy rule is: '{match_type} {policy_value}'."
                return {"is_compliant": True, "reason": reason}

        try:
            user_time = parse_time(user_value_str)
        except ValueError as e:
            return {"is_compliant": False, "reason": f"Invalid time format. Error: {e}"}

        # Handle range logic
        if len(policy_rules) > 1:
            start_time_policy = parse_time(policy_rules[0]["RuleOptions"][0]["MatchValue"])
            end_time_policy = parse_time(policy_rules[1]["RuleOptions"][0]["MatchValue"])
            is_compliant = start_time_policy <= user_time <= end_time_policy
            reason_template = "falls within the allowed policy range" if is_compliant else f"is out-of-policy. The allowed time is between {start_time_policy.strftime('%H:%M')} and {end_time_policy.strftime('%H:%M')}"
        # Handle single comparison logic
        else:
            match_type = policy_rules[0]["RuleOptions"][0].get("MatchType", "equals_to").lower().replace("_", "-")
            policy_time = parse_time(policy_rules[0]["RuleOptions"][0]["MatchValue"])
            
            if match_type == "greater-than":
                is_compliant = user_time > policy_time
            elif match_type == "less-than":
                is_compliant = user_time < policy_time
            elif match_type == "equals-to":
                is_compliant = user_time == policy_time
            elif match_type == "greater-than-or-equals-to":
                is_compliant = user_time >= policy_time
            elif match_type == "less-than-or-equals-to":
                is_compliant = user_time <= policy_time
            else:
                return {"is_compliant": False, "reason": f"Policy has an unknown time operator: '{match_type}'."}
            reason_template = f"is compliant with the rule ('{match_type} {policy_time.strftime('%H:%M')}')" if is_compliant else f"is out-of-policy. The rule is ('{match_type} {policy_time.strftime('%H:%M')}')"
        
        return {"is_compliant": is_compliant, "reason": f"The time for '{constraint_name}' ({user_value_str}) {reason_template}."}
    
    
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
        
    def _get_constraint_doc_by_any_id(self, constraint_id_str: str) -> Dict:
        """
        Finds a constraint document by its _id, which is always treated as a string.
        This handles any string format, including single digits or 24-character hex strings.
        """
        if not constraint_id_str:
            return None

        # Perform a direct, case-sensitive string comparison on the _id field.
        doc = tp_policyconstraints.find_one({"_id": constraint_id_str})
        
        if not doc:
            print(f"    [PolicyEngine] Could not find constraint with string _id: '{constraint_id_str}'")
            
        return doc
    
    def debug_constraints_schema(self):
        """Debug method to understand the constraint collection schema"""
        print("=== DEBUGGING CONSTRAINT SCHEMA ===")
        sample_constraints = list(tp_policyconstraints.find().limit(3))
        for i, constraint in enumerate(sample_constraints):
            print(f"Constraint {i+1}: {constraint}")
        print("=== END DEBUG ===")

# Initialize policy engine
policy_engine = PolicyEngine()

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
    1. Universal "Any-Pass" logic for ALL compliance checks.
    2. Comprehensive informational logic for ALL informational queries.
    """
    # --- Step 1, 2, 3: Find Profile, Segments, and Policies (Unchanged) ---
    profile = policy_engine._find_profile_by_id(profile_id)
    if not profile:
        return {"overall_status": "error", "results": [{"reason": f"Profile with ID '{profile_id}' not found."}]}
    
    segment_ids = policy_engine._find_applicable_segments(profile)
    all_applicable_policies = policy_engine._resolve_policies(profile, segment_ids)
    
    if not all_applicable_policies:
         return {"overall_status": "in-policy", "results": [{"is_compliant": True, "reason": "No active travel policy could be found for your profile."}]}

    # --- Step 4: Handle "ALL_CONSTRAINTS" (Unchanged, it already works correctly) ---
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

    # --- Step 5: The New, Unified Evaluation Loop ---
    final_results = []
    overall_compliant = True

    for item_to_check in constraints_to_check:
        constraint_name = item_to_check["constraint_name"]
        user_value = item_to_check["user_value"]

        handler = CONSTRAINT_LOGIC_MAP.get(constraint_name)
        if not handler:
            final_results.append({"constraint": constraint_name, "is_compliant": False, "reason": f"Logic for '{constraint_name}' not implemented."})
            overall_compliant = False
            continue

        # Step 5.1: Gather all rules for this specific constraint.
        constraint_doc = policy_engine._get_constraint_info(constraint_name)
        if not constraint_doc: continue # Should not happen if NLU is correct
        pc_id_str_real = str(constraint_doc["_id"])
        
        rules_to_process = []
        for policy in all_applicable_policies:
            for constraint in policy.get("Constraints", []):
                if constraint.get("PolicyConstraintId") == pc_id_str_real:
                    rules_to_process.append((policy, constraint))

        if not rules_to_process:
            final_results.append({"constraint": constraint_name, "is_compliant": True, "reason": f"No specific rules found, so it's considered In-Policy."})
            continue

        # Path A: Handle informational queries by aggregating all descriptions.
        if user_value == "unknown":
            informational_reasons = []
            for policy, constraint_rule in rules_to_process:
                evaluation_result = handler(constraint_rule["Rules"], user_value)
                reason_with_context = f"• From '{policy.get('Name')}': {evaluation_result['reason']}"
                informational_reasons.append(reason_with_context)
            
            final_reason = f"For '{constraint_name}', the following rules apply to you:\n" + "\n".join(informational_reasons)
            final_results.append({ "constraint": constraint_name, "is_compliant": True, "reason": final_reason })

        # Path B: Handle compliance checks with universal "Any-Pass" logic.
        else:
            is_compliant_for_this_constraint = False
            compliant_reasons = []
            non_compliant_reasons = []

            for policy, constraint_rule in rules_to_process:
                evaluation_result = handler(constraint_rule["Rules"], user_value)
                if evaluation_result["is_compliant"]:
                    is_compliant_for_this_constraint = True
                    compliant_reasons.append(f"'{policy.get('Name')}'")
                else:
                    raw_reason = evaluation_result.get("reason", "unknown violation").split("out-of-policy. ")[-1]
                    non_compliant_reasons.append(f"'{policy.get('Name')}' ({raw_reason})")

            final_reason = ""
            if is_compliant_for_this_constraint:
                final_reason = f"Yes, your request is in-policy. It's allowed by: {', '.join(compliant_reasons)}."
            else:
                final_reason = f"No, your request is out-of-policy. It violates all applicable policies, including: {non_compliant_reasons[0]}."
                overall_compliant = False

            final_results.append({
                "constraint": constraint_name,
                "is_compliant": is_compliant_for_this_constraint,
                "reason": final_reason
            })
            
    return {
        "overall_status": "in-policy" if overall_compliant else "out-of-policy",
        "results": final_results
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
    # Pass the string directly
        policy_results = execute_policy_check(profile_id, "ALL_CONSTRAINTS")
    else:
    # Handle as list of constraints
        policy_results = execute_policy_check(profile_id, constraints_to_check)

    print(f"  <<< Step 1.2: Policy check complete: {policy_results}")

    # Step 3: Generate Final Response
    print("  >>> Step 1.3: Generating final response...")

    # Extract the key information directly
    overall_status = policy_results.get("overall_status", "unknown")
    results = policy_results.get("results", [])

    if overall_status == "error":
        error_reasons = [r.get("reason", "Unknown error") for r in results]
        return f"❌ Error: {'; '.join(error_reasons)}"

    # Build comprehensive response showing ALL constraints
    response_parts = []

    # Add overall summary
    if overall_status == "in-policy":
        response_parts.append("✅ Your request is fully in-policy.")
    else:
        response_parts.append("❌ Your request is partially out-of-policy.")

    response_parts.append("")  # Add blank line

    # Show each constraint's status
    for result in results:
        constraint = result.get("constraint", "Unknown constraint")
        is_compliant = result.get("is_compliant", False)
        reason = result.get("reason", "No reason provided")
        
        if is_compliant:
            response_parts.append(f"✅ {constraint}: {reason}")
        else:
            response_parts.append(f"❌ {constraint}: {reason}")

    return "\n".join(response_parts)

AGENT_SYSTEM_PROMPT = """
You are a specialized assistant for checking corporate travel policies. Your primary function is to use the available tools to answer user questions.

- **Your Goal:** Answer the user's policy question accurately.
- **Your Method:** You MUST use the `check_travel_policy` tool for ANY question that appears to be about travel policy (e.g., dates, costs, number of travelers, airlines, etc.).
- **Strict Rule:** Do NOT ask the user for clarifying information. Pass their query directly to the `check_travel_policy` tool. The tool is designed to handle ambiguity.
- **Final Answer:** Once the tool returns a result, present that result clearly to the user in natural language. NEVER return raw JSON to the user.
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
    print("\n🤖 Travel Policy Agent is ready!")
    print("=" * 60)
    
    current_profile_id = "678f8dade615c41c8efda809"
    print(f"Session is running for Profile ID: {current_profile_id}")
    print("=" * 60)
    
    session_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": session_id}}
    
    while True:
        try:
            user_input = input("You: ").strip()
            if user_input.lower() in ['exit', 'quit', 'bye', '']:
                print("\n👋 Goodbye!")
                break

            # Add system prompt as part of the user message
            system_enhanced_input = f"""SYSTEM INSTRUCTIONS: You are a specialized assistant for checking corporate travel policies. 
    Your primary function is to use the available tools to answer user questions. You MUST use the `check_travel_policy` tool 
    for ANY question that appears to be about travel policy. The current user's profile_id is '{current_profile_id}'. 
    When calling the tool, always pass both the user_query and profile_id parameters.

    USER QUERY: {user_input}"""
            
            result = agent_executor.invoke(
                {"messages": [("user", system_enhanced_input)]},
                config=config
            )

            final_answer = result['messages'][-1].content
            print(f"\nBot: {final_answer}\n")

        except KeyboardInterrupt:
            print("\n\n👋 Conversation interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ An unexpected error occurred: {e}\n")