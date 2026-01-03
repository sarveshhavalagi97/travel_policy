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

# LangGraph for agent creation
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

# ----------------------------------------------------------------------
# 1. SETUP
# ----------------------------------------------------------------------
load_dotenv()
MONGODB_URI = os.getenv("MONGODB_URI")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not MONGODB_URI or not GOOGLE_API_KEY:
    raise ValueError("Missing required environment variables: MONGODB_URI and/or GOOGLE_API_KEY")

client = MongoClient(MONGODB_URI)
db = client.get_database("chatbot_db")
tp_profile = db.tp_profile
tp_usersegment = db.tp_usersegment
tp_travelpolicy = db.tp_travelpolicy
tp_policyconstraints = db.tp_policyconstraints

# Initialize model correctly
model = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0
)
print("✅ Successfully initialized Gemini model and DB connection")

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
        """Determines which user segments a profile belongs to, using STRING IDs."""
        applicable_segment_ids = set()
        
        profile_id_str = profile_doc["_id"]
        print(f"    [PolicyEngine] Finding segments for profile STRING _id: {profile_id_str}")

        segments_by_profile = tp_usersegment.find({"Profiles": profile_id_str})
        
        for segment in segments_by_profile:
            applicable_segment_ids.add(segment["_id"])
        
        print(f"    [PolicyEngine] Found {len(applicable_segment_ids)} segments by direct profile match.")
        return list(applicable_segment_ids)

    def _resolve_policies(self, segment_ids: List[str]) -> List[Dict]:
        """Finds and returns ALL applicable travel policies based on STRING segment IDs."""
        if not segment_ids:
            print("    [PolicyEngine] User belongs to no segments. No custom policies found.")
            return []

        query = {"UserSegmentId": {"$in": segment_ids}}
        
        print(f"    [PolicyEngine] Querying for policies with STRING segment IDs: {segment_ids}")
        
        applicable_policies = list(tp_travelpolicy.find(query))
        
        print(f"    [PolicyEngine] Found {len(applicable_policies)} applicable policies.")
        
        return applicable_policies

    def _get_constraint_info(self, constraint_name: str) -> Dict:
        """
        Retrieves a constraint definition by its name using a more robust regex.
        """
        escaped_name = re.escape(constraint_name)
        print(f"    [PolicyEngine] Searching for constraint containing regex: {escaped_name}")
        
        return tp_policyconstraints.find_one({"Name": {"$regex": escaped_name, "$options": "i"}})

    def _evaluate_date_range(self, policy_rules: List[Dict], user_value_str: str, constraint_name: str) -> Dict:
        """
        Generic handler for any Start Date / End Date range check.
        This version correctly uses RuleDisplayOrder to find the start and end dates.
        """
        # Handle informational queries
        if user_value_str is None or user_value_str == "unknown":
            start_date_rule = next((r for r in policy_rules if r.get("RuleDisplayOrder") == 0), None)
            end_date_rule = next((r for r in policy_rules if r.get("RuleDisplayOrder") == 1), None)

            if not start_date_rule or not end_date_rule:
                return {"is_compliant": True, "reason": f"Policy for '{constraint_name}' is misconfigured; missing a rule for Order 0 (Start Date) or Order 1 (End Date)."}

            start_date_policy_str = start_date_rule["RuleOptions"][0]["MatchValue"]["$date"]
            end_date_policy_str = end_date_rule["RuleOptions"][0]["MatchValue"]["$date"]
            start_date_policy = datetime.strptime(start_date_policy_str.split('T')[0], '%Y-%m-%d')
            end_date_policy = datetime.strptime(end_date_policy_str.split('T')[0], '%Y-%m-%d')
            
            reason = f"For '{constraint_name}', the allowed date range is from {start_date_policy.strftime('%Y-%m-%d')} to {end_date_policy.strftime('%Y-%m-%d')}."
            return {"is_compliant": True, "reason": reason}

        try:
            user_date = datetime.strptime(user_value_str, '%Y-%m-%d')
        except ValueError:
            return {"is_compliant": False, "reason": f"Invalid date format for '{user_value_str}'. Please use YYYY-MM-DD."}

        start_date_rule = next((r for r in policy_rules if r.get("RuleDisplayOrder") == 0), None)
        end_date_rule = next((r for r in policy_rules if r.get("RuleDisplayOrder") == 1), None)

        if not start_date_rule or not end_date_rule:
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' is misconfigured; missing a rule for Order 0 (Start Date) or Order 1 (End Date)."}

        start_date_policy_str = start_date_rule["RuleOptions"][0]["MatchValue"]["$date"]
        end_date_policy_str = end_date_rule["RuleOptions"][0]["MatchValue"]["$date"]
        start_date_policy = datetime.strptime(start_date_policy_str.split('T')[0], '%Y-%m-%d')
        end_date_policy = datetime.strptime(end_date_policy_str.split('T')[0], '%Y-%m-%d')

        is_compliant = start_date_policy <= user_date <= end_date_policy
        
        if is_compliant:
            reason = f"The date for '{constraint_name}' ({user_value_str}) falls within the allowed policy range."
            return {"is_compliant": True, "reason": reason}
        else:
            reason = f"The date for '{constraint_name}' ({user_value_str}) is out-of-policy. The allowed range is from {start_date_policy.strftime('%Y-%m-%d')} to {end_date_policy.strftime('%Y-%m-%d')}."
            return {"is_compliant": False, "reason": reason}
    
    def _evaluate_integer_regex(self, policy_rules: List[Dict], user_value_str: str, constraint_name: str) -> Dict:
        """
        Generic handler for any constraint using integer-based regex logic
        (greater than, less than, equals to, etc.).
        """
        # Handle informational queries where user asks about limits
        if user_value_str is None or user_value_str == "unknown":
            rule = policy_rules[0] if policy_rules else None
            if not rule or "RuleOptions" not in rule or not rule["RuleOptions"]:
                return {"is_compliant": True, "reason": f"No specific policy rules found for '{constraint_name}'."}

            match_type = rule["RuleOptions"][0].get("MatchType", "equals_to")
            policy_value_str = rule["RuleOptions"][0].get("MatchValue")
            
            if policy_value_str is None:
                return {"is_compliant": True, "reason": f"No specific limit configured for '{constraint_name}'."}
                
            policy_value = int(policy_value_str)

            # Generate informational response based on match type
            limit_explanation = {
                "greater_than": f"must be greater than {policy_value}",
                "less_than": f"must be less than {policy_value}",
                "equals_to": f"must be exactly {policy_value}",
                "greater_than_or_equal_to": f"can be {policy_value} or more",
                "less_than_or_equal_to": f"can be up to {policy_value}"
            }.get(match_type, f"follows the rule '{match_type} {policy_value}'")

            reason = f"For '{constraint_name}', the policy limit is: {limit_explanation}."
            return {"is_compliant": True, "reason": reason}

        try:
            user_value = int(user_value_str)
        except ValueError:
            return {"is_compliant": False, "reason": f"Invalid number format for '{constraint_name}': '{user_value_str}'."}
        
        rule = policy_rules[0] if policy_rules else None
        if not rule or "RuleOptions" not in rule or not rule["RuleOptions"]:
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' is misconfigured or has no options."}

        match_type = rule["RuleOptions"][0].get("MatchType", "equals_to")
        policy_value_str = rule["RuleOptions"][0].get("MatchValue")
        
        if policy_value_str is None:
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' is missing a value to compare against."}
            
        policy_value = int(policy_value_str)

        is_compliant = False
        if match_type == "greater_than":
            is_compliant = user_value > policy_value
        elif match_type == "less_than":
            is_compliant = user_value < policy_value
        elif match_type == "equals_to":
            is_compliant = user_value == policy_value
        elif match_type == "greater_than_or_equal_to":
            is_compliant = user_value >= policy_value
        elif match_type == "less_than_or_equal_to":
            is_compliant = user_value <= policy_value
        else:
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' has an unknown operator: '{match_type}'."}

        if is_compliant:
            reason = f"Your value of {user_value} for '{constraint_name}' is compliant with the policy rule ('{match_type} {policy_value}')."
            return {"is_compliant": True, "reason": reason}
        else:
            rule_explanation = {
                "greater_than": f"must be greater than {policy_value}",
                "less_than": f"must be less than {policy_value}",
                "equals_to": f"must be exactly {policy_value}",
                "greater_than_or_equal_to": f"must be {policy_value} or more",
                "less_than_or_equal_to": f"must be {policy_value} or less"
            }.get(match_type, f"'{match_type} {policy_value}'")

            reason = f"Your value of {user_value} for '{constraint_name}' is out-of-policy. The value {rule_explanation}."
            return {"is_compliant": False, "reason": reason}
        

    def _evaluate_string_contains_regex(self, policy_rules: List[Dict], user_value_str: str, constraint_name: str) -> Dict:
        """
        Generic handler for any constraint using string-based "contains" regex logic
        (exactly matches, contains, begins with, ends with, etc.).
        """
        # ... (the informational query part for "unknown" user_value remains the same) ...
        if user_value_str is None or user_value_str == "unknown":
            # ... (keep existing logic here)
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

        # --- THIS IS THE CORE LOGIC FIX ---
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
        Generic handler for any Start Time / End Time range check.
        """
        # Handle informational queries
        if user_value_str is None or user_value_str == "unknown":
            start_rule = next((r for r in policy_rules if r.get("RuleDisplayName") == "Start Time"), None)
            end_rule = next((r for r in policy_rules if r.get("RuleDisplayName") == "End Time"), None)
            if not start_rule or not end_rule:
                return {"is_compliant": True, "reason": f"Policy for '{constraint_name}' is misconfigured."}
            start_time = start_rule["RuleOptions"][0]["MatchValue"]
            end_time = end_rule["RuleOptions"][0]["MatchValue"]
            return {"is_compliant": True, "reason": f"For '{constraint_name}', the allowed time is between {start_time} and {end_time}."}

        try:
            user_time = datetime.strptime(user_value_str, '%H:%M').time()
        except ValueError:
            return {"is_compliant": False, "reason": f"Invalid time format for '{user_value_str}'. Please use HH:MM."}

        start_rule = next((r for r in policy_rules if r.get("RuleDisplayName") == "Start Time"), None)
        end_rule = next((r for r in policy_rules if r.get("RuleDisplayName") == "End Time"), None)
        if not start_rule or not end_rule:
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' is misconfigured."}

        start_time_policy = datetime.strptime(start_rule["RuleOptions"][0]["MatchValue"], '%H:%M').time()
        end_time_policy = datetime.strptime(end_rule["RuleOptions"][0]["MatchValue"], '%H:%M').time()

        is_compliant = start_time_policy <= user_time <= end_time_policy
        
        if is_compliant:
            return {"is_compliant": True, "reason": f"The time for '{constraint_name}' falls within the allowed policy range."}
        else:
            return {"is_compliant": False, "reason": f"The time {user_value_str} for '{constraint_name}' is out-of-policy. The allowed time is between {start_time_policy.strftime('%H:%M')} and {end_time_policy.strftime('%H:%M')}."}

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
def execute_policy_check(profile_id: str, constraints_to_check) -> Dict:  # Remove List[Dict] typing
    """
    Core deterministic logic function. Now handles both List[Dict] and "ALL_CONSTRAINTS" string.
    """
    profile = policy_engine._find_profile_by_id(profile_id)
    if not profile:
        return {"overall_status": "error", "results": [{"reason": f"Profile with ID '{profile_id}' not found."}]}
    
    segment_ids = policy_engine._find_applicable_segments(profile)
    all_applicable_policies = policy_engine._resolve_policies(segment_ids)
    
    default_policy = tp_travelpolicy.find_one({"IsDefault": True})
    if default_policy:
        all_applicable_policies.append(default_policy)

    if not all_applicable_policies:
         return {"overall_status": "error", "results": [{"reason": "No active travel policy could be found for this user."}]}

    # NEW: Handle "ALL_CONSTRAINTS" case
    if constraints_to_check == "ALL_CONSTRAINTS":
        # Find all constraints that have rules in the user's policies
        applicable_constraint_names = set()
        
        for policy in all_applicable_policies:
            for constraint in policy.get("Constraints", []):
                pc_id_str = constraint.get("PolicyConstraintId")
                if pc_id_str:
                    constraint_doc = tp_policyconstraints.find_one({"_id": pc_id_str})
                    if constraint_doc:
                        constraint_name = constraint_doc.get("Name")
                        if constraint_name in CONSTRAINT_NAMES_LIST:
                            applicable_constraint_names.add(constraint_name)
        
        # Convert to the expected format with "unknown" values
        constraints_to_check = [
            {"constraint_name": name, "user_value": "unknown"} 
            for name in applicable_constraint_names
        ]
        
        if not constraints_to_check:
            return {"overall_status": "error", "results": [{"reason": "No applicable policy constraints found for this user."}]}

    final_results = []
    overall_compliant = True

    for item_to_check in constraints_to_check:
        constraint_name = item_to_check["constraint_name"]
        user_value = item_to_check["user_value"]

        constraint_doc = policy_engine._get_constraint_info(constraint_name)
        if not constraint_doc:
            final_results.append({"constraint": constraint_name, "is_compliant": False, "reason": f"'{constraint_name}' is not a recognized policy rule."})
            overall_compliant = False
            continue
        
        pc_id_str = str(constraint_doc["_id"])
        policy_constraint_rule = None
        governing_policy = None

        for policy in all_applicable_policies:
            for constraint in policy.get("Constraints", []):
                if constraint.get("PolicyConstraintId") == pc_id_str:
                    policy_constraint_rule = constraint
                    governing_policy = policy
                    break
            if policy_constraint_rule:
                break
        
        if not policy_constraint_rule:
            final_results.append({"constraint": constraint_name, "is_compliant": True, "reason": f"No specific rules found for '{constraint_name}', so it's considered In-Policy."})
            continue

        handler = CONSTRAINT_LOGIC_MAP.get(constraint_name)
        if not handler:
            final_results.append({"constraint": constraint_name, "is_compliant": False, "reason": f"Logic for evaluating '{constraint_name}' has not been implemented yet."})
            overall_compliant = False
            continue

        evaluation_result = handler(policy_constraint_rule["Rules"], user_value)
        evaluation_result["constraint"] = constraint_name
        final_results.append(evaluation_result)
        
        # For informational queries, we don't mark as non-compliant
        if user_value not in [None, "unknown"] and not evaluation_result["is_compliant"]:
            overall_compliant = False
            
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
- **Final Answer:** Once the tool returns a result, your only job is to present that result clearly to the user. If the user is just greeting you (e.g., "hello"), you can respond conversationally.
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
for ANY question that appears to be about travel policy (e.g., dates, costs, number of travelers, airlines, etc.). Do NOT 
ask the user for clarifying information. Pass their query directly to the check_travel_policy tool. The current user's 
profile_id is '{current_profile_id}'. USER QUERY: {user_input}
If the user is asking about "all policies" or "what policies apply to me" or general policy questions, respond with:
{{"constraints_to_check": "ALL_CONSTRAINTS"}}
"""
            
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