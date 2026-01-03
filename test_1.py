import os
import json
from datetime import datetime
from typing import Dict, Any, List

# from bson.objectid import ObjectId
from dotenv import load_dotenv
from pymongo import MongoClient
import uuid

# Modern LangChain imports
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
import re
# LangGraph for agent creation
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

# ----------------------------------------------------------------------
# 1. SETUP: LOAD ENVIRONMENT VARIABLES AND CONNECT TO MONGODB
# ----------------------------------------------------------------------
load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not MONGODB_URI:
    raise ValueError("MONGO_URI not found in .env file")
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in .env file")

client = MongoClient(MONGODB_URI)
db = client.get_database("chatbot_db")

tp_profile = db.tp_profile
tp_usersegment = db.tp_usersegment
tp_travelpolicy = db.tp_travelpolicy
tp_policyconstraints = db.tp_policyconstraints
tp_tags = db.tp_tags

# Initialize the model using the modern init_chat_model approach
try:
    model = init_chat_model("gemini-1.5-flash", model_provider="google_genai")
    print(" Successfully initialized Gemini model")
except Exception as e:
    print(f" Error initializing the language model: {e}")
    exit(1)

# ----------------------------------------------------------------------
# [STEP 1 - NEW CODE] DEFINE PROMPT TEMPLATES
# ----------------------------------------------------------------------

# Define the list of your 37 constraints here
# For this example, I've included the 3 you requested plus a few others.
# YOU MUST POPULATE THIS LIST WITH ALL 37 CONSTRAINT NAMES.
CONSTRAINT_NAMES_LIST = [
    "Booking Date (DDMMYY)",
    "Departure Date (DDMMYY)",
    "Number of Travellers in a booking",
]

PROMPT_NLU_INTERPRETER = f"""
You are a highly intelligent Natural Language Understanding engine for a corporate travel policy chatbot.
Your ONLY task is to analyze the user's query and extract a list of policy constraints they are asking about.
Your output must be a valid JSON object containing a single key "constraints_to_check", which is a list of objects.
Each object in the list must contain "constraint_name" and "user_value".

### Predefined Policy Constraints:
{json.dumps(CONSTRAINT_NAMES_LIST, indent=2)}

### Examples:

User Query: "Can I book a flight on September 5th, 2025?"
JSON Output: {{"constraints_to_check": [{{"constraint_name": "Booking Date (DDMMYY)", "user_value": "2025-09-05"}}]}}

User Query: "What if there are 3 of us traveling?"
JSON Output: {{"constraints_to_check": [{{"constraint_name": "Number of Travellers in a booking", "user_value": "3"}}]}}

User Query: "I need to leave on Christmas day 2025, is that allowed?"
JSON Output: {{"constraints_to_check": [{{"constraint_name": "Departure Date (DDMMYY)", "user_value": "2025-12-25"}}]}}

User Query: "Can I book a flight for my team (5 people) that departs on Oct 1st?"
JSON Output: {{"constraints_to_check": [
    {{"constraint_name": "Number of Travellers in a booking", "user_value": "5"}},
    {{"constraint_name": "Departure Date (DDMMYY)", "user_value": "2025-10-01"}}
]}}
"""

PROMPT_RESPONSE_GENERATOR = """
You are a helpful and friendly corporate travel assistant.
Based on the structured policy check results provided below, generate a concise, clear, and friendly response to the user.
If the check is compliant, confirm it.
If it is not compliant, state that it's "out-of-policy" and briefly explain the reason using the provided text.
Do not add any information that is not present in the structured results.

### Policy Check Results:
{results_json_str}
"""

# ----------------------------------------------------------------------
# 2. THE RULE ENGINE (Deterministic Policy Logic in Python)
# ----------------------------------------------------------------------

class PolicyEngine:
    # --- [STEP 3] FETCH USER PROFILE (Code is correct) ---
    def _find_profile_by_id(self, profile_id_str: str) -> Dict[str, Any]:
        """Looks up a profile document by its STRING _id."""
        print(f"    [PolicyEngine] Searching for profile with STRING _id: {profile_id_str}")
        return tp_profile.find_one({"_id": profile_id_str})

    # --- [STEP 4] DETERMINE APPLICABLE SEGMENTS (Code is correct for non-tag logic) ---
    def _find_applicable_segments(self, profile_doc: Dict) -> List[str]: # Returns a list of STRINGS
        """Determines which user segments a profile belongs to, using STRING IDs."""
        applicable_segment_ids = set()
        
        # profile_doc["_id"] is now a STRING from the database
        profile_id_str = profile_doc["_id"]
        print(f"    [PolicyEngine] Finding segments for profile STRING _id: {profile_id_str}")

        # This query assumes the 'Profiles' array in usersegments also stores STRING IDs.
        # This is a critical assumption about your data's consistency.
        segments_by_profile = tp_usersegment.find({"Profiles": profile_id_str})
        
        for segment in segments_by_profile:
            # segment["_id"] is also a string
            applicable_segment_ids.add(segment["_id"])
        
        print(f"    [PolicyEngine] Found {len(applicable_segment_ids)} segments by direct profile match.")
        return list(applicable_segment_ids)

    # --- [STEP 5] AGGREGATE TRAVEL POLICIES (Code is correct) ---
    def _resolve_policies(self, segment_ids: List[str]) -> List[Dict]: # Expects and uses STRINGS
        """Finds and returns ALL applicable travel policies based on STRING segment IDs."""
        if not segment_ids:
            print("    [PolicyEngine] User belongs to no segments. No custom policies found.")
            return []

        # The query now uses the list of string IDs directly.
        # Assumes UserSegmentId in travelpolicies is also a STRING.
        query = {"UserSegmentId": {"$in": segment_ids}}
        
        print(f"    [PolicyEngine] Querying for policies with STRING segment IDs: {segment_ids}")
        
        applicable_policies = list(tp_travelpolicy.find(query))
        
        print(f"    [PolicyEngine] Found {len(applicable_policies)} applicable policies.")
        
        return applicable_policies

    def _get_constraint_info(self, constraint_name: str) -> Dict:
        """
        Retrieves a constraint definition by its name using a more robust regex.
        """
        # We still escape the name to handle special characters like ()
        escaped_name = re.escape(constraint_name)
        print(f"    [PolicyEngine] Searching for constraint containing regex: {escaped_name}")
        
        # The query now checks if the 'Name' field CONTAINS the escaped string, case-insensitively.
        # This is less brittle than a strict start-to-end match.
        return tp_policyconstraints.find_one({"Name": {"$regex": escaped_name, "$options": "i"}})

    # --- [STEP 7 - NEW CODE] DEFINE LOGIC HANDLER FUNCTIONS ---
    def _evaluate_date_range(self, policy_rules: List[Dict], user_value_str: str, constraint_name: str) -> Dict:
        """
        Generic handler for any Start Date / End Date range check.
        This version correctly uses RuleDisplayOrder to find the start and end dates.
        """
        try:
            user_date = datetime.strptime(user_value_str, '%Y-%m-%d')
        except ValueError:
            return {"is_compliant": False, "reason": f"Invalid date format for '{user_value_str}'. Please use YYYY-MM-DD."}

        # --- [THE FIX] We now use RuleDisplayOrder to identify the start and end dates ---
        # According to the contract in policyconstraints.json:
        # RuleDisplayOrder: 0 is ALWAYS the Start Date for this constraint type.
        # RuleDisplayOrder: 1 is ALWAYS the End Date for this constraint type.
        start_date_rule = next((r for r in policy_rules if r.get("RuleDisplayOrder") == 0), None)
        end_date_rule = next((r for r in policy_rules if r.get("RuleDisplayOrder") == 1), None)

        if not start_date_rule or not end_date_rule:
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' is misconfigured; missing a rule for Order 0 (Start Date) or Order 1 (End Date)."}

        # The rest of the logic can now proceed correctly.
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
        try:
            # Convert user's input value to an integer
            user_value = int(user_value_str)
        except ValueError:
            return {"is_compliant": False, "reason": f"Invalid number format for '{constraint_name}': '{user_value_str}'."}
        
        # The rule structure is assumed to be the first option in the first rule.
        rule = policy_rules[0] if policy_rules else None
        if not rule or "RuleOptions" not in rule or not rule["RuleOptions"]:
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' is misconfigured or has no options."}

        # Extract the operator (MatchType) and the policy value
        # Provide a default MatchType if it's missing
        match_type = rule["RuleOptions"][0].get("MatchType", "equals_to")
        policy_value_str = rule["RuleOptions"][0].get("MatchValue")
        
        if policy_value_str is None:
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' is missing a value to compare against."}
            
        policy_value = int(policy_value_str)

        # --- THIS IS THE CORE LOGIC FIX ---
        # Perform the correct comparison based on the MatchType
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
            # Handle unknown operators as a policy misconfiguration
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' has an unknown operator: '{match_type}'."}

        # --- Generate a clear, dynamic reason ---
        if is_compliant:
            reason = f"Your value of {user_value} for '{constraint_name}' is compliant with the policy rule ('{match_type} {policy_value}')."
            return {"is_compliant": True, "reason": reason}
        else:
            # Create a more user-friendly explanation of the rule
            rule_explanation = {
                "greater_than": f"must be greater than {policy_value}",
                "less_than": f"must be less than {policy_value}",
                "equals_to": f"must be exactly {policy_value}",
                "greater_than_or_equal_to": f"must be {policy_value} or more",
                "less_than_or_equal_to": f"must be {policy_value} or less"
            }.get(match_type, f"'{match_type} {policy_value}'")

            reason = f"Your value of {user_value} for '{constraint_name}' is out-of-policy. The value {rule_explanation}."
            return {"is_compliant": False, "reason": reason}
        
    # [NEW GENERIC HANDLER for "contains regex"]
    def _evaluate_string_contains_regex(self, policy_rules: List[Dict], user_value_str: str, constraint_name: str) -> Dict:
        """
        Generic handler for any constraint using string-based "contains" regex logic
        (exactly matches, contains, begins with, ends with, etc.).
        """
        # For robustness, we perform case-insensitive comparisons
        user_value = user_value_str.lower()
        
        rule = policy_rules[0] if policy_rules else None
        if not rule or "RuleOptions" not in rule or not rule["RuleOptions"]:
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' is misconfigured or has no options."}

        match_type = rule["RuleOptions"][0].get("MatchType", "exactly_matches")
        policy_value_str = rule["RuleOptions"][0].get("MatchValue")
        
        if policy_value_str is None:
            return {"is_compliant": False, "reason": f"Policy for '{constraint_name}' is missing a value to compare against."}
            
        policy_value = policy_value_str.lower()

        # --- CORE LOGIC for all 8 string operators ---
        is_compliant = False
        if match_type == "exactly_matches":
            is_compliant = (user_value == policy_value)
        elif match_type == "does_not_exactly_match":
            is_compliant = (user_value != policy_value)
        elif match_type == "contains":
            is_compliant = (policy_value in user_value)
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

        # --- Generate a clear, dynamic reason ---
        if is_compliant:
            reason = f"Your value '{user_value_str}' for '{constraint_name}' is compliant with the policy rule ('{match_type} \"{policy_value_str}\"')."
            return {"is_compliant": True, "reason": reason}
        else:
            reason = f"Your value '{user_value_str}' for '{constraint_name}' is out-of-policy. The rule is ('{match_type} \"{policy_value_str}\"')."
            return {"is_compliant": False, "reason": reason}

policy_engine = PolicyEngine()

# --- [STEP 8 - NEW CODE] CREATE THE CONSTRAINT LOGIC MAP ---

CONSTRAINT_LOGIC_MAP = {
    # --- Date-Specific Handlers ---
    "Booking Date (DDMMYY)": lambda rules, value: policy_engine._evaluate_date_range(rules, value, "Booking Date (DDMMYY)"),
    "Departure Date (DDMMYY)": lambda rules, value: policy_engine._evaluate_date_range(rules, value, "Departure Date (DDMMYY)"),

    # --- Integer-Based Handlers ---
    "Number of Travellers in a booking": lambda rules, value: policy_engine._evaluate_integer_regex(rules, value, "Number of Travellers in a booking"),
    "Trip Cost Range": lambda rules, value: policy_engine._evaluate_integer_regex(rules, value, "Trip Cost Range"),
    "Flight Fare": lambda rules, value: policy_engine._evaluate_integer_regex(rules, value, "Flight Fare"),
}

# ----------------------------------------------------------------------
# 3. TOOL DEFINITION (This is no longer the main entry point, but a helper)
# ----------------------------------------------------------------------
def execute_policy_check(profile_id: str, constraints_to_check: List[Dict]) -> Dict:
    """
    Core deterministic logic function. It takes structured input and returns a structured result.
    This version works entirely with STRING-based IDs.
    """
    # --- Step 1: Profile Lookup ---
    # We pass the raw string ID directly. No conversion.
    profile = policy_engine._find_profile_by_id(profile_id)
    if not profile:
        return {"overall_status": "error", "results": [{"reason": f"Profile with ID '{profile_id}' not found."}]}
    
    # --- Step 2: Segment Lookup ---
    # This now returns a list of string segment IDs.
    segment_ids = policy_engine._find_applicable_segments(profile)
    
    # --- Step 3: Get ALL potential policies ---
    # This now uses the list of string segment IDs for the query.
    all_applicable_policies = policy_engine._resolve_policies(segment_ids)
    
    # The default policy lookup is separate and unaffected.
    default_policy = tp_travelpolicy.find_one({"IsDefault": True})
    if default_policy:
        all_applicable_policies.append(default_policy)

    if not all_applicable_policies:
         return {"overall_status": "error", "results": [{"reason": "No active travel policy could be found for this user."}]}

    # --- The rest of the logic proceeds as before ---
    # It was already using string IDs for PolicyConstraintId, so no changes are needed here.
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
        
        # constraint_doc["_id"] will also be a string, so str() conversion is harmless but not strictly necessary.
        pc_id_str = str(constraint_doc["_id"])
        policy_constraint_rule = None
        governing_policy = None

        for policy in all_applicable_policies:
            for constraint in policy.get("Constraints", []):
                # This is a string-to-string comparison, which is what we need.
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
        if not evaluation_result["is_compliant"]:
            overall_compliant = False
            
    return {
        "overall_status": "in-policy" if overall_compliant else "out-of-policy",
        "results": final_results
    }

# ----------------------------------------------------------------------
# 5. RUN THE CHATBOT (The new main loop with the REGEX parsing fix)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("\n🤖 Travel Policy Chatbot (v2.3 - Regex Fix) is ready!")
    print("=" * 60)
    
    current_profile_id = "678f8dade615c41c8efda809" # Example Profile ID
    print(f"Session is running for Profile ID: {current_profile_id}")
    print("Ask questions like 'Can I book a flight for 2025-08-15?' or 'what if 3 people are flying?'")
    print("=" * 60)
    
    while True:
        try:
            user_input = input("You: ").strip()
            if user_input.lower() in ['exit', 'quit', 'bye', '']:
                print("\n Goodbye!")
                break

            # --- Step 1: LLM Call #1: Interpret User Intent ---
            print("\n>>> Step 1: Interpreting your request...")
            nlu_response = model.invoke([
                SystemMessage(content=PROMPT_NLU_INTERPRETER),
                HumanMessage(content=user_input)
            ])
            
            # --- [THE ROBUST FIX] Using Regular Expressions for reliable extraction ---
            raw_content = nlu_response.content
            print(f"Raw LLM Output: {raw_content}") # Helpful for debugging

            # Regex to find content between ```json and ```, or just ``` and ```
            match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw_content)
            
            json_string = None
            if match:
                # If markdown fences are found, extract the content
                json_string = match.group(1).strip()
            else:
                # If no markdown, assume the whole content is the JSON
                json_string = raw_content.strip()

            structured_query = json.loads(json_string)
            print(f"<<< Step 1: Understood request: {structured_query}")

            # --- Step 2: Execute Deterministic Policy Check ---
            print("\n>>> Step 2: Checking policy database...")
            constraints_to_check = structured_query.get("constraints_to_check", [])
            if not constraints_to_check:
                 print("\nBot: I'm sorry, I didn't understand which policy you're asking about. Could you please rephrase?")
                 continue

            policy_results = execute_policy_check(current_profile_id, constraints_to_check)
            print(f"<<< Step 2: Policy check complete: {policy_results}")

            # --- Step 3: LLM Call #2: Generate Final Response ---
            print("\n>>> Step 3: Generating final response...")
            results_json_str = json.dumps(policy_results, indent=2)
            
            final_response = model.invoke([
                SystemMessage(content=PROMPT_RESPONSE_GENERATOR),
                HumanMessage(content=results_json_str)
            ])
            
            print(f"\nBot: {final_response.content}\n")

        except json.JSONDecodeError:
            print(f"\nBot: I received an unusual response and couldn't parse it. Could you try rephrasing your question?\n")
        except KeyboardInterrupt:
            print("\n\n Conversation interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n An unexpected error occurred: {e}\n")