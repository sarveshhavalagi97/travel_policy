import os
from dotenv import load_dotenv
from pymongo import MongoClient
import test_3_agent_cache
from test_3_agent_cache import policy_engine, enhanced_cache, execute_policy_check
def inspect_user_policy_cache(profile_id: str):
    """
    [ENHANCED VERSION] Triggers the caching process and prints a detailed
    breakdown of the cached policy list, including the specific constraints
    and their rule values within each policy.
    """
    print(f"---  Inspecting cache for Profile ID: {profile_id} ---")

    # --- Step 1: Clear the cache for a clean test ---
    print("\n[Step 1] Clearing the cache to ensure a fresh lookup...")
    enhanced_cache.clear()
    print("Cache cleared.")

    # --- Step 2: Simulate a user query to populate the cache ---
    print("\n[Step 2] Simulating a user query to populate the cache...")
    execute_policy_check(profile_id, "ALL_CONSTRAINTS")
    print("Caching process has been triggered.")

    # --- Step 3: Replicate the logic to FIND the specific cache key for the policy list ---
    print("\n[Step 3] Calculating the exact cache key for the policy list...")
    
    profile_doc = policy_engine._find_profile_by_id(profile_id)
    if not profile_doc:
        print("Error: Could not find profile. Aborting.")
        return

    segment_ids = policy_engine._find_applicable_segments(profile_doc)
    
    profile_data = {
        field: profile_doc.get(field) 
        for field in ["TaasId", "TmcId", "TmcEntityId", "OrgId", "OrgEntityId"]
    }
    policy_cache_key = f"policies_{enhanced_cache._generate_key(profile_data, segment_ids)}"
    
    print(f"  - Calculated Policy Cache Key: '{policy_cache_key}'")

    # --- Step 4: Retrieve and print the DETAILED cached policy list ---
    print("\n[Step 4] Retrieving the entry directly from the cache using the calculated key...")
    
    cached_entry = enhanced_cache._cache.get(policy_cache_key)

    if cached_entry:
        print("\n✅ SUCCESS: Found the cache entry for the policy list!")
        print("-" * 70)
        
        policy_list = cached_entry.value
        
        print(f"The cache entry contains a list of {len(policy_list)} policies. Details below:")
        
        # --- [THE NEW, DETAILED PRINTING LOGIC] ---
        for i, policy in enumerate(policy_list):
            policy_name = policy.get('Name', 'Unnamed Policy')
            policy_id = policy.get('_id', 'Unknown ID')
            print(f"\n[{i+1}] Policy Name: '{policy_name}' (ID: {policy_id})")
            
            constraints_in_policy = policy.get("Constraints", [])
            if not constraints_in_policy:
                print("    - This policy has no constraints defined.")
                continue

            for constraint_rule in constraints_in_policy:
                # Get the human-readable name of the constraint
                pc_id = constraint_rule.get("PolicyConstraintId")
                constraint_doc = policy_engine._get_constraint_doc_by_any_id(pc_id)
                constraint_name = constraint_doc.get("Name") if constraint_doc else f"Unknown Constraint (ID: {pc_id})"
                
                print(f"    - Constraint: {constraint_name}")

                # Format and print the actual rule values
                rule_values_str = []
                for rule in constraint_rule.get("Rules", []):
                    for option in rule.get("RuleOptions", []):
                        match_type = option.get("MatchType", "N/A")
                        match_value = option.get("MatchValue", "N/A")
                        
                        # Handle the nested '$date' format for better display
                        if isinstance(match_value, dict) and "$date" in match_value:
                            match_value = match_value["$date"]
                        
                        rule_values_str.append(f"{match_type}: '{match_value}'")
                
                # Join multiple rules (like for a date range) with " AND "
                final_rules_display = " AND ".join(rule_values_str)
                print(f"      - Rule(s): {final_rules_display}")
        
        print("-" * 70)
        # --- [END OF NEW LOGIC] ---
    else:
        print("\n❌ FAILURE: Could not find a cache entry for the policy list.")