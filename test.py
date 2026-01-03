# In your main script, replace this entire function:

def execute_policy_check(profile_id: str, constraints_to_check) -> Dict:
    """
    [DEFINITIVE PROACTIVE CACHING VERSION] This function now correctly calculates
    and caches the full policy summary on the first run, then proceeds to
    answer the user's specific query.
    """
    constraints_to_check_original = constraints_to_check
    
    # --- Step 1: Find Profile and Segments (Unchanged) ---
    profile = policy_engine._find_profile_by_id(profile_id)
    if not profile:
        return {"overall_status": "error", "results": [{"reason": "Profile not found or inactive."}]}
    
    segment_ids = policy_engine._find_applicable_segments(profile)
    
    # --- Step 2: Proactive Cache Check (Unchanged) ---
    summary_cache_key = f"policy_summary_{enhanced_cache._generate_key(profile_id, segment_ids)}"
    cached_summary = enhanced_cache.get(summary_cache_key)

    # If the user asks for the summary and we have it, we're done.
    if constraints_to_check_original == "ALL_CONSTRAINTS" and cached_summary is not None:
        print("  [Cache HIT] Returning pre-computed policy summary.")
        return cached_summary
        
    # --- Step 3: Resolve all applicable policies ---
    all_applicable_policies = policy_engine._resolve_policies(profile, segment_ids)
    if not all_applicable_policies:
         return {"overall_status": "in-policy", "results": [{"is_compliant": True, "reason": "No active policies found."}]}

    # --- [NEW LOGIC BLOCK #1: PROACTIVE CACHE CREATION] ---
    # If the summary was missing, we must calculate and store it now.
    if cached_summary is None:
        print("  [Proactive Cache] Summary not found. Generating and caching it now...")
        
        # Step 3a: Discover all unique constraints from the applicable policies.
        all_constraints_for_summary = []
        constraint_groups = {}
        for policy in all_applicable_policies:
            for constraint_rule in policy.get("Constraints", []):
                pc_id = constraint_rule.get("PolicyConstraintId")
                if pc_id not in constraint_groups: constraint_groups[pc_id] = []
                constraint_groups[pc_id].append((policy, constraint_rule))
        
        if constraint_groups:
            for pc_id, pairs in constraint_groups.items():
                doc = policy_engine._get_constraint_doc_by_any_id(pc_id)
                if doc and doc.get("Name") in CONSTRAINT_LOGIC_MAP:
                    all_constraints_for_summary.append({"constraint_name": doc.get("Name"), "user_value": "unknown"})
        
        # Step 3b: Run the evaluation loop just for the summary.
        summary_build_results = []
        for item in sorted(all_constraints_for_summary, key=lambda x: x['constraint_name']):
            # This inner block is a simplified copy of the main evaluation loop below
            # focused only on getting the informational ('unknown') text.
            rules_to_process = []
            custom_rules, default_rules = [], []
            for policy in all_applicable_policies:
                for const in policy.get("Constraints", []):
                    if const.get("PolicyConstraintId") == policy_engine._get_constraint_info(item['constraint_name']).get('_id'):
                        if policy.get("IsDefault", False): default_rules.append((policy, const))
                        else: custom_rules.append((policy, const))
            if custom_rules: rules_to_process = custom_rules
            else: rules_to_process = default_rules

            if rules_to_process:
                handler = CONSTRAINT_LOGIC_MAP[item['constraint_name']]
                result = handler(rules_to_process, "unknown")
                result['constraint'] = item['constraint_name']
                summary_build_results.append(result)

        # Step 3c: Build the final summary string and cache it.
        summary_in_policy = ["IsInPolicy: True", "------------------"]
        summary_out_of_policy = ["\nIsInPolicy: False", "-------------------"]
        has_in_policy_rules, has_out_of_policy_rules = False, False

        for result in summary_build_results:
            for line in result.get("reason", "").split('\n'):
                if "(IsInPolicy: True)" in line:
                    clean_line = line.replace(f"For '{result['constraint']}', the following rule(s) apply:", "").strip()
                    summary_in_policy.append(f"- {result['constraint']}- {clean_line.replace('• ','')}")
                    has_in_policy_rules = True
                elif "(IsInPolicy: False)" in line:
                    clean_line = line.replace(f"For '{result['constraint']}', the following rule(s) apply:", "").strip()
                    summary_out_of_policy.append(f"- {result['constraint']}- {clean_line.replace('• ','')}")
                    has_out_of_policy_rules = True
        
        final_summary_parts = []
        if has_in_policy_rules: final_summary_parts.extend(summary_in_policy)
        if has_out_of_policy_rules: final_summary_parts.extend(summary_out_of_policy)
        final_summary_str = "\n".join(final_summary_parts)
        
        summary_result_object = {
            "overall_status": "in-policy",
            "results": [{"is_compliant": True, "reason": final_summary_str}]
        }
        
        enhanced_cache.set(summary_cache_key, summary_result_object, ttl=1800, tags={'policy_summary', f'profile_{profile_id}'})
        print(f"  [Proactive Cache] Summary successfully stored with key: {summary_cache_key}")
    
    # --- [END OF NEW BLOCK #1] ---

    # --- Step 4: Handle the User's ACTUAL Request ---
    if constraints_to_check_original == "ALL_CONSTRAINTS":
        # If the user asked for the summary, we can now be certain it's in the cache.
        return enhanced_cache.get(summary_cache_key)

    # If the user asked a specific question, we proceed to answer it.
    # The main evaluation loop from your previous version goes here, UNCHANGED.
    # It calculates the `final_results`, `overall_status`, etc., for the specific query.
    # ... (Your existing main evaluation loop) ...

    # --- [FINAL RETURN BLOCK] ---
    # This block is now simplified. It only needs to return the results for the specific query.
    return {
        "overall_status": overall_status,
        "results": final_results,
        "hide_out_of_policy": hide_out_of_policy,
        "is_applicable_for_guests": was_guest_policy_used
    }