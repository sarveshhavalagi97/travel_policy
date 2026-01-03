# travel_policy_engine.py
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Any, Dict, Iterable
from datetime import datetime


# =========================
# Enums
# =========================
class PolicyStatus(str, Enum):
    IN_POLICY = "IN_POLICY"
    OUT_OF_POLICY = "OUT_OF_POLICY"
    PARTIAL_POLICY = "PARTIAL_POLICY"


class RuleOperator(str, Enum):
    EXACTLY_MATCHES = "EXACTLY_MATCHES"
    DOES_NOT_EXACTLY_MATCH = "DOES_NOT_EXACTLY_MATCH"
    CONTAINS = "CONTAINS"
    DOES_NOT_CONTAIN = "DOES_NOT_CONTAIN"
    BEGINS_WITH = "BEGINS_WITH"
    DOES_NOT_BEGIN_WITH = "DOES_NOT_BEGIN_WITH"
    ENDS_WITH = "ENDS_WITH"
    DOES_NOT_END_WITH = "DOES_NOT_END_WITH"
    GREATER_THAN = "GREATER_THAN"
    LESS_THAN = "LESS_THAN"
    EQUALS_TO = "EQUALS_TO"
    GREATER_THAN_OR_EQUALS_TO = "GREATER_THAN_OR_EQUALS_TO"
    LESS_THAN_OR_EQUALS_TO = "LESS_THAN_OR_EQUALS_TO"
    MATCHES_REGEX = "MATCHES_REGEX"   # (TODO: implement if you need regex)


class DataType(str, Enum):
    STRING = "STRING"
    DATE = "DATE"
    TIME = "TIME"
    INTEGER = "INTEGER"
    DECIMAL = "DECIMAL"


# =========================
# DTOs (Dataclasses)
# =========================
@dataclass
class RuleOption:
    MatchType: str
    MatchValue: str


@dataclass
class Rule:
    RuleId: str
    RuleDisplayName: Optional[str]
    FieldName: str                  # dotted path into request object, e.g. "Flight.CabinClass"
    ElementType: str                # maps to DataType
    RuleOptions: List[RuleOption] = field(default_factory=list)
    SubRules: Optional[List["Rule"]] = None  # nested structure if needed


@dataclass
class Constraint:
    PolicyConstraintId: str
    PolicyConstraintName: str
    Rules: List[Rule] = field(default_factory=list)
    SuccessMessage: str = ""
    FailureMessage: str = ""
    IsInPolicy: Optional[bool] = True  # default meaning for this constraint set


@dataclass
class TravelPolicy:
    Constraints: List[Constraint] = field(default_factory=list)
    HideOutOfPolicyOption: bool = False
    BookOutOfPolicyOption: Optional[str] = None  # e.g., "DENY"
    IsInPolicy: Optional[bool] = True


@dataclass
class Passenger:
    Id: str
    FirstName: str
    LastName: str


@dataclass
class Flight:
    DepartureDate: str  # e.g. "15/07/25" or "2025-07-15"
    ArrivalDate: str
    Airline: str
    CabinClass: str
    Fare: float
    # Add fields as needed, e.g., Segment info, time windows, etc.


@dataclass
class TravelPolicyRequest:
    Passengers: Optional[List[Passenger]]
    Flight: Flight


# ---- Output DTOs ----
@dataclass
class TravelPolicyRuleResult:
    RuleName: str
    PolicyStatus: str


@dataclass
class ConstraintResult:
    ConstraintId: str
    ConstraintName: str
    Rules: List[TravelPolicyRuleResult] = field(default_factory=list)
    PolicyStatus: str = PolicyStatus.IN_POLICY
    ConstraintMessage: Optional[str] = None


@dataclass
class ProfilePolicy:
    ProfileId: str
    ProfileName: str
    PolicyStatus: str = PolicyStatus.IN_POLICY
    TravelPolicy: List["TravelPolicyBundle"] = field(default_factory=list)
    HideOutOfPolicy: bool = False
    BookOutOfPolicyOption: Optional[str] = None


@dataclass
class TravelPolicyBundle:
    Constraints: List[ConstraintResult] = field(default_factory=list)


@dataclass
class PolicyDetails:
    PolicyStatus: str = PolicyStatus.IN_POLICY
    Profiles: List[ProfilePolicy] = field(default_factory=list)
    HideOutOfPolicy: bool = False
    BookOutOfPolicyOption: Optional[str] = None


# =========================
# Utilities
# =========================
def map_operator(s: str) -> RuleOperator:
    try:
        return RuleOperator[s]
    except KeyError:
        return RuleOperator.EXACTLY_MATCHES


def map_datatype(s: str) -> DataType:
    try:
        return DataType[s.upper()]
    except Exception:
        return DataType.STRING


def get_value_from_path(obj: Any, path: str) -> Any:
    """
    Simple dotted-path resolver: "Flight.CabinClass"
    Supports list indexes like "Segments[0].Origin".
    """
    if obj is None or not path:
        return None
    cur = obj
    for segment in path.split("."):
        if "[" in segment and "]" in segment:
            name, idx = segment.split("[", 1)
            idx = int(idx[:-1])
            cur = getattr(cur, name, None) if hasattr(cur, name) else cur.get(name, None)
            if not isinstance(cur, list) or idx >= len(cur):
                return None
            cur = cur[idx]
        else:
            cur = getattr(cur, segment, None) if hasattr(cur, segment) else (cur.get(segment) if isinstance(cur, dict) else None)
        if cur is None:
            return None
    return cur


def normalize_value_for_type(value: Any, dtype: DataType) -> Optional[Any]:
    if value is None:
        return None
    try:
        if dtype == DataType.INTEGER:
            return int(value)
        if dtype == DataType.DECIMAL:
            return float(value)
        if dtype == DataType.DATE:
            # Try multiple formats; normalize to date() for comparison
            for fmt in ("%d/%m/%y", "%d/%m/%Y", "%Y-%m-%d", "%d-%m-%y", "%d-%m-%Y"):
                try:
                    return datetime.strptime(str(value), fmt).date()
                except ValueError:
                    continue
            return None
        if dtype == DataType.TIME:
            # normalize to HH:MM
            try:
                return datetime.strptime(str(value), "%H:%M").time()
            except ValueError:
                # try parse full datetime and extract time
                try:
                    return datetime.fromisoformat(str(value)).time()
                except Exception:
                    return None
        # STRING default
        return str(value)
    except Exception:
        return None


def compare(actual: Any, expected: Any, op: RuleOperator) -> bool:
    # Both are already normalized to the right Python types
    a, b = actual, expected

    # string ops
    if isinstance(a, str) and isinstance(b, str):
        if op == RuleOperator.EXACTLY_MATCHES or op == RuleOperator.EQUALS_TO:
            return a == b
        if op == RuleOperator.DOES_NOT_EXACTLY_MATCH:
            return a != b
        if op == RuleOperator.CONTAINS:
            return b in a
        if op == RuleOperator.DOES_NOT_CONTAIN:
            return b not in a
        if op == RuleOperator.BEGINS_WITH:
            return a.startswith(b)
        if op == RuleOperator.DOES_NOT_BEGIN_WITH:
            return not a.startswith(b)
        if op == RuleOperator.ENDS_WITH:
            return a.endswith(b)
        if op == RuleOperator.DOES_NOT_END_WITH:
            return not a.endswith(b)

    # numeric/date/time comparisons
    if op == RuleOperator.GREATER_THAN:
        return a > b
    if op == RuleOperator.LESS_THAN:
        return a < b
    if op == RuleOperator.GREATER_THAN_OR_EQUALS_TO:
        return a >= b
    if op == RuleOperator.LESS_THAN_OR_EQUALS_TO:
        return a <= b
    if op == RuleOperator.EQUALS_TO:
        return a == b

    # Fallback exact match
    return a == b


# =========================
# Persistence Interfaces (lightweight mocks)
# =========================
class RedisService:
    """
    Minimal in-memory simulation. Swap with redis-py easily.
    """
    def __init__(self):
        self._store: Dict[str, Any] = {}

    def count_keys(self, pattern: str) -> int:
        # naive: treat pattern as exact key
        return 1 if pattern in self._store else 0

    def set(self, key: str, value: Any):
        self._store[key] = value

    def get_policies_by_user(self, key: str, user_ids: List[str]) -> List[TravelPolicy]:
        # In a real setup, you'd filter policies per user segment.
        return self._store.get(key, [])

    def get_policies_by_guest(self, key: str) -> List[TravelPolicy]:
        return self._store.get(key, [])


class TravelPolicyRepository:
    """
    Replace with DB access; returns sample policy for demo.
    """
    def get_filtered_policy_with_aggregation(self) -> List[TravelPolicy]:
        # --- SAMPLE POLICY ---
        # Allow only "Air India" in Economy & Business, deny others.
        rule_airline = Rule(
            RuleId="R1",
            RuleDisplayName="Airlines",
            FieldName="Flight.Airline",
            ElementType="STRING",
            RuleOptions=[RuleOption("EXACTLY_MATCHES", "Air India")]
        )
        rule_cabin = Rule(
            RuleId="R2",
            RuleDisplayName="CabinClass",
            FieldName="Flight.CabinClass",
            ElementType="STRING",
            RuleOptions=[RuleOption("CONTAINS", "Economy"), RuleOption("CONTAINS", "Business")]
        )
        constraint = Constraint(
            PolicyConstraintId="C1",
            PolicyConstraintName="Airline and Cabin Check",
            Rules=[rule_airline, rule_cabin],
            SuccessMessage="Constraint <<ConstraintName>> passed.",
            FailureMessage="Constraint <<ConstraintName>> failed.",
            IsInPolicy=True
        )
        tp = TravelPolicy(
            Constraints=[constraint],
            HideOutOfPolicyOption=False,
            BookOutOfPolicyOption=None,
            IsInPolicy=True
        )
        return [tp]


class CustomHeaderService:
    @property
    def user_identity(self) -> Dict[str, str]:
        return {
            "TaasId": "TAAS",
            "TmcId": "TMC",
            "TmcEntityId": "TMCENT",
            "OrganizationId": "ORG",
            "OrgEntityId": "ORGENT"
        }


# =========================
# Core Evaluator
# =========================
class TravelPolicyIntegrationService:
    def __init__(self, redis: RedisService, headers: CustomHeaderService, repo: TravelPolicyRepository):
        self.redis = redis
        self.headers = headers
        self.repo = repo

    def integrate_travel_policies(self, request: TravelPolicyRequest) -> PolicyDetails:
        header = self.headers.user_identity
        key = f"{header['OrganizationId']}:Travel_Policy:{header['TaasId']}:{header['TmcId']}:{header['TmcEntityId']}:{header['OrgEntityId']}"

        # Ensure policies cached
        if self.redis.count_keys(key) == 0:
            policies = self.repo.get_filtered_policy_with_aggregation()
            if policies:
                self.redis.set(key, policies)

        details = PolicyDetails(PolicyStatus.IN_POLICY, [])

        is_guest = not request.Passengers or all((p.Id or "").strip() == "" for p in request.Passengers)

        if is_guest:
            policies = self.redis.get_policies_by_guest(key)
            profile = self._evaluate_guest(request, policies)
            details.Profiles.append(profile)
            details.PolicyStatus = profile.PolicyStatus
            details.HideOutOfPolicy = profile.HideOutOfPolicy
            details.BookOutOfPolicyOption = profile.BookOutOfPolicyOption
        else:
            user_ids = [p.Id for p in request.Passengers]
            policies = self.redis.get_policies_by_user(key, user_ids)
            for p in request.Passengers:
                profile = self._evaluate_passenger(request, p, policies)
                details.Profiles.append(profile)
            # overall status = worst case
            if any(pr.PolicyStatus == PolicyStatus.OUT_OF_POLICY for pr in details.Profiles):
                details.PolicyStatus = PolicyStatus.OUT_OF_POLICY
            elif all(pr.PolicyStatus == PolicyStatus.IN_POLICY for pr in details.Profiles):
                details.PolicyStatus = PolicyStatus.IN_POLICY
            else:
                details.PolicyStatus = PolicyStatus.PARTIAL_POLICY

        return details

    # ---- Evaluation helpers ----
    def _evaluate_passenger(self, request: TravelPolicyRequest, passenger: Passenger, policies: List[TravelPolicy]) -> ProfilePolicy:
        profile = ProfilePolicy(ProfileId=passenger.Id, ProfileName=f"{passenger.FirstName} {passenger.LastName}")
        bundle = self._evaluate_policies_against_request(request, policies)
        profile.TravelPolicy.append(bundle)
        profile.PolicyStatus = self._aggregate_constraints_status(bundle.Constraints)
        if profile.PolicyStatus == PolicyStatus.OUT_OF_POLICY:
            if any(p.HideOutOfPolicyOption for p in policies):
                profile.HideOutOfPolicy = True
            if any((p.BookOutOfPolicyOption or "").upper() == "DENY" for p in policies):
                profile.BookOutOfPolicyOption = "DENY"
        return profile

    def _evaluate_guest(self, request: TravelPolicyRequest, policies: List[TravelPolicy]) -> ProfilePolicy:
        profile = ProfilePolicy(ProfileId="GUEST", ProfileName="Guest User")
        bundle = self._evaluate_policies_against_request(request, policies)
        profile.TravelPolicy.append(bundle)
        profile.PolicyStatus = self._aggregate_constraints_status(bundle.Constraints)
        if profile.PolicyStatus == PolicyStatus.OUT_OF_POLICY:
            if any(p.HideOutOfPolicyOption for p in policies):
                profile.HideOutOfPolicy = True
            if any((p.BookOutOfPolicyOption or "").upper() == "DENY" for p in policies):
                profile.BookOutOfPolicyOption = "DENY"
        return profile

    def _evaluate_policies_against_request(self, request: TravelPolicyRequest, policies: List[TravelPolicy]) -> TravelPolicyBundle:
        bundle = TravelPolicyBundle()
        for policy in (policies or []):
            for cons in (policy.Constraints or []):
                cres = self._evaluate_constraint(request, cons, default_in_policy=bool(policy.IsInPolicy))
                bundle.Constraints.append(cres)
        return bundle

    def _evaluate_constraint(self, request: TravelPolicyRequest, constraint: Constraint, default_in_policy: bool) -> ConstraintResult:
        cres = ConstraintResult(
            ConstraintId=constraint.PolicyConstraintId,
            ConstraintName=constraint.PolicyConstraintName
        )
        all_in, all_out = True, True

        for rule in (constraint.Rules or []):
            passed = self._evaluate_rule(request, rule)
            cres.Rules.append(TravelPolicyRuleResult(
                RuleName=rule.RuleDisplayName or rule.RuleId,
                PolicyStatus=PolicyStatus.IN_POLICY if passed else PolicyStatus.OUT_OF_POLICY
            ))
            all_in &= passed
            all_out &= (not passed)

        # derive constraint status + message
        if not cres.Rules:
            cres.PolicyStatus = PolicyStatus.IN_POLICY if default_in_policy else PolicyStatus.OUT_OF_POLICY
            message_template = constraint.SuccessMessage if default_in_policy else constraint.FailureMessage
        elif all_in:
            cres.PolicyStatus = PolicyStatus.IN_POLICY if default_in_policy else PolicyStatus.OUT_OF_POLICY
            message_template = constraint.SuccessMessage
        elif all_out:
            cres.PolicyStatus = PolicyStatus.OUT_OF_POLICY if default_in_policy else PolicyStatus.IN_POLICY
            message_template = constraint.FailureMessage
        else:
            # mixed → partial; if policy is inverted, you might flip logic—keep simple here
            cres.PolicyStatus = PolicyStatus.PARTIAL_POLICY
            message_template = constraint.FailureMessage

        cres.ConstraintMessage = (message_template or "").replace("<<ConstraintName>>", constraint.PolicyConstraintName)
        return cres

    def _evaluate_rule(self, request: TravelPolicyRequest, rule: Rule) -> bool:
        """
        Evaluate a rule against the request. If SubRules exist, evaluates them first
        (simple ANY semantics over subrules' options), then current rule options.
        """
        # Resolve actual value
        actual_obj = get_value_from_path({"Flight": request.Flight, "Passengers": request.Passengers}, rule.FieldName)
        dtype = map_datatype(rule.ElementType)
        actual = normalize_value_for_type(actual_obj, dtype)

        # If rule expects day-of-week (e.g., "Days"), you can map here from a date field.
        # (Omitted for brevity—add if you need weekday logic.)

        # If subrules present, enforce them first (ANY passing subrule set makes it pass).
        if rule.SubRules:
            sub_results: List[bool] = [self._evaluate_rule(request, sr) for sr in rule.SubRules]
            if not any(sub_results):
                return False  # fail fast if no subrule passes

        # Evaluate against options (ANY option pass → rule pass)
        if not rule.RuleOptions:
            return True  # no options means trivially pass (or flip per your business rule)

        for opt in rule.RuleOptions:
            operator = map_operator(opt.MatchType)
            expected = normalize_value_for_type(opt.MatchValue, dtype)
            if expected is None or actual is None:
                continue
            if compare(actual, expected, operator):
                return True

        return False

    @staticmethod
    def _aggregate_constraints_status(constraints: Iterable[ConstraintResult]) -> PolicyStatus:
        constraints = list(constraints)
        if not constraints:
            return PolicyStatus.IN_POLICY
        if all(c.PolicyStatus == PolicyStatus.IN_POLICY for c in constraints):
            return PolicyStatus.IN_POLICY
        if any(c.PolicyStatus == PolicyStatus.OUT_OF_POLICY for c in constraints):
            return PolicyStatus.OUT_OF_POLICY
        return PolicyStatus.PARTIAL_POLICY


# =========================
# Demo / Example usage
# =========================
if __name__ == "__main__":
    # Wire up services
    redis = RedisService()
    repo = TravelPolicyRepository()
    headers = CustomHeaderService()
    engine = TravelPolicyIntegrationService(redis, headers, repo)

    # Example request 1: IN-POLICY (Air India, Economy)
    req_in = TravelPolicyRequest(
        Passengers=[Passenger(Id="U1", FirstName="Asha", LastName="K")],
        Flight=Flight(
            DepartureDate="2025-07-15",
            ArrivalDate="2025-07-15",
            Airline="Air India",
            CabinClass="Economy",
            Fare=12000.0
        )
    )
    details_in = engine.integrate_travel_policies(req_in)
    print("IN-POLICY example:", details_in)

    # Example request 2: OUT-OF-POLICY (Airline not allowed)
    req_out = TravelPolicyRequest(
        Passengers=[Passenger(Id="U2", FirstName="Ravi", LastName="S")],
        Flight=Flight(
            DepartureDate="2025-07-15",
            ArrivalDate="2025-07-15",
            Airline="IndiGo",
            CabinClass="Business",
            Fare=24000.0
        )
    )
    details_out = engine.integrate_travel_policies(req_out)
    print("OUT-OF-POLICY example:", details_out)

    # Example request 3: Guest booking (no passenger IDs)
    req_guest = TravelPolicyRequest(
        Passengers=[],
        Flight=Flight(
            DepartureDate="2025-07-15",
            ArrivalDate="2025-07-15",
            Airline="Air India",
            CabinClass="Business",
            Fare=30000.0
        )
    )
    details_guest = engine.integrate_travel_policies(req_guest)
    print("GUEST example:", details_guest)
