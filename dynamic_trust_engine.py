
class DynamicTrustEngine:

    def __init__(self, minimum_trust=0.0, maximum_trust=1.0):
        self.minimum = minimum_trust
        self.maximum = maximum_trust

        print("="*60)
        print("Dynamic Trust Learning Engine Initialized")
        print("="*60)

    def update_trust(self, current_trust, trust_delta):

        print(f"[TRUST UPDATE] current={current_trust}, delta={trust_delta}")

        new_trust = float(current_trust) + float(trust_delta)

        # clamp
        if new_trust > self.maximum:
            new_trust = self.maximum
        if new_trust < self.minimum:
            new_trust = self.minimum

        return round(new_trust, 4)
