---
name: Relex integration question — ask Patrik
description: Important open question about whether our model applies to Relex output and whether pharmacy-level features make sense given branch-level data
type: project
originSessionId: b5c3aef3-be89-4c39-95b9-727b2076e1c8
---
Kronans Apotek uses **Relex** as their ordering/replenishment system — it predicts per-branch inventory needs and generates orders automatically.

**Open question for Patrik (not yet asked):**
Does Relex predict needs on a per-branch level, and does our model get applied to Relex output orders? If yes:
- The model input is a Relex-generated order, not a human decision
- Pharmacy history features (how often has this branch been penalized) may be less meaningful — the error comes from Relex, not pharmacy behaviour
- Product-level features (which products are structurally confusing) remain valid regardless

**Why this matters:**
- If the model sits downstream of Relex, pharmacy penalty history is a weak signal (Relex makes the order, not the pharmacist)
- If pharmacists can override Relex, then pharmacy-level features are meaningful
- The answer changes which features to engineer next

**How to apply:**
Raise this in Meeting 5 with Patrik before investing time in pharmacy history features.
